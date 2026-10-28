// admixer: fitting. Near-uniform random start -> prime EM steps -> mini-batch block-relaxation warm-up ->
// block relaxation with quasi-Newton acceleration (ADMIXTURE's algorithm) until the log-likelihood
// improves by less than tol per iteration. Defaults per data type are set in admixer.cpp (genotypes: 5 EM
// steps and the warm-up; genotype likelihoods: neither, which was faster and found the best optimum more
// often on the NGSadmix training data).
#pragma once
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "log.hpp"
#include "model.hpp"

using Vec = std::vector<double>;

struct FitSettings {
  double tol = 1e-4;     // -C: stop when the log-likelihood improves by less than this per iteration
  int max_iter = 10000;  // quasi-Newton iterations at most
  int qn_secants = 3;    // quasi-Newton secant pairs (as ADMIXTURE)
  int qn_damp = 2;       // after a rejected extrapolation, retry up to this many times with the step scaled by
  double qn_damp_factor = 0.5;  // this factor before falling back to F(F(x)) (0 = ADMIXTURE's rule)
  int hess_float = -1;  // Newton Hessians from single-precision products in the quasi-Newton phase: 1 on, 0 off,
                        // -1 auto (admixer.cpp: called genotypes with K >= HESS_FLOAT_MIN_K, where the Hessians
                        // dominate a pass; never for genotype likelihoods)
  static constexpr int HESS_FLOAT_MIN_K = 8;
  int prime = 5;         // EM steps before the main algorithm (as ADMIXTURE)
  int minibatch = 32;    // initial number of SNP mini-batches in the warm-up (0 = no warm-up)
  int mb_max_epochs = 100;
  unsigned long seed = 43;
};

struct FitResult {
  double loglik = 0;
  int iterations = 0;
  int rejected = 0;  // iterations whose extrapolation (also after damping) lost to F(x)
  int damped = 0;    // iterations whose extrapolation was accepted after damping
  double seconds = 0;
  bool stopped = false;  // stopped after the warm-up by after_warmup (loglik = log L at that point)
};

template <class Model>
class Fitter {
 public:
  Fitter(Model& m, const FitSettings& s) : m_(m), s_(s), off_(m.D.ll_offset()) {}
  bool verbose = true;  // print every iteration (false: silent; the caller prints a summary)
  // Called after the EM priming and the warm-up with the solution and its log-likelihood; true stops the fit
  // there (--search: refits that are far below the current solution, or back at it).
  std::function<bool(const Vec&, double)> after_warmup;

  // Random start: P uniform in [0.05, 0.95]; each row of Q near uniform, 1/K with 1% relative noise. A sparse
  // start (most Q entries at the lower bound) assigns individuals to random ancestries and traps many runs in
  // local optima. Rows of Q marked fixed and, in projection mode, P are left as given.
  void init_random(Vec& x, std::mt19937_64& rng) const {
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    const int K = m_.K;
    if (!m_.pfix)
      for (size_t t = 0; t < m_.nP; t++) x[t] = 0.05 + 0.9 * unif(rng);
    for (int i = 0; i < m_.D.N; i++) {
      if (m_.fixed(i)) continue;
      double* q = x.data() + m_.nP + (size_t)i * K;
      double sum = 0;
      for (int k = 0; k < K; k++) sum += (q[k] = 1 + 0.01 * unif(rng));
      for (int k = 0; k < K; k++) q[k] /= sum;
    }
    if (!m_.pfix) m_.normalise_start(x.data());  // haplotype clusters: P columns to the simplex (no-op otherwise)
    m_.project(x.data());
  }

  FitResult run(Vec& x) {
    const double t0 = omp_get_wtime();
    Vec y(x.size());
    if (verbose && s_.prime > 0) say("Performing %d EM steps to prime main algorithm\n", s_.prime);
    double prev = -INFINITY;
    for (int it = 1; it <= s_.prime; it++) {
      const double ll = m_.em(x.data(), y.data()) + off_;
      x.swap(y);
      log_line(it, "EM", ll, ll - prev, t0);
      prev = ll;
    }
    double ll = m_.loglik(x.data()) + off_;
    if (verbose) say("Initial loglikelihood: %f\n", ll);
    if (s_.minibatch > 1 && !m_.pfix) ll = warmup(x, t0, ll);
    if (after_warmup && after_warmup(x, ll)) {
      FitResult r;
      r.loglik = ll, r.stopped = true, r.seconds = omp_get_wtime() - t0;
      return r;
    }
    if (verbose) say("Starting main algorithm\n");
    // single precision only here: in the EM steps and the warm-up, where a run settles into a basin of
    // attraction, the rounding changed which local optimum some runs on multimodal data reached
    m_.hess_float = s_.hess_float > 0 || (s_.hess_float < 0 && m_.K >= FitSettings::HESS_FLOAT_MIN_K);
    FitResult r = qn(x, t0);
    m_.hess_float = false;
    r.seconds = omp_get_wtime() - t0;
    return r;
  }

 private:
  Model& m_;
  FitSettings s_;
  double off_;  // the data type's constant part of the log-likelihood (0 for genotypes)

  void log_line(int it, const char* what, double ll, double delta, double t0) const {
    if (verbose) say("%d (%s) \tElapsed: %.3f\tLoglikelihood: %.6f\t(delta): %g\n", it, what, omp_get_wtime() - t0, ll,
                delta);
  }
  // xq = x1 + sum_a c_a V_a. Kept out of line: GCC 11 at -O3 -march=native (AVX2) miscompiled qn() when this
  // OpenMP loop was inlined there (basic-block vectorisation around the parallel region turned the
  // log-likelihood change ll - prev into -ll, so the stopping rule never fired).
  [[gnu::noinline]] static void extrapolate(const Vec& x1, const std::vector<Vec>& V, const std::vector<double>& c,
                                            Vec& xq) {
    const size_t n = x1.size();
    const int h = c.size();
    const double* x1p = x1.data();
    const double* cp = c.data();
    double* xp = xq.data();
#pragma omp parallel for schedule(static)
    for (size_t t = 0; t < n; t++) {
      double s = x1p[t];
      for (int a = 0; a < h; a++) s += V[a][t] * cp[a];
      xp[t] = s;
    }
  }
  // dot product with a fixed summation order (blocks of 4096, added in order): reproducible for any schedule
  static double dot(const Vec& a, const Vec& b) {
    const size_t n = a.size(), bs = 4096, nb = (n + bs - 1) / bs;
    std::vector<double> part(nb, 0.0);
#pragma omp parallel for schedule(static)
    for (size_t c = 0; c < nb; c++) {
      double s = 0;
      for (size_t t = c * bs; t < std::min(n, (c + 1) * bs); t++) s += a[t] * b[t];
      part[c] = s;
    }
    double s = 0;
    for (double v : part) s += v;
    return s;
  }

  // Mini-batch warm-up (SNP order shuffled by the caller): each epoch visits B contiguous SNP batches
  // in random order; for each batch, one Newton/QP step for the batch's rows of P (exact: rows of P
  // are independent given Q), then one for Q using the batch's SNPs only. B is halved whenever an
  // epoch does not improve the full log-likelihood; the full-data algorithm takes over at B = 1.
  // returns log L of x after the warm-up (ll0: log L before it)
  double warmup(Vec& x, double t0, double ll0) {
    const int M = m_.D.M, K = m_.K;
    const size_t nP = m_.nP, nQ = m_.nQ;
    int B = std::min(s_.minibatch, std::max(1, M / 500));  // at least ~500 SNPs per batch
    if (B < 2) return ll0;
    Vec y(x.size());
    std::mt19937_64 rng(s_.seed);
    std::vector<int> order;
    double prev = m_.loglik(x.data()) + off_;
    for (int epoch = 1; B > 1 && epoch <= s_.mb_max_epochs; epoch++) {
      order.resize(B);
      std::iota(order.begin(), order.end(), 0);
      std::shuffle(order.begin(), order.end(), rng);
      for (int b : order) {
        const int ja = (int)((long)M * b / B), jb = (int)((long)M * (b + 1) / B);
        m_.sqp_P(x.data() + nP, x.data(), y.data(), ja, jb);
        std::copy(y.begin() + (size_t)ja * K, y.begin() + (size_t)jb * K, x.begin() + (size_t)ja * K);
        m_.sqp_Q(x.data(), x.data() + nP, y.data() + nP, ja, jb);
        std::copy(y.begin() + nP, y.begin() + nP + nQ, x.begin() + nP);
      }
      const double ll = m_.loglik(x.data()) + off_;
      char what[48];
      std::snprintf(what, sizeof what, "mini-batch, %d batches", B);
      log_line(epoch, what, ll, ll - prev, t0);
      if (ll <= prev) B /= 2;
      prev = ll;
    }
    return prev;
  }

  // Quasi-Newton acceleration of the block-relaxation map F (Zhou, Alexander & Lange 2011):
  //   x_new = F(x) + V (U'U - U'V)^{-1} U'u,  u = F(x) - x,
  // with U, V the last q secant pairs. The extrapolated point is projected back onto the constraints
  // and accepted only if it beats F(x); otherwise F(F(x)) is used. With qn_damp > 0, a rejected extrapolation
  // is first retried with the step x_new - F(x) scaled by qn_damp_factor (up to qn_damp times): on hard data
  // most full extrapolations overshoot, and a shorter one still beats F(x) and keeps the acceleration going.
  // F = Q step after P step, and the P step returns log L of its input. So log L of the new x is not a
  // separate pass: the P step of the next F(x) is taken at once (for an extrapolated point, before
  // deciding whether to accept it; a rejected point wastes that P step instead of a log L pass).
  FitResult qn(Vec& x, double t0) {
    const size_t n = x.size(), nP = m_.nP;
    const int q = s_.qn_secants;
    std::vector<Vec> U, V;
    Vec x1(n), x2(n), xq(n), y(n);
    // P step of F at a: P part of b; returns log L(a)
    auto half_P = [&](const Vec& a, Vec& b) {
      if (m_.pfix) {
        std::copy(a.begin(), a.begin() + nP, b.begin());
        return m_.loglik(a.data()) + off_;
      }
      return m_.sqp_P(a.data() + nP, a.data(), b.data()) + off_;
    };
    FitResult r;
    double prev = -INFINITY, ll = half_P(x, x1);  // ll = log L(x); x1 holds the P part of F(x)
    int it;
    for (it = 1; it <= s_.max_iter; it++) {
      m_.sqp_Q(x1.data(), x.data() + nP, x1.data() + nP);  // x1 = F(x)
      const double ll1 = m_.block_relax(x1.data(), x2.data()) + off_;
      Vec u(n), v(n);
      for (size_t t = 0; t < n; t++) u[t] = x1[t] - x[t], v[t] = x2[t] - x1[t];
      if ((int)U.size() == q) U.erase(U.begin()), V.erase(V.begin());
      U.push_back(u);
      V.push_back(v);
      const int h = U.size();
      std::vector<double> A(h * h), c(h);
      for (int a = 0; a < h; a++) {
        c[a] = dot(U[a], U.back());
        for (int b = 0; b < h; b++) A[a * h + b] = dot(U[a], U[b]) - dot(U[a], V[b]);
      }
      bool accepted = false;
      if (solve_linear(h, A.data(), c.data())) {
        for (int d = 0; d <= s_.qn_damp && !accepted; d++) {
          if (d > 0)
            for (double& ca : c) ca *= s_.qn_damp_factor;
          extrapolate(x1, V, c, xq);
          m_.project(xq.data());
          m_.restore_fixed(xq.data(), x1.data());
          // a model whose P step costs much more than log L (haplotype clusters: an active-set QP per window)
          // scores the candidate by log L and takes the P step only for an accepted one
          const double llq = Model::CHEAP_LOGLIK ? m_.loglik(xq.data()) + off_ : half_P(xq, y);
          if ((accepted = llq > ll1)) {
            x.swap(xq);
            if (Model::CHEAP_LOGLIK) ll = half_P(x, x1);
            else x1.swap(y), ll = llq;
            if (d > 0) r.damped++;
          }
        }
      }
      if (!accepted) {
        r.rejected++;
        x.swap(x2);
        ll = half_P(x, x1);
      }
      log_line(it, "QN/Block", ll, ll - prev, t0);
      if (std::fabs(ll - prev) < s_.tol) break;
      prev = ll;
    }
    r.loglik = ll;
    r.iterations = std::min(it, s_.max_iter);
    if (verbose)
      say("Quasi-Newton: %d of %d extrapolations rejected%s\n", r.rejected, r.iterations,
          s_.qn_damp > 0 ? (", " + std::to_string(r.damped) + " accepted after damping").c_str() : "");
    return r;
  }
};
