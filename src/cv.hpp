// admixer: cross-validation (test version). As ADMIXTURE --cv: the non-missing genotypes are split at random into
// V folds; for each fold its entries are masked (set missing), the model is refitted and the masked genotypes are
// predicted by mu = ploidy * sum_k q_ik p_jk. The CV error is the mean deviance of the masked entries,
//   d(g, mu) = g log(g / mu) + (n - g) log((n - g) / (n - mu)),   n = ploidy (0 log 0 = 0)
// (Alexander & Lange 2011). Fold fits:
//   warm  : start from the full-data solution, no EM priming or warm-up (ADMIXTURE's re-estimates)
//   multi : independent random starts per fold with the --conv test; the run with the highest training
//           log-likelihood predicts. Every run's deviance is written to NAME.K.cv as well.
//   both  : both on the same folds (paired comparison)
// Fold of an entry: a fixed hash of (input SNP number, individual number, cv seed) mod V.
#pragma once
#include <omp.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "fit.hpp"
#include "io.hpp"
#include "log.hpp"
#include "model.hpp"
#include "multistart.hpp"

struct CVSettings {
  int folds = 0;     // 0: no CV
  int mode = -1;     // 0 warm, 1 multi, 2 both; -1: multi with --conv, warm without
  unsigned long seed = 0;      // fold assignment
  unsigned long fit_seed = 0;  // random starts of the fold fits
  int conv = 3, max_runs = 10;
  double conv_thres = 0.01;
};

inline uint64_t cv_hash(uint64_t x) {  // splitmix64
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
inline int cv_fold(int jin, int i, unsigned long seed, int V) {
  return (int)(cv_hash(cv_hash(((uint64_t)jin << 32) ^ (uint64_t)i) ^ cv_hash(seed + 0x1234567ull)) % (uint64_t)V);
}

struct CVScore {
  double dev = 0, ll = 0;  // sums over the masked entries: deviance, predictive log-likelihood (binomial)
  size_t n = 0;
  // breakdown by how extreme the prediction is: t = min(h, 1-h) < 1e-3, [1e-3, 1e-2), >= 1e-2
  double dev_bin[3] = {0, 0, 0};
  double dev_shrunk = 0;  // deviance with P shrunk by a pseudo-count (Beta(a, a) posterior mean)
  size_t n_bin[3] = {0, 0, 0};
  static constexpr int NA = 9;  // pseudo-count sweep
  double dev_a[NA] = {0};
};
inline const double* cv_pseudo_counts() {
  static const double a[CVScore::NA] = {0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10};
  return a;
}

// Deviance and predictive log-likelihood of the entries of fold f (genotypes from the full data D), at x.
inline CVScore cv_score(const Genotypes& D, const std::vector<int>& perm, const double* x, int K, int f,
                        unsigned long seed, int V, double a = 0.5) {
  const size_t nP = (size_t)D.M * K;
  const double* Q = x + nP;
  const int n = D.ploidy();
  std::vector<double> nk(K, 0.0);  // training alleles per component (missing data ignored)
  for (int i = 0; i < D.N; i++)
    for (int k = 0; k < K; k++) nk[k] += n * Q[(size_t)i * K + k] * (V - 1.0) / V;
  const double lchoose[3] = {0, n == 2 ? std::log(2.0) : 0, 0};
  CVScore s;
  double dev = 0, ll = 0, d0 = 0, d1 = 0, d2 = 0, dsh = 0;
  size_t cnt = 0, c0 = 0, c1 = 0, c2 = 0;
  const double* av = cv_pseudo_counts();
  double da[CVScore::NA] = {0};
#pragma omp parallel reduction(+ : dev, ll, cnt, dsh, d0, d1, d2, c0, c1, c2, da[:CVScore::NA])
  {
    std::vector<uint8_t> g(D.N);
#pragma omp for schedule(dynamic, 64)
    for (int j = 0; j < D.M; j++) {
      D.decode(j, g.data());
      const double* p = x + (size_t)j * K;
      for (int i = 0; i < D.N; i++) {
        if (g[i] == 3 || cv_fold(perm[j], i, seed, V) != f) continue;
        const double* q = Q + (size_t)i * K;
        double h = 0;
        for (int k = 0; k < K; k++) h += q[k] * p[k];
        h = std::min(std::max(h, 1e-12), 1 - 1e-12);
        const double gi = g[i], mu = n * h;
        double de = 0;
        if (gi > 0) de += gi * std::log(gi / mu);
        if (gi < n) de += (n - gi) * std::log((n - gi) / (n - mu));
        dev += de;
        double hs = 0;
        for (int k = 0; k < K; k++) hs += q[k] * (nk[k] * p[k] + a) / (nk[k] + 2 * a);
        const double ms = n * hs;
        if (gi > 0) dsh += gi * std::log(gi / ms);
        if (gi < n) dsh += (n - gi) * std::log((n - gi) / (n - ms));
        for (int u = 0; u < CVScore::NA; u++) {
          double ha = 0;
          for (int k = 0; k < K; k++) ha += q[k] * (nk[k] * p[k] + av[u]) / (nk[k] + 2 * av[u]);
          const double ma = n * ha;
          if (gi > 0) da[u] += gi * std::log(gi / ma);
          if (gi < n) da[u] += (n - gi) * std::log((n - gi) / (n - ma));
        }
        const double t = std::min(h, 1 - h);
        if (t < 1e-3) d0 += de, c0++;
        else if (t < 1e-2) d1 += de, c1++;
        else d2 += de, c2++;
        ll += lchoose[g[i]] + gi * std::log(h) + (n - gi) * std::log(1 - h);
        cnt++;
      }
    }
  }
  s.dev = dev, s.ll = ll, s.n = cnt, s.dev_shrunk = dsh;
  for (int u = 0; u < CVScore::NA; u++) s.dev_a[u] = da[u];
  s.dev_bin[0] = d0, s.dev_bin[1] = d1, s.dev_bin[2] = d2, s.n_bin[0] = c0, s.n_bin[1] = c1, s.n_bin[2] = c2;
  return s;
}

// The full data with the entries of fold f set missing.
inline Genotypes cv_mask(const Genotypes& D, const std::vector<int>& perm, int f, unsigned long seed, int V) {
  Genotypes Dm = D;
#pragma omp parallel for schedule(dynamic, 64)
  for (int j = 0; j < D.M; j++)
    for (int i = 0; i < D.N; i++)
      if (cv_fold(perm[j], i, seed, V) == f) Dm.set(j, i, 3);
  Dm.count_observed();
  return Dm;
}

// x_full: the full-data solution (P rows in the model's SNP order); fs: the settings of the full fit.
inline void run_cv(const Genotypes& D, const std::vector<int>& perm, int K, double bound, bool smallk,
                   const Vec& x_full, const FitSettings& fs, const CVSettings& cs, const std::string& pre) {
  const int V = cs.folds;
  const bool warm = cs.mode == 0 || cs.mode == 2, multi = cs.mode >= 1;
  say("Cross-validation: %d folds (cv seed %lu); fold fits: %s\n", V, cs.seed,
      cs.mode == 0 ? "warm start from the full-data solution (as ADMIXTURE)"
      : cs.mode == 1 ? "random starts with the convergence test, the best-likelihood run predicts"
                     : "warm start and random starts (both reported)");
  if (multi)
    say("  random starts per fold: up to %d runs, until %d agree with the fold's best (max |dQ| < %g)\n",
        cs.max_runs, cs.conv, cs.conv_thres);
  const std::string fn = pre + ".cv";
  FILE* fp = std::fopen(fn.c_str(), "w");
  if (!fp) throw std::runtime_error("cannot write " + fn);
  std::fprintf(fp, "fold\tstart\tseed\tloglik_train\tloglik_diff_fold_best\tmax_dQ_fold_best\tmax_dQ_full\titerations\t"
                   "seconds\tn_masked\tdeviance\tpred_loglik\tchosen\tn_h_lt_1e-3\tdev_h_lt_1e-3\tn_h_1e-3_1e-2\tdev_h_1e-3_1e-2\t"
                   "n_h_ge_1e-2\tdev_h_ge_1e-2\tdeviance_shrunkP\n");
  const QDistance d0;
  CVScore tot_warm, tot_multi;
  std::vector<double> fold_warm, fold_multi;
  int folds_conv = 0;
  for (int f = 0; f < V; f++) {
    const double tf = omp_get_wtime();
    const Genotypes Dm = cv_mask(D, perm, f, cs.seed, V);
    Model<Genotypes> m(Dm, K);
    m.use_smallk_kernels = smallk;
    m.set_bound(bound);
    struct R {
      std::string start;
      unsigned long seed;
      FitResult res;
      Vec x;
      CVScore sc;
      QDistance dbest, dfull;
    };
    std::vector<R> rs;
    if (warm) {
      FitSettings fr = fs;
      fr.prime = 0, fr.minibatch = 0;
      Vec x = x_full;
      Fitter<Model<Genotypes>> fit(m, fr);
      fit.verbose = false;
      const FitResult res = fit.run(x);
      rs.push_back({"warm", 0, res, std::move(x), {}, d0, d0});
    }
    int best = -1, agreeing = 0, nrand = 0;
    if (multi) {
      std::vector<int> idx;
      for (int r = 0; r < cs.max_runs; r++) {
        FitSettings fr = fs;
        fr.seed = cs.fit_seed + 1000ul * (f + 1) + r;
        Vec x(m.size());
        std::mt19937_64 rng(fr.seed);
        Fitter<Model<Genotypes>> fit(m, fr);
        fit.verbose = false;
        fit.init_random(x, rng);
        const FitResult res = fit.run(x);
        rs.push_back({"random", fr.seed, res, std::move(x), {}, d0, d0});
        idx.push_back(rs.size() - 1);
        nrand++;
        const int cur = rs.size() - 1;
        if (best < 0 || rs[cur].res.loglik > rs[best].res.loglik) best = cur;
        agreeing = 0;
        for (int u : idx) {
          rs[u].dbest = q_distance(rs[u].x.data() + m.nP, rs[best].x.data() + m.nP, D.N, K);
          agreeing += rs[u].dbest.max_abs < cs.conv_thres;
        }
        if (agreeing >= cs.conv) break;
      }
      folds_conv += agreeing >= cs.conv;
    }
    if (std::getenv("ADMIXER_CV_DUMP"))  // debugging: Q of every fold fit
      for (size_t u = 0; u < rs.size(); u++)
        write_matrix(pre + ".cv" + std::to_string(f + 1) + "_" + std::to_string(u) + ".Q", rs[u].x.data() + m.nP, D.N, K);
    for (auto& r : rs) {
      r.sc = cv_score(D, perm, r.x.data(), K, f, cs.seed, V);
      r.dfull = q_distance(r.x.data() + m.nP, x_full.data() + m.nP, D.N, K);
    }
    const double best_ll = multi ? rs[best].res.loglik : rs[0].res.loglik;
    for (int u = 0; u < (int)rs.size(); u++) {
      const R& r = rs[u];
      const bool chosen = (r.start == "warm") || u == best;
      if (r.start == "warm") {
        tot_warm.dev += r.sc.dev, tot_warm.dev_shrunk += r.sc.dev_shrunk, tot_warm.ll += r.sc.ll, tot_warm.n += r.sc.n;
        for (int a = 0; a < CVScore::NA; a++) tot_warm.dev_a[a] += r.sc.dev_a[a];
        fold_warm.push_back(r.sc.dev / r.sc.n);
      }
      if (u == best) {
        tot_multi.dev += r.sc.dev, tot_multi.dev_shrunk += r.sc.dev_shrunk, tot_multi.ll += r.sc.ll, tot_multi.n += r.sc.n;
        for (int a = 0; a < CVScore::NA; a++) tot_multi.dev_a[a] += r.sc.dev_a[a];
        fold_multi.push_back(r.sc.dev / r.sc.n);
      }
      const QDistance db = multi ? q_distance(r.x.data() + m.nP, rs[best].x.data() + m.nP, D.N, K) : d0;
      std::fprintf(fp, "%d\t%s\t%lu\t%.6f\t%.6f\t%.6g\t%.6g\t%d\t%.2f\t%zu\t%.8f\t%.6f\t%d\t%zu\t%.4f\t%zu\t%.4f\t%zu\t%.4f\t%.8f\n", f + 1, r.start.c_str(),
                   r.seed, r.res.loglik, r.res.loglik - best_ll, db.max_abs, r.dfull.max_abs, r.res.iterations,
                   r.res.seconds, r.sc.n, r.sc.dev / r.sc.n, r.sc.ll, (int)chosen, r.sc.n_bin[0], r.sc.dev_bin[0],
                   r.sc.n_bin[1], r.sc.dev_bin[1], r.sc.n_bin[2], r.sc.dev_bin[2], r.sc.dev_shrunk / r.sc.n);
    }
    std::fflush(fp);
    if (warm)
      say("CV fold %d: warm start: deviance %.6f (loglik %.4f, %d iterations, max |dQ| to full %.4f)\n", f + 1,
          rs[0].sc.dev / rs[0].sc.n, rs[0].res.loglik, rs[0].res.iterations, rs[0].dfull.max_abs);
    if (multi) {
      double dmin = 1e300, dmax = -1e300;
      for (auto& r : rs)
        if (r.start == "random") dmin = std::min(dmin, r.sc.dev / r.sc.n), dmax = std::max(dmax, r.sc.dev / r.sc.n);
      say("CV fold %d: %d random starts, %d agree with the best (%s): deviance of the best %.6f (range over runs "
          "%.6f-%.6f), max |dQ| to full %.4f\n", f + 1, nrand, agreeing, agreeing >= cs.conv ? "converged" : "not converged",
          rs[best].sc.dev / rs[best].sc.n, dmin, dmax, rs[best].dfull.max_abs);
      if (warm)
        say("CV fold %d: warm vs best random: loglik %+.4f, max |dQ| %.4f\n", f + 1,
            rs[0].res.loglik - rs[best].res.loglik, q_distance(rs[0].x.data() + m.nP, rs[best].x.data() + m.nP, D.N, K).max_abs);
    }
    say("CV fold %d done (%.1f sec)\n", f + 1, omp_get_wtime() - tf);
  }
  std::fclose(fp);
  auto se = [](const std::vector<double>& v) {
    double mu = 0, s = 0;
    for (double a : v) mu += a;
    mu /= v.size();
    for (double a : v) s += (a - mu) * (a - mu);
    return std::sqrt(s / (v.size() - 1) / v.size());
  };
  if (warm)
    say("CV error (K=%d): %.6f (warm start; se over folds %.6f; predictive loglik per entry %.6f; with P shrunk by a pseudo-count 0.5: %.6f)\n", K,
        tot_warm.dev / tot_warm.n, se(fold_warm), tot_warm.ll / tot_warm.n, tot_warm.dev_shrunk / tot_warm.n);
  if (multi)
    say("CV error (K=%d): %.6f (random starts, %d of %d folds converged; se over folds %.6f; predictive loglik per "
        "entry %.6f; with P shrunk by a pseudo-count 0.5: %.6f)\n", K, tot_multi.dev / tot_multi.n, folds_conv, V, se(fold_multi),
        tot_multi.ll / tot_multi.n, tot_multi.dev_shrunk / tot_multi.n);
  auto sweep = [&](const CVScore& t, const char* what) {
    std::string o;
    char b[64];
    for (int a = 0; a < CVScore::NA; a++) {
      std::snprintf(b, sizeof b, " a=%g:%.6f", cv_pseudo_counts()[a], t.dev_a[a] / t.n);
      o += b;
    }
    say("CV pseudo-count sweep (K=%d, %s):%s\n", K, what, o.c_str());
  };
  if (warm) sweep(tot_warm, "warm start");
  if (multi) sweep(tot_multi, "random starts");
  say("CV table written to %s\n", fn.c_str());
}
