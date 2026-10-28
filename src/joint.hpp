// admixer: a joint model of two inputs for the same individuals (--input2), sharing Q:
//   log L = log L_1(P_1, Q) + W log L_2(P_2, Q)
// with each input's own model and P (model.hpp for genotypes and genotype likelihoods, hapclust.hpp for haplotype
// clusters as the first input) and W = --input2-weight. The parameters are packed as x = [P_1, P_2, Q].
// The P steps are each model's own (a Newton step does not depend on W). The Q step adds the second model's
// Hessians and gradients, times W, to the first model's before its QPs (Model's q_out / q_extra hooks); the EM
// step adds its Q sums likewise. No mini-batch warm-up (it batches the SNPs of one data set).
#pragma once
#include <algorithm>
#include <cmath>
#include <string>
#include <type_traits>
#include <vector>

#include "beagle.hpp"
#include "hapclust.hpp"
#include "model.hpp"

// The constant of row j of GL data: log(mean GL) summed over its entries left out of the model (GLData::ll_const)
inline double gl_row_const(const GLData& D, int j) {
  double lc = 0;
  for (int i = 0; i < D.N; i++)
    if (!D.krow(j)[i]) {
      const float* g = D.row(j) + 3 * (size_t)i;
      lc += std::log(((double)g[0] + g[1] + g[2]) / 3.0);
    }
  return lc;
}
// Keep only the sites j with keep[j] (sites of weight 0 have no curvature in P, so they leave the model)
inline void keep_sites(GLData& D, const std::vector<char>& keep) {
  int m = 0;
  double lc = 0;
  for (int j = 0; j < D.M; j++) {
    if (!keep[j]) continue;
    lc += gl_row_const(D, j);
    if (m != j) {
      std::copy(D.gl.begin() + (size_t)j * 3 * D.N, D.gl.begin() + (size_t)(j + 1) * 3 * D.N, D.gl.begin() + (size_t)m * 3 * D.N);
      std::copy(D.keep.begin() + (size_t)j * D.N, D.keep.begin() + (size_t)(j + 1) * D.N, D.keep.begin() + (size_t)m * D.N);
      D.ids[m] = D.ids[j];
    }
    m++;
  }
  D.M = m, D.ll_const = lc;
  D.gl.resize((size_t)m * 3 * D.N), D.keep.resize((size_t)m * D.N), D.ids.resize(m);
  D.nobs.assign(D.N, 0);
  for (int j = 0; j < m; j++)
    for (int i = 0; i < D.N; i++) D.nobs[i] += D.krow(j)[i];
}
inline void keep_sites(Genotypes& D, const std::vector<char>& keep) {
  int m = 0;
  for (int j = 0; j < D.M; j++) {
    if (!keep[j]) continue;
    if (m != j) std::copy(D.G.begin() + (size_t)j * D.bpr, D.G.begin() + (size_t)(j + 1) * D.bpr, D.G.begin() + (size_t)m * D.bpr);
    m++;
  }
  D.M = m;
  D.G.resize((size_t)m * D.bpr);
  D.count_observed();
}

// The second input's data with a weight per site (--input2-weight=FILE): forwards the per-entry kernels of Data row
// by row and scales each row's log-likelihood, EM ratios and Newton quantities by its weight (the P steps are
// unchanged by it; the Q step and log L are weighted). Without weights it forwards the tiles as they are.
template <class Data>
struct Weighted {
  static constexpr const char* kind = Data::kind;
  const Data& d;
  std::vector<double> w;  // per site; empty: all 1
  int M, N;
  const std::vector<int>& nobs;
  double off = 0;  // the data type's constant, weighted
  explicit Weighted(const Data& d_, std::vector<double> w_ = {}) : d(d_), w(std::move(w_)), M(d_.M), N(d_.N), nobs(d_.nobs) {
    off = d.ll_offset();
    if constexpr (std::is_same_v<Data, GLData>)
      if (!w.empty()) {
        off = 0;
        for (int j = 0; j < M; j++) off += w[j] * gl_row_const(d, j);
      }
  }
  double ll_offset() const { return off; }
  double tile_ll(int j0, int jn, int i0, int in, const double* H, double lo, double hi, bool all = false) const {
    if (w.empty()) return d.tile_ll(j0, jn, i0, in, H, lo, hi, all);
    double ll = 0;
    for (int jj = 0; jj < jn; jj++) ll += w[j0 + jj] * d.tile_ll(j0 + jj, 1, i0, in, H + (size_t)jj * in, lo, hi, all);
    return ll;
  }
  double tile_em(int j0, int jn, int i0, int in, double* R0, double* R1, double lo, double hi) const {
    if (w.empty()) return d.tile_em(j0, jn, i0, in, R0, R1, lo, hi);
    double ll = 0;
    for (int jj = 0; jj < jn; jj++) {
      double* r0 = R0 + (size_t)jj * in;
      double* r1 = R1 + (size_t)jj * in;
      const double wj = w[j0 + jj];
      ll += wj * d.tile_em(j0 + jj, 1, i0, in, r0, r1, lo, hi);
      for (int u = 0; u < in; u++) r0[u] *= wj, r1[u] *= wj;
    }
    return ll;
  }
  template <class TW>
  double tile_wd(int j0, int jn, int i0, int in, double* T, TW* W, double lo, double hi) const {
    if (w.empty()) return d.tile_wd(j0, jn, i0, in, T, W, lo, hi);
    double ll = 0;
    for (int jj = 0; jj < jn; jj++) {
      double* t = T + (size_t)jj * in;
      TW* v = W + (size_t)jj * in;
      const double wj = w[j0 + jj];
      ll += wj * d.tile_wd(j0 + jj, 1, i0, in, t, v, lo, hi);
      for (int u = 0; u < in; u++) t[u] *= wj, v[u] = (TW)(v[u] * wj);
    }
    return ll;
  }
};

template <class DA, class DB>
struct JointData {
  static constexpr const char* kind = "joint";
  const DA& a;
  const DB& b;
  double wb = 1;  // --input2-weight
  int N = 0, M = 0;
  std::vector<int> nobs;
  JointData(const DA& a_, const DB& b_, double w) : a(a_), b(b_), wb(w), N(a_.N), M(a_.M + b_.M), nobs(a_.N) {
    for (int i = 0; i < N; i++) nobs[i] = a.nobs[i] + b.nobs[i];
  }
  double ll_offset() const { return a.ll_offset() + wb * b.ll_offset(); }
};

template <class D> struct ModelOf { using type = Model<D>; };
template <> struct ModelOf<HapData> { using type = HapModel; };

template <class DA, class DB>
struct JointModel {
  using MA = typename ModelOf<DA>::type;
  using MB = Model<DB>;
  const JointData<DA, DB>& D;
  int K;
  mutable MA a;
  mutable MB b;
  size_t nPa, nPb, nP, nQ;
  double wb;
  bool pfix = false;
  bool hess_float = false;  // not used (double-precision Hessians)
  static constexpr bool CHEAP_LOGLIK = MA::CHEAP_LOGLIK;
  mutable std::vector<double> xa, xb, ya, yb, BH, BG, BT, Qt;

  JointModel(const JointData<DA, DB>& d, int k)
      : D(d), K(k), a(d.a, k), b(d.b, k), nPa(a.nP), nPb(b.nP), nP(a.nP + b.nP), nQ(a.nQ), wb(d.wb) {}
  void set_bound(double bd) { a.set_bound(bd), b.set_bound(bd); }
  size_t size() const { return nP + nQ; }
  bool fixed(int) const { return false; }
  void restore_fixed(double*, const double*) const {}
  int KP() const { return K * (K + 1) / 2; }

  // the two models' parameter vectors [P_1, Q] and [P_2, Q] from x
  void split(const double* x) const {
    xa.assign(x, x + nPa), xa.insert(xa.end(), x + nP, x + nP + nQ);
    xb.assign(x + nPa, x + nP), xb.insert(xb.end(), x + nP, x + nP + nQ);
  }
  void normalise_start(double* x) const {
    split(x);
    a.normalise_start(xa.data());
    std::copy(xa.begin(), xa.begin() + nPa, x);
  }
  void project(double* x) const {
    split(x);
    a.project(xa.data());
    b.project(xb.data());
    std::copy(xa.begin(), xa.begin() + nPa, x);
    std::copy(xb.begin(), xb.begin() + nPb, x + nPa);
    std::copy(xa.begin() + nPa, xa.end(), x + nP);
  }
  double loglik(const double* x, bool = false) const {
    split(x);
    return a.loglik(xa.data()) + wb * b.loglik(xb.data());
  }
  // EM step x -> y; returns log L(x)
  double em(const double* x, double* y, int = 0, int = -1) const {
    split(x);
    ya.resize(xa.size()), yb.resize(xb.size()), BT.resize(nQ);
    b.em_out_T = BT.data();
    const double llb = b.em(xb.data(), yb.data());
    b.em_out_T = nullptr;
    for (double& v : BT) v *= wb;
    a.em_extra_T = BT.data();
    const double lla = a.em(xa.data(), ya.data());
    a.em_extra_T = nullptr;
    std::copy(ya.begin(), ya.begin() + nPa, y);
    std::copy(yb.begin(), yb.begin() + nPb, y + nPa);
    std::copy(ya.begin() + nPa, ya.end(), y + nP);
    return lla + wb * llb;
  }
  // Newton/QP steps for P_1 and P_2 given Q; returns log L at (P0, Q)
  double sqp_P(const double* Q, const double* P0, double* P1, int = 0, int = -1) const {
    const double lla = a.sqp_P(Q, P0, P1);
    const double llb = b.sqp_P(Q, P0 + nPa, P1 + nPa);
    return lla + wb * llb;
  }
  // Newton/QP step for Q given P: the second model's Hessians and gradients, times W, added to the first's
  void sqp_Q(const double* P, const double* Q0, double* Q1, int = 0, int = -1) const {
    const int kp = KP();
    BH.resize((size_t)D.N * kp), BG.resize(nQ), Qt.resize(nQ);
    b.q_out_H = BH.data(), b.q_out_G = BG.data();
    b.sqp_Q(P + nPa, Q0, Qt.data());
    b.q_out_H = b.q_out_G = nullptr;
    for (double& v : BH) v *= wb;
    for (double& v : BG) v *= wb;
    a.q_extra_H = BH.data(), a.q_extra_G = BG.data();
    a.sqp_Q(P, Q0, Q1);
    a.q_extra_H = a.q_extra_G = nullptr;
  }
  double block_relax(const double* x, double* y) const {
    const double ll = sqp_P(x + nP, x, y);
    sqp_Q(y, x + nP, y + nP);
    return ll;
  }
  // Optimality: P, the larger of the two models' P checks; Q, the largest change of a Q entry in one joint Newton/QP
  // step (0 exactly at a KKT point)
  std::pair<double, double> kkt(const double* x) const {
    split(x);
    const double vp = std::max(a.kkt(xa.data()).first, b.kkt(xb.data()).first);
    std::vector<double> q1(nQ);
    sqp_Q(x, x + nP, q1.data());
    double vq = 0;
    for (size_t u = 0; u < nQ; u++) vq = std::max(vq, std::fabs(q1[u] - x[nP + u]));
    return {vp, vq};
  }
};
template <class DA, class DB> struct ModelOf<JointData<DA, DB>> { using type = JointModel<DA, DB>; };
