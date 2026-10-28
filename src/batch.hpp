// admixer: --search=batch, a search lineage built from a batch of random starts (a test of an alternative to the
// split-merge search of search.hpp; global_search/README.md of the admix project).
//
//   1. starts: B random starts, each fitted loosely (tolerance ss.tol) with the usual EM priming and warm-up.
//   2. crossover generations: the averaged Q of every pair of the P best distinct solutions (columns matched), P
//      fitted to it, refitted loosely; the pool keeps distinct solutions (max |dQ| >= 0.01). Stops after G
//      generations or when a generation does not raise the best log L.
//   3. flips: single individuals of the best solution moved to their state in each other distinct pool member
//      (search.hpp, cross_flip), until no flip is kept.
//   4. split-merge (optional): the split-merge search from the best solution, with patience R (a few rounds),
//      for data whose components are wrong rather than single individuals.
//   5. polish to -C.
// The averaging crossover is that of the GA of admix_prog/hapc/conv (ga.sh), which on the EUR data brought each
// lineage within 12-220 log units of the maximum; the flips are the flip search that finished it.
#pragma once
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "search.hpp"

struct BatchSettings {
  int starts = 8;     // random starts per batch
  int pool = 4;       // the crossover uses pairs of the best `pool` distinct solutions
  int gens = 3;       // crossover generations at most
  bool flips = true;  // single-individual flips from the pool into the best
  double flip_frac = 1;  // flips only from members that differ from the best in at most this fraction of individuals
  int flip_cap = 1 << 30;  // at most this many flips tried per member and pass
  int rounds = 1;     // rounds of (new random starts added to the pool, crossover, flips); stop early when a round
                      // does not raise the best log L
  int sm = 0;         // split-merge search afterwards with this patience (rounds); 0: none
  double sm_budget = 8;
};

struct BatchMember {
  Vec x;
  double ll;
};

// keeps the distinct members (max |dQ| >= 0.01 to every better one), best first, at most `keep`
template <class Mod>
void batch_select(Mod& m, std::vector<BatchMember>& pool, size_t keep) {
  const int K = m.K, N = m.D.N;
  std::stable_sort(pool.begin(), pool.end(), [](const BatchMember& a, const BatchMember& b) { return a.ll > b.ll; });
  std::vector<BatchMember> out;
  for (auto& p : pool) {
    bool dup = false;
    for (const auto& q : out)
      if (q_distance(p.x.data() + m.nP, q.x.data() + m.nP, N, K).max_abs < 0.01) {
        dup = true;
        break;
      }
    if (!dup) out.push_back(std::move(p));
    if (out.size() >= keep) break;
  }
  pool.swap(out);
}

// One batch lineage from the seed fs.seed; x: on return the polished best solution. Returns its log L.
template <class Data, class Mod>
SearchResult run_batch(const Data& D, Mod& m, Vec& x, const FitSettings& fs, const SearchSettings& ss,
                       const BatchSettings& bs, const std::string& table) {
  const int K = m.K, N = D.N;
  const size_t nP = m.nP;
  SearchResult res;
  const double t0 = omp_get_wtime();
  std::vector<BatchMember> pool;
  Vec xb;
  double ll = -INFINITY;
  const size_t keep = (size_t)std::max(bs.starts, bs.pool);
  FitSettings fc = fs;
  fc.prime = 0, fc.minibatch = 0, fc.tol = std::max(fs.tol, ss.tol);
  // crossover generations on a pool: children of the pairs of its best `bs.pool` members, until a generation does
  // not raise the best log L
  auto crossover = [&](std::vector<BatchMember>& pl, const char* what) {
    for (int g = 1; g <= bs.gens && pl.size() >= 2; g++) {
      const double tg = omp_get_wtime(), before = pl[0].ll;
      const size_t np = std::min(pl.size(), (size_t)bs.pool);
      std::vector<BatchMember> kids;
      for (size_t a = 0; a < np; a++)
        for (size_t b = a + 1; b < np; b++) {
          const std::vector<int> col = match_columns(pl[a].x.data() + nP, pl[b].x.data() + nP, N, K);
          Vec z = pl[a].x;
          for (int i = 0; i < N; i++)
            for (int k = 0; k < K; k++)
              z[nP + (size_t)i * K + k] = 0.5 * (pl[a].x[nP + (size_t)i * K + k] + pl[b].x[nP + (size_t)i * K + col[k]]);
          m.project(z.data());
          fit_P_to_Q(m, z, ss);
          Fitter<Mod> fit(m, fc);
          fit.verbose = false;
          const FitResult r = fit.run(z);
          res.refits++;
          kids.push_back({std::move(z), r.loglik});
        }
      for (auto& k : kids) pl.push_back(std::move(k));
      batch_select(m, pl, keep);
      say("Batch crossover %s %d: %zu children; best loglik %f (%+.2f), %zu distinct kept (%.1f sec)\n", what, g,
          np * (np - 1) / 2, pl[0].ll, pl[0].ll - before, pl.size(), omp_get_wtime() - tg);
      if (!(pl[0].ll > before + 1)) break;  // gains below 1 are fit noise at the loose tolerance
    }
  };
  for (int round = 0; round < bs.rounds; round++) {
    const double before_round = ll;
    // 1. a batch of random starts, improved by crossover within it
    const double t1 = omp_get_wtime();
    std::vector<BatchMember> batch;
    for (int s = 0; s < bs.starts; s++) {
      FitSettings fr = fs;
      fr.seed = fs.seed * 1000 + round * 100 + s;
      fr.tol = std::max(fs.tol, ss.tol);
      Vec z(x.size());
      std::mt19937_64 rng(fr.seed);
      Fitter<Mod> fit(m, fr);
      fit.verbose = false;
      fit.init_random(z, rng);
      const FitResult r = fit.run(z);
      batch.push_back({std::move(z), r.loglik});
    }
    batch_select(m, batch, keep);
    say("Batch round %d: %d random starts, %zu distinct; best loglik %f (%.1f sec)\n", round + 1, bs.starts,
        batch.size(), batch[0].ll, omp_get_wtime() - t1);
    crossover(batch, "in batch");
    // 2. merged with the pool of the earlier rounds, crossover across them
    if (pool.empty()) {
      pool.swap(batch);
    } else {
      for (auto& u : batch) pool.push_back(std::move(u));
      batch_select(m, pool, keep);
      crossover(pool, "in pool");
    }
    xb = pool[0].x;
    ll = pool[0].ll;
    // 3. flips from every other distinct member, repeated while any is kept
    if (bs.flips) {
      const double tf = omp_get_wtime();
      int kept = 0, tried = 0;
      for (int pass = 0, changed = 1; changed && pass < 3; pass++) {
        changed = 0;
        for (size_t u = 1; u < pool.size(); u++) {
          const QDistance qd = q_distance(pool[u].x.data() + nP, xb.data() + nP, N, K);
          if (qd.max_abs < 0.01 || qd.n_diff > bs.flip_frac * N) continue;
          const std::vector<float> Qo(pool[u].x.begin() + nP, pool[u].x.end());
          char w[64];
          std::snprintf(w, sizeof w, "batch <- member %zu", u + 1);
          const FlipResult f = cross_flip(m, xb, Qo, fs, ss, w, bs.flip_cap);
          ll = f.loglik, kept += f.kept, tried += f.flips, changed |= f.kept > 0;
        }
      }
      say("Batch flips: %d of %d kept; loglik %f (%.1f sec)\n", kept, tried, ll, omp_get_wtime() - tf);
      pool[0] = {xb, ll};  // the flipped best replaces its parent in the pool
      batch_select(m, pool, keep);
    }
    if (bs.rounds > 1 && round > 0 && !(ll > before_round + 1)) {
      say("Batch round %d: no gain over the previous round; stopping\n", round + 1);
      break;
    }
  }
  x = xb;
  // 4. split-merge moves from the best, or 5. polish
  if (bs.sm > 0) {
    SearchSettings s2 = ss;
    s2.patience = bs.sm, s2.budget = bs.sm_budget;
    const SearchResult sr = run_search(D, m, x, ll, fs, s2, 0, table);
    res.loglik = sr.loglik, res.iterations = sr.iterations, res.accepted = sr.accepted;
  } else {
    FitSettings fp = fs;
    fp.prime = 0, fp.minibatch = 0;
    Fitter<Mod> fit(m, fp);
    fit.verbose = false;
    const FitResult r = fit.run(x);
    res.loglik = r.loglik, res.iterations = r.iterations;
  }
  say("Batch: polished loglik %f (%.1f sec in all)\n", res.loglik, omp_get_wtime() - t0);
  return res;
}
