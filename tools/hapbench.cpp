// hapbench: time the haplotype-cluster model's steps (P step on cluster / SNP windows, Q step, log L, EM)
// at a given solution. usage: hapbench INPUT K KEEP SNP QFILE THREADS [REPS]
#include <omp.h>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>
#include "../src/linalg.hpp"
#include "../src/hapclust.hpp"
int main(int argc, char** argv) {
  const std::string in = argv[1], keep = argv[3], snp = argv[4], qf = argv[5];
  const int K = std::atoi(argv[2]), T = std::atoi(argv[6]), R = argc > 7 ? std::atoi(argv[7]) : 5;
  omp_set_num_threads(T);
  HapData D = read_hapclusters(in, keep, snp);
  HapModel m(D, K);
  std::vector<double> x(m.size()), y(m.size());
  std::ifstream f(qf);
  for (size_t t = 0; t < m.nQ; t++) f >> x[m.nP + t];
  for (size_t t = 0; t < m.nP; t++) x[t] = 1.0;
  m.normalise_start(x.data());
  m.project(x.data());
  double ll;
  m.fit_P(x.data(), 1e-3, 30, ll);
  std::printf("N %d, cluster windows %d (rows %d), SNP windows %d, log L %.3f\n", D.N, D.Wc, D.Jc, D.M - D.Wc, ll);
  auto bench = [&](const char* name, auto&& fn) {
    fn();
    const double t0 = omp_get_wtime();
    for (int r = 0; r < R; r++) fn();
    std::printf("%-22s %8.1f ms\n", name, 1e3 * (omp_get_wtime() - t0) / R);
  };
  bench("P step, all", [&] { m.sqp_P(x.data() + m.nP, x.data(), y.data()); });
  bench("P step, cluster wins", [&] { m.sqp_P(x.data() + m.nP, x.data(), y.data(), 0, D.Wc); });
  bench("P step, SNP wins", [&] { m.sqp_P(x.data() + m.nP, x.data(), y.data(), D.Wc, D.M); });
  bench("Q step", [&] { m.sqp_Q(x.data(), x.data() + m.nP, y.data() + m.nP); });
  bench("log L", [&] { m.loglik(x.data()); });
  bench("EM", [&] { m.em(x.data(), y.data()); });
  return 0;
}
