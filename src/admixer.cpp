// admixer: maximum-likelihood ancestry estimation under the ADMIXTURE model from called genotypes (PLINK
// .bed, with ADMIXTURE's command line, input and output), under the NGSadmix model from genotype
// likelihoods (beagle files), or under hapla's multinomial model from haplotype clusters (hapla .bca, optionally
// with weighted SNPs; hapclust.hpp). Algorithm: block relaxation with Newton/QP steps and quasi-Newton
// acceleration (as ADMIXTURE), evaluated with BLAS, from a random start; for called genotypes after 5 EM
// steps and a mini-batch warm-up.
#include <omp.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "beagle.hpp"
#include "evaladmix.hpp"
#include "fit.hpp"
#include "hapclust.hpp"
#include "joint.hpp"
#include "io.hpp"
#include "log.hpp"
#include "model.hpp"
#include "multistart.hpp"
#include "parental.hpp"
#include "search.hpp"
#include "batch.hpp"
#include "svdstart.hpp"

static const char* VERSION = "0.2.13";

static void usage(int code) {
  std::printf(
      "admixer %s: ancestry estimation under the ADMIXTURE model (called genotypes) or the NGSadmix model\n"
      "(genotype likelihoods)\n\n"
      "usage: admixer [options] inputFile K\n\n"
      "  inputFile  a PLINK .bed file (with .bim and .fam next to it), a beagle genotype likelihood file\n"
      "             (.beagle.gz, .beagle or any other .gz file, as written by ANGSD and read by NGSadmix), or\n"
      "             haplotype clusters from hapla cluster: PREFIX.bca (with .win and .ids) or a .filelist file\n"
      "             with one such PREFIX per line (e.g. one per chromosome)\n"
      "  K          number of ancestral populations\n\n"
      "Output (working directory): inputBasename.K.Q, inputBasename.K.P.gz, inputBasename.K.corres.txt and\n"
      "inputBasename.K.log\n\n"
      "options:\n"
      "  -jX, -j X           use X threads (default 8)\n"
      "  --seed=X, -s X      random seed (default 43; 'time' uses the clock)\n"
      "  -C=X, -C X          stop when the log-likelihood improves by less than X (default 1e-4)\n"
      "  -o NAME, --out=NAME output prefix NAME instead of inputBasename\n"
      "  --no-gzip           write NAME.K.P uncompressed instead of NAME.K.P.gz\n"
      "  --no-P              do not write the P matrix (e.g. for benchmarks)\n"
      "  --supervised        supervised analysis: reads inputBasename.pop (one line per individual,\n"
      "                      a population name, or '-' if unknown); labelled individuals are held at\n"
      "                      their population; K must equal the number of population names\n"
      "  -P                  projection: reads inputBasename.K.P.in (or .P.in.gz) and estimates Q with P fixed\n"
      "  --pseudohaploid     PLINK input: one allele per individual and SNP (ancient DNA pseudohaploid calls,\n"
      "                      inbred individuals, X chromosome); homozygous calls (0/2) give that allele, and\n"
      "                      heterozygous calls a random allele from a fixed hash of the SNP and individual\n"
      "                      numbers (the same in every run, independent of --seed). P is the frequency of A2\n"
      "                      as usual; log-likelihoods are those of the haploid model. Not with --parental or\n"
      "                      --paired\n"
      "  --no-evaladmix      do not write NAME.K.corres.txt, the evalAdmix correlation of residuals\n"
      "                      (corrected estimator of van Waaij et al. 2023, for GLs on the posterior expected\n"
      "                      genotypes; plot with evalAdmix's visFuns.R). It needs memory ~ 48 N^2 bytes, so it\n"
      "                      is skipped for N > 20000 individuals unless --evaladmix is given\n"
      "  --parental          also write NAME.K.parental: the admixture proportions of each individual's two\n"
      "                      parents, given P (the model of NGSremix -bothanc), and the log-likelihoods of this\n"
      "                      model and of the ADMIXTURE model (gain >> 1: parents of different ancestry; gains\n"
      "                      below 10 are reported as 0, with both parents = Q; LD inflates the gains)\n"
      "  --paired            also write NAME.K.paired: the probabilities of each unordered pair of ancestries of\n"
      "                      the two alleles at a SNP (K(K+1)/2 per individual), given P (its cost grows as K^4)\n"
      "  --from=PREFIX       no fit: read P and Q of an earlier run (PREFIX.K.P[.gz], PREFIX.K.Q) and write\n"
      "                      NAME.K.parental (unless --paired alone is given), --paired and --evaladmix outputs\n"
      "                      only; the log goes to NAME.K.from.log. Use the same input and filters as that run\n"
      "  --search[=X]        search for a better optimum by split-merge moves (merge two components, split\n"
      "                      another) from a random start, within a budget of X standard runs (default 20; it\n"
      "                      stops earlier after 6 rounds without an improvement); writes NAME.K.search (every\n"
      "                      move tried). For hard data (many local optima, large K); see DETAILS.md.\n"
      "                      With --conv X: independent searches until X agree (or -m), then the searches are\n"
      "                      mixed (single individuals' states, cross-flips) into one more result, which is\n"
      "                      written if it is a better solution; the log then says it is not a converged one\n"
      "  --search-patience=R  stop a search after R rounds in a row without an improvement (default 6; 0 =\n"
      "                      use the whole budget, slower but safer)\n"
      "  --search-abort-frac=F  stop a refit after its warm-up if it is more than F |log L| below the current\n"
      "                      solution, or back at it (default 0.001; 0 = off)\n"
      "  --search-order=split|random  try first the splits of components whose individuals fall clearly into\n"
      "                      two groups (default), or in random order\n"
      "  --svd[=0|1]         start from a randomised SVD of the genotypes + alternating least squares (as\n"
      "                      fastmixture) instead of a random start (with --conv: the first run only)\n"
      "  --Qin=FILE          start from this Q (N x K, e.g. NAME.K.Q of an earlier run) instead of a random\n"
      "                      start; P is fitted to it (20 EM steps with Q fixed) unless --Pin is given\n"
      "  --Pin=FILE          with --Qin: start from this P (M x K, NAME.K.P[.gz]; GLs: the sites kept by the\n"
      "                      same filters)\n"
      "  --conv X            convergence test with several starts (seeds seed, seed+1, ...): stop when X runs\n"
      "                      agree with the best run (highest likelihood); writes the best run and NAME.K.conv\n"
      "  -m X, --max_runs=X  with --conv: at most X runs (default 10)\n"
      "  --conv_thres=X      with --conv: runs agree if the largest difference in any Q entry, after matching\n"
      "                      ancestries, is below X (default 0.01)\n"
      "genotype likelihood (beagle) input, defaults as NGSadmix:\n"
      "  --minMaf=X          keep sites with X < MAF < 1-X (default 0.05; 0 = keep all)\n"
      "  --misTol=X          GLs with max - min < X count as missing (default 0.05)\n"
      "  --minInd=X          keep sites with more than X individuals with data (default 0 = off)\n"
      "  --keep-missing      use the missing GL entries as data (as NGSadmix's EM) instead of leaving them out\n"
      "two inputs for the same individuals (a joint model with one Q):\n"
      "  --input2=FILE       a second input: a PLINK .bed or a beagle file (any input not ending in .bed); with\n"
      "                      haplotype clusters as the main input also phased SNPs (.gt.gz, as --snp). log L =\n"
      "                      log L(input) + W log L(input2), each input with its own P (NAME.K.P.gz and\n"
      "                      NAME.K.input2.P.gz). Clusters + a .bed or .gt.gz: the SNPs of each window weighted as\n"
      "                      in hapla admix --bcf (--snp), times W. Individuals are matched by ID where both inputs\n"
      "                      have IDs (.fam IID, .ids); a beagle file must list the same individuals in the same\n"
      "                      order. No warm-up, --supervised, -P, --svd, --Pin, --from, evalAdmix or parental output\n"
      "  --input2-weight=auto|W|FILE  the weights of the second input's sites. auto (default): with haplotype clusters\n"
      "                      as the main input, each cluster window (region) counts the same in both inputs: a site\n"
      "                      in a window with 15 sites of the second input weighs 1/15 (beagle sites are placed by\n"
      "                      their marker names, chr_pos; sites outside every window are left out); without clusters\n"
      "                      every site weighs 1. W: the auto weights times W. FILE: a weight per site, as given: one\n"
      "                      per line, in the input's order (all its sites, before the beagle filters)\n"
      "haplotype cluster (hapla) input, the model of hapla admix:\n"
      "  --keep=FILE         use only the individuals listed in FILE (one ID per line, as in the .ids files)\n"
      "  --snp=FILE          add phased SNPs as in hapla admix --bcf (rdc143/hapla): each SNP inside a cluster window\n"
      "                      counts with weight 1/(number of SNPs in that window). FILE: gzipped text with a header\n"
      "                      '#CHROM POS id1 id2 ...' and lines 'chrom pos a|b a|b ...' (see README.md)\n"
      "  --Qin, --Pin        as above; without --Pin, P is fitted to Q by Newton steps; --Pin takes NAME.K.P[.gz]\n"
      "                      and, with --snp, NAME.K.snp.P[.gz] as FILE1,FILE2; --prime=0 --max-iter=0 evaluates\n"
      "                      the log-likelihood of Q, P\n"
      "  Output: NAME.K.Q, NAME.K.ids, NAME.K.P.gz (cluster rows of all windows, in input order; one column per\n"
      "  ancestry, as hapla's .P), NAME.K.snp.P.gz (with --snp: rows for allele 0 and allele 1 of each SNP).\n"
      "  Not available: --supervised, -P, --minibatch, --parental, --paired, --from, evalAdmix, --svd\n"
      "advanced:\n"
      "  --bound=X           P in [X, 1-X], Q >= X (default 1e-5 for genotypes as ADMIXTURE, 1e-9 for GLs as NGSadmix)\n"
      "  --prime=X           EM steps before the main algorithm (default 5 for genotypes, 0 for GLs)\n"
      "  --minibatch=X       initial number of mini-batches of the warm-up (default 32 for genotypes, 0 = off for GLs)\n"
      "  --hess=exact|em     GLs: curvature of the Newton steps (default exact; em = ADMIXTURE's EM-type weight)\n"
      "  --hess-float=X      Newton Hessians from single-precision matrix products in the quasi-Newton phase:\n"
      "                      1 on, 0 off (exact double precision), auto (default): on for called genotypes\n"
      "                      with K >= 8, off for genotype likelihoods\n"
      "  --smallk=X          1 (default): register-blocked kernels for K = 2-7 in the Newton steps; 0: OpenBLAS\n"
      "  --qn-damp=X         retry a rejected quasi-Newton extrapolation up to X times with the step scaled by\n"
      "                      --qn-damp-factor (default X = 2, factor 0.5; X = 0: ADMIXTURE's rule, F(F(x)) at once)\n"
      "  -h, --help          this help\n",
      VERSION);
  std::exit(code);
}

// Option value in "-C=X", "-CX" or "-C X" form; advances a for the last form.
static std::string opt_value(int argc, char** argv, int& a, const std::string& flag) {
  std::string o = argv[a];
  if (o.size() > flag.size()) return o[flag.size()] == '=' ? o.substr(flag.size() + 1) : o.substr(flag.size());
  if (a + 1 >= argc) usage(1);
  return argv[++a];
}

struct Options {
  FitSettings fs;
  GLFilter glf;
  int threads = 8, K = 0, conv = 0, max_runs = 10;
  double conv_thres = 0.01, bound = -1;  // bound < 0: the data type's default
  int prime = -1, minibatch = -1;        // < 0: the data type's default
  std::string input, prefix, out, hess = "exact";
  bool supervised = false, projection = false, evaladmix = true, evaladmix_forced = false, gz = true, write_P = true;
  bool smallk = true, parental = false, paired = false, pseudohaploid = false;
  std::string from;  // --from: P and Q of an earlier run, no fit
  std::string qin, pin;  // --Qin/--Pin: start from this Q (and P)
  std::string keep, snp;  // haplotype clusters: --keep, --snp
  std::string input2;     // --input2: a second input for the same individuals (joint model, shared Q)
  // --input2-weight: auto (default: each haplotype-cluster window counts the same in both inputs, a second-input site
  // in window w weighs 1/(second-input sites in w)), a number W (auto x W), or FILE (a weight per site, as given)
  double input2_weight = 1;
  bool input2_wnum = false;  // a number was given
  std::string input2_wfile;
  SearchSettings ss;
  BatchSettings bs;
  bool batch = false;  // --search-batch=B: batch lineages (batch.hpp) instead of the split-merge search
  bool search = false;  // --search
  int svd = 0;          // --svd: SVD/ALS start (the first run of --conv)
  std::string thread_note;  // why -j was capped, or that it exceeds the physical cores (printed in the log)  // --smallk: register-blocked kernels for small K instead of OpenBLAS in the Newton steps
};

static bool is_hapclust(const std::string& f) { return ends_with(f, ".bca") || ends_with(f, ".filelist"); }
static bool is_beagle(const std::string& f) { return !ends_with(f, ".bed") && !is_hapclust(f); }

// The number of threads OpenBLAS was compiled for (MAX_THREADS in its configuration string; 0 if unknown).
// The pthread builds of OpenBLAS 0.3.20 shipped with Ubuntu (MAX_THREADS=64) crash when more OpenMP threads than
// that call it at the same time, even single-threaded; the static release build uses NUM_THREADS=256.
static int openblas_max_threads() {
  const char* c = openblas_get_config();
  const char* p = c ? std::strstr(c, "MAX_THREADS=") : nullptr;
  return p ? std::atoi(p + 12) : 0;
}
// Physical cores of the machine (distinct package/core ids in /sys; 0 if unknown).
static int physical_cores() {
  std::set<std::pair<int, int>> cores;
  for (int c = 0;; c++) {  // cpu0, cpu1, ... until the first missing one
    const std::string d = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
    std::ifstream fp(d + "physical_package_id"), fc(d + "core_id");
    int pk, co;
    if (!(fp >> pk) || !(fc >> co)) break;
    cores.insert({pk, co});
  }
  return (int)cores.size();
}
// input path without its extension: data.bed -> data, data.beagle.gz -> data, data.gz -> data
static std::string input_prefix(const std::string& f) {
  std::string p = f;
  for (const char* e : {".gz", ".beagle", ".bed", ".bca", ".filelist"})
    if (ends_with(p, e)) p = p.substr(0, p.size() - std::string(e).size());
  return p;
}

// The outputs after a fit (or after reading P and Q with --from): evalAdmix, parental and paired ancestry.
template <class Data>
static void post_fit(const Data& D, Options& o, const Model<Data>& m, const Vec& x, const std::string& pre) {
  const int K = o.K;
  if (o.evaladmix && D.N > 20000 && !o.evaladmix_forced) {
    say("evalAdmix skipped: %d individuals would need ~%.0f GB of memory (use --evaladmix to force)\n", D.N,
        48.0 * D.N * D.N / 1e9);
    o.evaladmix = false;
  }
  if (o.evaladmix) {
    const double te = omp_get_wtime();
    std::vector<double> cor;
    if constexpr (std::is_same_v<Data, Genotypes>)
      cor = evaladmix_corrected(D, x.data(), x.data() + m.nP, K, o.threads);
    else
      cor = evaladmix_gl(D, x.data(), x.data() + m.nP, K, o.glf.misTol, m.PMIN, m.PMAX, o.threads);
    write_corres(pre + ".corres.txt", cor, D.N);
    say("evalAdmix correlation of residuals written to %s.corres.txt (%.2f sec)\n", pre.c_str(), omp_get_wtime() - te);
  }
  const bool paired = o.paired;
  if (o.parental || paired) {
    const auto pr = parental::estimate(D, x.data(), x.data() + m.nP, K, o.parental, paired);
    if (o.parental) {
      parental::write(pre + ".parental", pr, D.N, K, false);
      say("Parental admixture written to %s.parental (%d of %d individuals with parents of different ancestry; %d passes, "
          "%.2f sec)\n", pre.c_str(), pr.n_split, D.N, pr.passes_par, pr.sec_par);
    }
    if (paired) {
      parental::write(pre + ".paired", pr, D.N, K, true);
      say("Paired ancestry written to %s.paired (%d passes, %.2f sec)\n", pre.c_str(), pr.passes_pair, pr.sec_pair);
    }
  }
}

// IIDs (column 2) of the .fam of a .bed
static std::vector<std::string> read_fam_ids(const std::string& bed) {
  const std::string fam = strip_extension(bed) + ".fam";
  std::ifstream f(fam);
  if (!f) throw std::runtime_error("cannot open " + fam);
  std::vector<std::string> ids;
  for (std::string line; std::getline(f, line);) {
    std::istringstream is(line);
    std::string fid, iid;
    if (is >> fid >> iid) ids.push_back(iid);
  }
  return ids;
}
// The genotypes of G (individuals gids) for the individuals want, in that order
static Genotypes reorder_individuals(const Genotypes& G, const std::vector<std::string>& gids,
                                     const std::vector<std::string>& want, const std::string& name) {
  std::map<std::string, int> index;
  for (size_t i = 0; i < gids.size(); i++) index[gids[i]] = i;
  std::vector<int> src(want.size());
  for (size_t i = 0; i < want.size(); i++) {
    auto it = index.find(want[i]);
    if (it == index.end()) throw std::runtime_error("individual " + want[i] + " is missing from " + name);
    src[i] = it->second;
  }
  Genotypes R;
  R.haploid = G.haploid;
  R.resize(G.M, (int)want.size());
#pragma omp parallel for schedule(static)
  for (int j = 0; j < G.M; j++)
    for (int i = 0; i < R.N; i++) R.set(j, i, G.get(j, src[i]));
  R.count_observed();
  return R;
}

template <class D> struct is_joint : std::false_type {};
template <class DA, class DB> struct is_joint<JointData<DA, DB>> : std::true_type {};

// Everything after reading the data; Data = Genotypes (PLINK), GLData (beagle), HapData (hapla clusters) or
// JointData (two inputs, --input2).
template <class Data>
static void analyse(Data& D, Options& o, double t0) {
  const bool gl = std::is_same_v<Data, GLData>;
  constexpr bool hap = std::is_same_v<Data, HapData>;
  constexpr bool joint = is_joint<Data>::value;
  constexpr bool plain = !hap && !joint;  // a single SNP data set (Model<Data>)
  using ModelT = typename ModelOf<Data>::type;
  const int K = o.K;
  FitSettings& fs = o.fs;
  if constexpr (plain) if (!o.from.empty()) {  // --from: P and Q of an earlier run; no fit
    Model<Data> m(D, K);
    m.set_bound(o.bound);
    Vec x(m.size());
    const std::string pre_in = o.from + "." + std::to_string(K);
    std::string fp = pre_in + ".P";
    if (!std::ifstream(fp) && std::ifstream(fp + ".gz")) fp += ".gz";
    read_matrix(fp, x.data(), D.M, K);
    read_matrix(pre_in + ".Q", x.data() + m.nP, D.N, K);
    m.project(x.data());  // the written values are rounded (P to 0 below 5e-7)
    say(gl ? "Size of GL data: %dx%d\n" : "Size of G: %dx%d\n", D.N, D.M);
    say("Threads: %d\n", o.threads);
    say("No fit: P read from %s and Q from %s.Q\n", fp.c_str(), pre_in.c_str());
    say("Loglikelihood: %f\n", m.loglik(x.data()));
    post_fit(D, o, m, x, o.out + "." + std::to_string(K));
    return;
  }
  say("Random seed: %lu\n", fs.seed);
  if (joint)
    say("Point estimation method: Block relaxation algorithm, joint model of two inputs with a shared Q (log L = "
        "log L1 + %g log L2)\n", o.input2_weight);
  else if (hap)
    say("Point estimation method: Block relaxation algorithm (Newton/QP steps for the P columns of each window and "
        "each row of Q)\n");
  else if (gl)
    say("Point estimation method: Block relaxation algorithm (Newton/QP steps with the %s curvature of the GL "
        "likelihood, BLAS kernels)\n", o.hess == "em" ? "EM-type" : "exact");
  else
    say("Point estimation method: Block relaxation algorithm (Newton/QP steps, BLAS kernels)\n");
  say("Convergence acceleration algorithm: QuasiNewton, %d secant conditions", fs.qn_secants);
  if (fs.qn_damp > 0) say(", rejected extrapolations retried %dx with the step scaled by %g", fs.qn_damp, fs.qn_damp_factor);
  say("\n");
  if (fs.hess_float > 0)
    say("Newton Hessians of the main algorithm: single-precision matrix products (--hess-float=0: double)%s\n",
        gl ? "; not recommended for genotype likelihoods" : "");
  if constexpr (plain)
    if (o.smallk && K >= 2 && K <= Model<Data>::SMALLK_MAX && smallk::available())
      say("Newton steps: register-blocked kernels for K = %d instead of OpenBLAS (--smallk=0: OpenBLAS)\n", K);
  say("Point estimation will terminate when objective function delta < %g\n", fs.tol);
  if constexpr (hap) {
    say("Size of data: %d individuals, %d cluster windows with %d clusters", D.N, D.Wc, D.Jc);
    if (D.M > D.Wc) say(", %d SNPs (weight %.1f window equivalents)", D.M - D.Wc, D.Wsum - D.Wc);
    say("\n");
  } else if constexpr (joint) {
    say("Size of data: %d individuals; input 1: %d %s; input 2: %d %s (weight %g)\n", D.N, D.a.M,
        std::is_same_v<decltype(D.a), const HapData&> ? "cluster windows" : "sites", D.b.M, "sites", D.wb);
  } else {
    say(gl ? "Size of GL data: %dx%d\n" : "Size of G: %dx%d\n", D.N, D.M);
  }
  say("Threads: %d\n", o.threads);
  if (!o.thread_note.empty()) say("%s", o.thread_note.c_str());

  // Supervised mode: population labels from inputBasename.pop, columns in order of first appearance
  std::vector<int> label(D.N, -1);
  if (o.supervised) {
    const std::string fn = o.prefix + ".pop";
    std::ifstream in(fn);
    if (!in) throw std::runtime_error("supervised mode needs " + fn);
    std::map<std::string, int> id;
    std::string s;
    int i = 0;
    while (in >> s) {
      if (i >= D.N) throw std::runtime_error(fn + " has more lines than individuals");
      if (s != "-") {
        auto it = id.find(s);
        if (it == id.end()) it = id.emplace(s, (int)id.size()).first;
        label[i] = it->second;
      }
      i++;
    }
    if (i != D.N) throw std::runtime_error(fn + " has fewer lines than individuals");
    if ((int)id.size() != K)
      throw std::runtime_error(fn + " names " + std::to_string(id.size()) + " populations but K = " + std::to_string(K));
    say("Supervised analysis mode: %d labelled individuals\n",
        (int)std::count_if(label.begin(), label.end(), [](int l) { return l >= 0; }));
  }

  // The mini-batch warm-up uses contiguous SNP batches: shuffle the SNP order once (undone on output).
  std::vector<int> perm(D.M);
  std::iota(perm.begin(), perm.end(), 0);
  if constexpr (plain)
    if (!o.projection && fs.minibatch > 1) {
      std::mt19937_64 prng(fs.seed + 1);
      std::shuffle(perm.begin(), perm.end(), prng);
      D.permute(perm);
    }

  ModelT m(D, K);
  if constexpr (plain) m.use_smallk_kernels = o.smallk;
  if constexpr (joint) {
    m.b.use_smallk_kernels = o.smallk;
    if constexpr (!std::is_same_v<typename ModelT::MA, HapModel>) m.a.use_smallk_kernels = o.smallk;
  }
  m.set_bound(o.bound);
  Vec x0(m.size());  // fixed parts (projection P, supervised rows) shared by all runs
  if constexpr (hap) {
    if (!o.qin.empty()) {
      read_matrix(o.qin, x0.data() + m.nP, D.N, K);
      if (!o.pin.empty()) {  // cluster rows of P (NAME.K.P), then with --snp the SNP rows (NAME.K.snp.P)
        std::vector<std::string> files;
        std::stringstream ss(o.pin);
        for (std::string t; std::getline(ss, t, ',');) files.push_back(t);
        if (files.size() == 1 && D.M > D.Wc)
          read_matrix(files[0], x0.data(), D.J, K);  // all rows in one file
        else if (files.size() == 1 || (files.size() == 2 && D.M > D.Wc)) {
          read_matrix(files[0], x0.data(), D.Jc, K);
          if (files.size() == 2) read_matrix(files[1], x0.data() + (size_t)D.Jc * K, D.J - D.Jc, K);
        } else {
          throw std::runtime_error("--Pin: one file, or cluster P and SNP P as FILE1,FILE2 (with --snp)");
        }
      }
    }
  } else if (o.projection) {
    std::string fn = o.prefix + "." + std::to_string(K) + ".P.in";
    if (!std::ifstream(fn) && std::ifstream(fn + ".gz")) fn += ".gz";
    read_matrix(fn, x0.data(), D.M, K);
    m.pfix = true;
    say("Projection mode: P read from %s and held fixed\n", fn.c_str());
  }
  if (!hap && !o.qin.empty()) {
    read_matrix(o.qin, x0.data() + m.nP, D.N, K);
    if (!o.pin.empty()) {  // P rows in input order; row j of the model is input row perm[j]
      Vec Pin(m.nP);
      read_matrix(o.pin, Pin.data(), D.M, K);
      for (int j = 0; j < D.M; j++)
        std::copy(Pin.begin() + (size_t)perm[j] * K, Pin.begin() + (size_t)(perm[j] + 1) * K, x0.begin() + (size_t)j * K);
    }
  }
  if constexpr (plain)
    if (o.supervised) {
      for (int i = 0; i < D.N; i++)
        if (label[i] >= 0) {
          double* q = x0.data() + m.nP + (size_t)i * K;
          for (int k = 0; k < K; k++) q[k] = k == label[i];
          m.qfix[i] = 1;
        }
    }
  // One run per seed: seed, seed+1, ... (a single run without --conv).
  const int nruns = o.conv > 0 ? o.max_runs : 1;
  if (o.conv > 0)
    say("Convergence test: up to %d runs (seeds %lu-%lu); converged when %d runs agree with the best run "
        "(max |dQ| < %g)\n", nruns, fs.seed, fs.seed + nruns - 1, o.conv, o.conv_thres);
  struct Run {
    unsigned long seed;
    double loglik, seconds;
    int iters;
    std::vector<float> Q;
    QDistance d;
    bool agrees = false;
    bool mix = false;  // the mixed result of --conv --search (not a run)
  };
  std::vector<Run> runs;
  std::vector<Vec> xs;  // --search with --conv: every search's solution (P and Q), for the mixing
  Vec x, best_x;
  int best = -1, agreeing = 0;
  for (int r = 0; r < nruns; r++) {
    const double t_run = omp_get_wtime();
    FitSettings fr = fs;
    fr.seed = fs.seed + r;
    x = x0;
    std::mt19937_64 rng(fr.seed);
    Fitter<ModelT>(m, fr).init_random(x, rng);
    if constexpr (hap) {
      if (!o.qin.empty()) {  // given start: Q (and P) from x0; no EM priming unless asked for
        std::copy(x0.begin() + m.nP, x0.end(), x.begin() + m.nP);
        if (!o.pin.empty()) std::copy(x0.begin(), x0.begin() + m.nP, x.begin());
        m.project(x.data());
        if (o.pin.empty()) {  // P fitted to the given Q (Q fixed)
          double llp;
          const int steps = m.fit_P(x.data(), fs.tol, 1000, llp);
          if (r == 0) say("Start: Q from %s; P fitted to it in %d Newton steps, loglik %f\n", o.qin.c_str(), steps, llp);
        } else if (r == 0) {
          say("Start: Q from %s, P from %s\n", o.qin.c_str(), o.pin.c_str());
        }
        fr.prime = o.prime >= 0 ? o.prime : 0;
      }
    } else if constexpr (joint) {
      if (!o.qin.empty()) {  // given start: Q from x0, each input's P fitted to it
        std::copy(x0.begin() + m.nP, x0.end(), x.begin() + m.nP);
        m.project(x.data());
        fit_P_to_Q(m, x, o.ss);
        if (r == 0) say("Start: Q from %s, P of each input fitted to it\n", o.qin.c_str());
        fr.prime = o.prime >= 0 ? o.prime : 0;
      }
    } else if (o.supervised && !o.projection) {
      D.supervised_start(label, K, x.data(), m.PMIN, m.PMAX);
    }
    if constexpr (plain) if (!o.qin.empty()) {  // given start: Q (and P) from x0; no EM priming or warm-up unless asked for
      std::copy(x0.begin() + m.nP, x0.end(), x.begin() + m.nP);
      if (!o.pin.empty()) std::copy(x0.begin(), x0.begin() + m.nP, x.begin());
      m.project(x.data());
      if (o.pin.empty()) {  // P fitted to the given Q: EM steps with every row of Q held fixed
        Vec y(x.size());
        std::fill(m.qfix.begin(), m.qfix.end(), 1);
        for (int e = 0; e < o.ss.p_em; e++) {
          m.em(x.data(), y.data());
          x.swap(y);
        }
        std::fill(m.qfix.begin(), m.qfix.end(), 0);
      }
      say("Start: Q from %s, P %s\n", o.qin.c_str(),
          o.pin.empty() ? ("fitted to it (" + std::to_string(o.ss.p_em) + " EM steps)").c_str() : ("from " + o.pin).c_str());
      fr.prime = o.prime >= 0 ? o.prime : 0;
      fr.minibatch = o.minibatch >= 0 ? o.minibatch : 0;
    }
    if constexpr (plain) if (r == 0 && o.qin.empty() && o.svd == 1) {
      // SVD/ALS start (svdstart.hpp); it replaces the EM priming and the warm-up unless they are asked for
      const SvdInfo si = svd_start(D, m, x, fr.seed);
      say("Start: SVD/ALS (rank %d, %d ALS iterations, %.1f sec)\n", K - 1, si.als_iter, si.seconds);
      fr.prime = o.prime >= 0 ? o.prime : 0;
      fr.minibatch = o.minibatch >= 0 ? o.minibatch : 0;
    }
    if (o.search) fr.tol = std::max(fs.tol, o.ss.tol);  // the start of a search is fitted loosely
    FitResult res;
    if (o.batch) {  // a batch lineage (its own random starts)
      FitSettings fb = fs;
      fb.seed = fr.seed;
      const SearchResult sr = run_batch(D, m, x, fb, o.ss, o.bs,
                                        o.out + "." + std::to_string(K) + (o.conv > 0 ? ".run" + std::to_string(r + 1) : "") + ".search");
      res.loglik = sr.loglik, res.iterations = sr.iterations, res.seconds = omp_get_wtime() - t_run;
    } else {
      Fitter<ModelT> fit(m, fr);
      fit.verbose = r == 0;  // iteration details for the first run only
      res = fit.run(x);
    }
    if (o.search && !o.batch) {  // split-merge search from this fit
      const SearchResult sr =
          run_search(D, m, x, res.loglik, fs, o.ss, o.qin.empty() ? o.ss.start_cost : 0.5,
                     o.out + "." + std::to_string(K) + (o.conv > 0 ? ".run" + std::to_string(r + 1) : "") + ".search");
      res.loglik = sr.loglik, res.iterations = sr.iterations, res.seconds = omp_get_wtime() - t_run;
    }
    Run run{fr.seed, res.loglik, res.seconds, res.iterations,
            std::vector<float>(x.begin() + m.nP, x.end()), QDistance(), false};
    runs.push_back(std::move(run));
    if (best < 0 || res.loglik > runs[best].loglik) best = r, best_x = x;
    if (o.conv == 0) break;
    if (o.search) xs.push_back(x);
    // agreement of every run with the current best run (the best can change, so recompute all)
    agreeing = 0;
    for (auto& u : runs) {
      u.d = q_distance(u.Q.data(), runs[best].Q.data(), D.N, K);
      u.agrees = u.d.max_abs < o.conv_thres;
      agreeing += u.agrees;
    }
    say("Run %d (seed %lu): loglik %f, %d iterations, %.1f sec; max |dQ| to best run %.4f; %d of %d runs agree\n",
        r + 1, fr.seed, res.loglik, res.iterations, res.seconds, runs.back().d.max_abs, agreeing, r + 1);
    if (agreeing >= o.conv) break;
  }
  // the convergence test is that of the independent runs (searches), before any mixing
  const int nrun = runs.size(), best_run = best;
  const char* unit = o.search ? "searches" : "runs";
  QDistance d_mix;  // the mix's distance to the best search
  if (o.search && o.conv > 0 && nrun > 1) {
    // --conv --search: mix the searches, converged or not (agreeing searches can share a local optimum). A copy of
    // the best search takes single individuals' states from each other search it disagrees with (search.hpp,
    // cross_flip), repeated while any flip is kept (at most 3 passes), then polished to -C. The searches are left as
    // they are; the mix is one more result.
    say("Mixing: %d of %d searches agree with the best search (seed %lu); mixing them (cross-flips)\n",
        agreeing, nrun, runs[best].seed);
    const double t_mix = omp_get_wtime();
    Vec xm = xs[best];
    int kept = 0;
    for (int pass = 0, changed = 1; changed && pass < 3; pass++) {
      changed = 0;
      for (int u = 0; u < nrun; u++) {
        if (u == best_run || q_distance(runs[u].Q.data(), xm.data() + m.nP, D.N, K).max_abs < o.conv_thres) continue;
        char w[64];
        std::snprintf(w, sizeof w, "mix <- run %d", u + 1);
        const FlipResult f = cross_flip(m, xm, runs[u].Q, fs, o.ss, w);
        say("Mixing, pass %d: run %d, %d of %d flips kept\n", pass + 1, u + 1, f.kept, f.flips);
        kept += f.kept, changed |= f.kept > 0;
      }
    }
    FitSettings fp = fs;
    fp.prime = 0, fp.minibatch = 0;
    Fitter<ModelT> fit(m, fp);
    fit.verbose = false;
    const FitResult fm = fit.run(xm);
    Run mr{0, fm.loglik, omp_get_wtime() - t_mix, fm.iterations, std::vector<float>(xm.begin() + m.nP, xm.end()),
           QDistance(), false, true};
    runs.push_back(std::move(mr));
    d_mix = q_distance(runs.back().Q.data(), runs[best_run].Q.data(), D.N, K);
    // the mix replaces the best search only if it is another solution with a higher log-likelihood
    if (fm.loglik > runs[best].loglik && d_mix.max_abs >= o.conv_thres) best = nrun, best_x = xm;
    say("Mixing the %d searches: %d flips kept, loglik %f (%+.2f over the best search, max |dQ| %.4f), %.1f sec; %s\n",
        nrun, kept, fm.loglik, fm.loglik - runs[best_run].loglik, d_mix.max_abs, runs.back().seconds,
        best == nrun ? "written as the result" : "the same solution as the best search, which is written");
    for (auto& u : runs) {
      u.d = q_distance(u.Q.data(), runs[best].Q.data(), D.N, K);
      u.agrees = u.d.max_abs < o.conv_thres;
    }
  }
  x = best_x;
  const auto kkt = m.kkt(x.data());
  say("Summary: \n");
  if (o.conv > 0) {
    say("%s: %d of %d %s agree with the best %s (seed %lu, max |dQ| < %g)\n",
        agreeing >= o.conv ? "Converged" : "Not converged", agreeing, nrun, unit,
        o.search ? "search" : "run", runs[best_run].seed, o.conv_thres);
    if (best != best_run && agreeing >= o.conv)
      say("But the mix of the %d searches is a better solution (%+.2f, max |dQ| %.4f to the best search): the\n"
          "agreeing searches share a local optimum. The mix is written; it is the best found, not a converged solution.\n"
          "To check it, run --search with other seeds (e.g. -s %lu, -s %lu) and compare their Q with this one (same\n"
          "solution: max |dQ| < %g)\n", nrun, runs[best].loglik - runs[best_run].loglik, d_mix.max_abs,
          fs.seed + nrun, fs.seed + nrun + 1, o.conv_thres);
    else if (best != best_run)
      say("The result is the mix of the %d searches, the best found but not a converged solution. To check it, run\n"
          "--search with other seeds (e.g. -s %lu, -s %lu) and compare their Q with this one (same solution: max |dQ|\n"
          "< %g)\n", nrun, fs.seed + nrun, fs.seed + nrun + 1, o.conv_thres);
    const std::string fn = o.out + "." + std::to_string(K) + ".conv";
    FILE* fp = std::fopen(fn.c_str(), "w");
    if (!fp) throw std::runtime_error("cannot write " + fn);
    std::fprintf(fp, "run\tseed\tloglik\tloglik_diff\tmax_abs_dQ\tmean_sum_abs_dQ\trmse_dQ\titerations\tseconds\tagrees\n");
    std::vector<size_t> order(runs.size());  // best run first, then by decreasing log-likelihood
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return runs[a].loglik > runs[b].loglik; });
    for (size_t r : order) {
      const Run& u = runs[r];
      const std::string run = u.mix ? "mix" : std::to_string(r + 1), seed = u.mix ? "-" : std::to_string(u.seed);
      std::fprintf(fp, "%s\t%s\t%.6f\t%.6f\t%.6g\t%.6g\t%.6g\t%d\t%.2f\t%d\n", run.c_str(), seed.c_str(), u.loglik,
                   u.loglik - runs[best].loglik, u.d.max_abs, u.d.mean_sum, u.d.rmse, u.iters, u.seconds, (int)u.agrees);
    }
    std::fclose(fp);
    say("Convergence table written to %s\n", fn.c_str());
  }
  say("Converged in %d iterations (%.3f sec)\n", runs[best].iters, omp_get_wtime() - t0);
  say("Loglikelihood: %f\n", runs[best].loglik);
  if constexpr (plain)
    if (gl && o.glf.skip_missing)  // the exact log-likelihood of every entry, NGSadmix's objective
      say("Loglikelihood over all GL entries, missing ones included (as NGSadmix): %f\n", m.loglik(x.data(), true));
  say("Optimality check (max projected gradient): P %.2e, Q %.2e\n", kkt.first, kkt.second);

  say("Writing output files.\n");
  const std::string pre = o.out + "." + std::to_string(K);
  write_matrix(pre + ".Q", x.data() + m.nP, D.N, K);
  if constexpr (joint) {  // evalAdmix and the parental model are for a single SNP data set
    m.split(x.data());
    say("Loglikelihood of input 1: %f; of input 2: %f (times weight %g)\n", m.a.loglik(m.xa.data()) + D.a.ll_offset(),
        m.b.loglik(m.xb.data()) + D.b.ll_offset(), D.wb);
    if (o.write_P) {
      if constexpr (std::is_same_v<typename ModelT::MA, HapModel>) {
        std::ofstream f(pre + ".ids");
        for (const auto& id : D.a.ids) f << id << "\n";
        if (!f) throw std::runtime_error("cannot write " + pre + ".ids");
        write_matrix(pre + (o.gz ? ".P.gz" : ".P"), x.data(), D.a.Jc, K, o.gz);
      } else {
        write_matrix(pre + (o.gz ? ".P.gz" : ".P"), x.data(), D.a.M, K, o.gz);
      }
      write_matrix(pre + (o.gz ? ".input2.P.gz" : ".input2.P"), x.data() + m.nPa, D.b.M, K, o.gz);
    }
  } else if constexpr (hap) {  // evalAdmix and the parental model are for SNP data
    {
      std::ofstream f(pre + ".ids");
      for (const auto& id : D.ids) f << id << "\n";
      if (!f) throw std::runtime_error("cannot write " + pre + ".ids");
    }
    if (o.write_P) {
      write_matrix(pre + (o.gz ? ".P.gz" : ".P"), x.data(), D.Jc, K, o.gz);
      if (D.M > D.Wc)
        write_matrix(pre + (o.gz ? ".snp.P.gz" : ".snp.P"), x.data() + (size_t)D.Jc * K, D.J - D.Jc, K, o.gz);
    }
  } else {
    if (o.write_P) {
      std::vector<double> Pout(m.nP);
      for (int j = 0; j < D.M; j++)
        std::copy(x.begin() + (size_t)j * K, x.begin() + (size_t)(j + 1) * K, Pout.begin() + (size_t)perm[j] * K);
      write_matrix(pre + (o.gz ? ".P.gz" : ".P"), Pout.data(), D.M, K, o.gz);
    }
    post_fit(D, o, m, x, pre);
  }
}

int main(int argc, char** argv) {
  Options o;
  FitSettings& fs = o.fs;
  std::string seed_s = "43";
  std::vector<std::string> pos;
  for (int a = 1; a < argc; a++) {
    const std::string s = argv[a];
    if (s == "-h" || s == "--help") usage(0);
    else if (s.rfind("--seed", 0) == 0) seed_s = opt_value(argc, argv, a, "--seed");
    else if (s.rfind("--out", 0) == 0) o.out = opt_value(argc, argv, a, "--out");
    else if (s == "--supervised") o.supervised = true;
    else if (s == "--evaladmix") o.evaladmix = o.evaladmix_forced = true;
    else if (s == "--no-evaladmix") o.evaladmix = false;
    else if (s == "--parental") o.parental = true;
    else if (s.rfind("--from", 0) == 0) o.from = opt_value(argc, argv, a, "--from");
    else if (s == "--paired") o.paired = true;
    else if (s == "--pseudohaploid") o.pseudohaploid = true;
    else if (s == "--no-gzip") o.gz = false;
    else if (s == "--no-P") o.write_P = false;
    else if (s == "--keep-missing") o.glf.skip_missing = false;
    else if (s == "--svd") o.svd = 1;
    else if (s.rfind("--svd=", 0) == 0) o.svd = std::atoi(s.substr(6).c_str()) != 0;
    else if (s.rfind("--search-abort-frac=", 0) == 0) o.ss.abort_frac = std::atof(s.substr(20).c_str());
    else if (s.rfind("--search-patience=", 0) == 0) o.ss.patience = std::atoi(s.substr(18).c_str());
    else if (s == "--search-order=split") o.ss.order_split = true;
    else if (s == "--search-order=random") o.ss.order_split = false;
    else if (s.rfind("--search-batch=", 0) == 0) o.search = o.batch = true, o.bs.starts = std::atoi(s.substr(15).c_str());
    else if (s.rfind("--batch-pool=", 0) == 0) o.bs.pool = std::atoi(s.substr(13).c_str());
    else if (s.rfind("--batch-gens=", 0) == 0) o.bs.gens = std::atoi(s.substr(13).c_str());
    else if (s.rfind("--batch-flips=", 0) == 0) o.bs.flips = std::atoi(s.substr(14).c_str()) != 0;
    else if (s.rfind("--batch-flip-frac=", 0) == 0) o.bs.flip_frac = std::atof(s.substr(18).c_str());
    else if (s.rfind("--batch-flip-cap=", 0) == 0) o.bs.flip_cap = std::atoi(s.substr(17).c_str());
    else if (s.rfind("--batch-rounds=", 0) == 0) o.bs.rounds = std::atoi(s.substr(15).c_str());
    else if (s.rfind("--batch-sm=", 0) == 0) o.bs.sm = std::atoi(s.substr(11).c_str());
    else if (s.rfind("--batch-sm-budget=", 0) == 0) o.bs.sm_budget = std::atof(s.substr(18).c_str());
    else if (s == "--search") o.search = true;
    else if (s.rfind("--search=", 0) == 0) o.search = true, o.ss.budget = std::atof(s.substr(9).c_str());
    else if (s.rfind("--input2-weight", 0) == 0) {  // a number, or a file of per-site weights
      const std::string v = opt_value(argc, argv, a, "--input2-weight");
      char* e;
      const double w = std::strtod(v.c_str(), &e);
      if (v == "auto") o.input2_weight = 1, o.input2_wnum = false, o.input2_wfile.clear();
      else if (!v.empty() && !*e) o.input2_weight = w, o.input2_wnum = true, o.input2_wfile.clear();
      else o.input2_wfile = v;
    }
    else if (s.rfind("--input2", 0) == 0) o.input2 = opt_value(argc, argv, a, "--input2");
    else if (s.rfind("--keep", 0) == 0) o.keep = opt_value(argc, argv, a, "--keep");
    else if (s.rfind("--snp", 0) == 0) o.snp = opt_value(argc, argv, a, "--snp");
    else if (s.rfind("--Qin", 0) == 0) o.qin = opt_value(argc, argv, a, "--Qin");
    else if (s.rfind("--Pin", 0) == 0) o.pin = opt_value(argc, argv, a, "--Pin");
    else if (s.rfind("--conv_thres", 0) == 0) o.conv_thres = std::atof(opt_value(argc, argv, a, "--conv_thres").c_str());
    else if (s.rfind("--conv", 0) == 0) o.conv = std::atoi(opt_value(argc, argv, a, "--conv").c_str());
    else if (s.rfind("--max_runs", 0) == 0) o.max_runs = std::atoi(opt_value(argc, argv, a, "--max_runs").c_str());
    else if (s.rfind("--max-iter", 0) == 0) fs.max_iter = std::atoi(opt_value(argc, argv, a, "--max-iter").c_str());
    else if (s.rfind("--minMaf", 0) == 0) o.glf.minMaf = std::atof(opt_value(argc, argv, a, "--minMaf").c_str());
    else if (s.rfind("--misTol", 0) == 0) o.glf.misTol = std::atof(opt_value(argc, argv, a, "--misTol").c_str());
    else if (s.rfind("--minInd", 0) == 0) o.glf.minInd = std::atoi(opt_value(argc, argv, a, "--minInd").c_str());
    else if (s.rfind("--bound", 0) == 0) o.bound = std::atof(opt_value(argc, argv, a, "--bound").c_str());
    else if (s.rfind("--prime", 0) == 0) o.prime = std::atoi(opt_value(argc, argv, a, "--prime").c_str());
    else if (s.rfind("--minibatch", 0) == 0) o.minibatch = std::atoi(opt_value(argc, argv, a, "--minibatch").c_str());
    else if (s.rfind("--smallk", 0) == 0) {
      const std::string v = opt_value(argc, argv, a, "--smallk");
      if (v != "0" && v != "1") usage(1);
      o.smallk = v == "1";
    } else if (s.rfind("--hess-float", 0) == 0) {
      const std::string v = opt_value(argc, argv, a, "--hess-float");
      if (v == "auto") fs.hess_float = -1;
      else if (v == "0" || v == "1") fs.hess_float = v == "1";
      else usage(1);
    }
    else if (s.rfind("--hess", 0) == 0) o.hess = opt_value(argc, argv, a, "--hess");
    else if (s.rfind("--qn-damp-factor", 0) == 0)
      fs.qn_damp_factor = std::atof(opt_value(argc, argv, a, "--qn-damp-factor").c_str());
    else if (s.rfind("--qn-damp", 0) == 0) fs.qn_damp = std::atoi(opt_value(argc, argv, a, "--qn-damp").c_str());
    else if (s.rfind("-m", 0) == 0) o.max_runs = std::atoi(opt_value(argc, argv, a, "-m").c_str());
    else if (s == "-P") o.projection = true;
    else if (s.rfind("-j", 0) == 0) o.threads = std::atoi(opt_value(argc, argv, a, "-j").c_str());
    else if (s.rfind("-s", 0) == 0) seed_s = opt_value(argc, argv, a, "-s");
    else if (s.rfind("-C", 0) == 0) fs.tol = std::atof(opt_value(argc, argv, a, "-C").c_str());
    else if (s.rfind("-o", 0) == 0) o.out = opt_value(argc, argv, a, "-o");
    else if (!s.empty() && s[0] == '-') {
      std::fprintf(stderr, "unknown option %s\n", s.c_str());
      usage(1);
    } else pos.push_back(s);
  }
  if (pos.size() != 2) usage(1);
  o.input = pos[0];
  o.K = std::atoi(pos[1].c_str());
  if (o.K < 1 || o.threads < 1 || o.conv < 0 || o.max_runs < 1 || (o.hess != "exact" && o.hess != "em") ||
      fs.qn_damp < 0 || !(fs.qn_damp_factor > 0 && fs.qn_damp_factor < 1))
    usage(1);
  const bool hap = is_hapclust(o.input);
  if (!o.input2.empty()) {
    if (is_hapclust(o.input2)) {
      std::fprintf(stderr, "--input2: give the haplotype clusters as the main input\n");
      return 1;
    }
    if (!(o.input2_weight > 0)) {
      std::fprintf(stderr, "--input2-weight must be positive\n");
      return 1;
    }
    if (hap && !is_beagle(o.input2 + (ends_with(o.input2, ".gt.gz") ? ".bed" : ""))) {  // clusters + SNPs: --snp
      if (!o.snp.empty()) {
        std::fprintf(stderr, "--input2 and --snp: give the SNPs once\n");
        return 1;
      }
      o.snp = o.input2, o.input2.clear();
    } else if (ends_with(o.input2, ".gt.gz")) {
      std::fprintf(stderr, "--input2: phased SNPs (.gt.gz) go with haplotype clusters as the main input\n");
      return 1;
    } else if (o.supervised || o.projection || o.paired || o.parental || o.pseudohaploid || !o.from.empty() ||
               o.svd == 1 || !o.pin.empty() || !o.snp.empty() || o.minibatch > 1) {
      std::fprintf(stderr, "--input2: --supervised, -P, --parental, --paired, --pseudohaploid, --from, --svd, --Pin, "
                           "--snp and --minibatch are not supported for a joint model\n");
      return 1;
    }
  } else if ((o.input2_weight != 1 || !o.input2_wfile.empty()) && !(hap && !o.snp.empty())) {
    std::fprintf(stderr, "--input2-weight needs --input2\n");
    return 1;
  }
  const bool joint = !o.input2.empty();
  if ((o.search || (!o.qin.empty() && !hap)) &&
      (o.projection || o.supervised || !o.from.empty() || (!o.qin.empty() && o.conv > 0))) {
    std::fprintf(stderr, "--search and --Qin cannot be combined with -P, --supervised or --from, nor --Qin with --conv\n");
    return 1;
  }
  if (!o.pin.empty() && o.qin.empty()) {
    std::fprintf(stderr, "--Pin needs --Qin\n");
    return 1;
  }
  if (o.search && !(o.ss.budget >= 1)) {
    std::fprintf(stderr, "--search=X: the budget X must be at least 1 standard run\n");
    return 1;
  }
  if (!o.from.empty()) {
    if (o.projection || o.supervised || o.conv > 0) usage(1);
    if (!o.paired) o.parental = true;
    if (!o.evaladmix_forced) o.evaladmix = false;
  }
  fs.seed = seed_s == "time" ? (unsigned long)std::time(nullptr) : std::strtoul(seed_s.c_str(), nullptr, 10);
  const bool gl = is_beagle(o.input);
  if (!hap && (!o.keep.empty() || !o.snp.empty())) {
    std::fprintf(stderr, "--keep and --snp are for haplotype cluster input (.bca or .filelist)\n");
    return 1;
  }
  if (hap && (o.supervised || o.projection || o.paired || o.parental || o.pseudohaploid || !o.from.empty() ||
              o.minibatch > 1 || o.svd == 1)) {
    std::fprintf(stderr, "haplotype cluster input: --supervised, -P, --parental, --paired, --pseudohaploid, --from, "
                         "--minibatch and --svd are not supported\n");
    return 1;
  }
  if (o.pseudohaploid && (gl || o.parental || o.paired || !o.from.empty())) {
    std::fprintf(stderr, "--pseudohaploid needs PLINK input and cannot be combined with --parental, --paired or --from "
                         "(both parents' alleles are not observed)\n");
    return 1;
  }
  o.prefix = gl || hap ? input_prefix(o.input) : strip_extension(o.input);
  if (o.out.empty()) {
    const size_t slash = o.prefix.find_last_of('/');
    o.out = slash == std::string::npos ? o.prefix : o.prefix.substr(slash + 1);
  }
  // per data type defaults (genotypes: as admixer 0.1; genotype likelihoods: as the NGSadmix benchmark showed best)
  // (haplotype clusters: hapla's bound 1e-5, 5 EM steps, no mini-batch warm-up, which led the prototype
  // admix_prog/hapc/hapadmix to worse optima, and double-precision Hessians)
  if (o.bound < 0) o.bound = gl ? 1e-9 : 1e-5;
  fs.prime = o.prime >= 0 ? o.prime : gl ? 0 : 5;
  // (joint model: no warm-up, which works on batches of one data set's SNPs)
  fs.minibatch = hap || joint ? 0 : o.minibatch >= 0 ? o.minibatch : gl ? 0 : 32;
  if (hap || joint) fs.hess_float = 0, o.evaladmix = o.parental = false;
  // single-precision Hessians: by default for called genotypes with K >= 8 only. With genotype likelihoods
  // (bounds 1e-9, so weights up to ~1e18 next to O(1) ones) the rounded Hessians led runs to other, worse
  // optima on the NGSadmix tutorial data, and the gain at small K is small.
  if (fs.hess_float < 0) fs.hess_float = !gl && o.K >= FitSettings::HESS_FLOAT_MIN_K;
  if (const int mx = openblas_max_threads(); mx > 0 && o.threads > mx) {
    o.thread_note = "Note: -j " + std::to_string(o.threads) + " reduced to " + std::to_string(mx) +
                    ", the number of threads this OpenBLAS library was built for\n";
    o.threads = mx;
  }
  if (const int pc = physical_cores(); pc > 0 && o.threads > pc)
    o.thread_note += "Note: " + std::to_string(o.threads) + " threads on " + std::to_string(pc) +
                     " physical cores; one thread per core is usually faster\n";
  omp_set_num_threads(o.threads);
  const std::string logname = o.out + "." + std::to_string(o.K) + (o.from.empty() ? ".log" : ".from.log");
  log_file() = std::fopen(logname.c_str(), "w");
  if (!log_file()) std::fprintf(stderr, "Warning: cannot write log file %s\n", logname.c_str());
  std::string cmd;
  for (int a = 0; a < argc; a++) cmd += (a ? " " : "") + std::string(argv[a]);

  try {
    say("admixer %s\n", VERSION);
    say("Command: %s\n", cmd.c_str());
    const double t0 = omp_get_wtime();
    // the second input: a PLINK .bed (individuals reordered to the main input's IDs, if it has IDs) or a beagle
    // file (same individuals, same order)
    const SiteWeights sw = o.input2_wfile.empty() ? SiteWeights() : read_site_weights(o.input2_wfile);
    // the weights of the second input's sites from the file (one per site of the input, all nin of them; lines:
    // the input line of each site in the model), and a log line on them
    auto site_weights = [&](const std::vector<int>& lines, int nin) {
      std::vector<double> w;
      if (sw.empty()) return w;
      if ((int)sw.w.size() != nin)
        throw std::runtime_error(sw.file + " has " + std::to_string(sw.w.size()) + " weights, " + o.input2 + " " +
                                 std::to_string(nin) + " sites");
      for (int j : lines) w.push_back(sw.get(j));
      double mn = INFINITY, mx = 0, sum = 0;
      for (double v : w) mn = std::min(mn, v), mx = std::max(mx, v), sum += v;
      say("Input 2 weights from %s: min %g, mean %g, max %g\n", sw.file.c_str(), mn, sum / w.size(), mx);
      return w;
    };
    // auto weights of beagle sites with haplotype clusters as the main input: the sites' positions from their marker
    // names (ANGSD's chr_pos), 1/(sites in the window), 0 outside every window
    auto auto_weights = [&](const HapData& H, const std::vector<std::string>& markers) {
      std::vector<double> w;
      std::vector<int> win(markers.size());
      std::vector<int> cnt(H.Wc, 0);
      for (size_t j = 0; j < markers.size(); j++) {
        const std::string& m = markers[j];
        const size_t u = m.rfind('_');
        char* e = nullptr;
        const long pos = u == std::string::npos ? 0 : std::strtol(m.c_str() + u + 1, &e, 10);
        if (u == std::string::npos || u == 0 || !e || *e || e == m.c_str() + u + 1) {
          if (!o.input2_wnum)
            throw std::runtime_error("--input2-weight=auto: marker " + m + " of " + o.input2 + " has no position "
                                     "(chr_pos), so its window is unknown; give --input2-weight=1 (the same weight for "
                                     "every site) or a weight file");
          say("Input 2 weights: the markers have no positions (e.g. %s), so every site weighs %g\n", m.c_str(),
              o.input2_weight);
          return w;
        }
        win[j] = H.window_of(hapc::strip_chr(m.substr(0, u)), pos);
        if (win[j] >= 0) cnt[win[j]]++;
      }
      w.resize(markers.size());
      int nw = 0;
      for (int c : cnt) nw += c > 0;
      for (size_t j = 0; j < w.size(); j++) w[j] = win[j] >= 0 ? 1.0 / cnt[win[j]] : 0.0;
      say("Input 2 weights: auto, each haplotype-cluster window counts once: %zu sites in %d windows weighted "
          "1/(sites in their window) x %g\n", w.size() - std::count(win.begin(), win.end(), -1), nw, o.input2_weight);
      return w;
    };
    // sites of weight 0 leave the model (no curvature in P)
    auto drop_zero = [&](auto& DB, std::vector<double>& w) {
      std::vector<char> keep(w.size());
      int nz = 0;
      for (size_t j = 0; j < w.size(); j++) nz += !(keep[j] = w[j] > 0);
      if (!nz) return;
      keep_sites(DB, keep);
      w.erase(std::remove(w.begin(), w.end(), 0.0), w.end());
      say("Input 2: %d sites of weight 0 (outside every cluster window, or 0 in the weight file) left out; %d sites in "
          "the model (and in NAME.K.input2.P.gz)\n", nz, DB.M);
    };
    auto no_regions = [&]() {
      if (sw.empty())
        say("Input 2 weights: auto; no haplotype-cluster windows (regions), so every site weighs %g\n", o.input2_weight);
    };
    auto with_input2 = [&](auto& DA, const std::vector<std::string>* ids_a) {
      constexpr bool hap_a = std::is_same_v<std::decay_t<decltype(DA)>, HapData>;
      if (is_beagle(o.input2)) {
        int sites_in = 0;
        GLData DB = read_beagle(o.input2, o.glf, &sites_in);
        DB.exact_hess = o.hess == "exact";
        say("Input 2: genotype likelihoods (beagle) %s for %d individuals at %d sites; %d sites after filtering "
            "(minMaf %g, minInd %d); individuals taken in the main input's order\n", o.input2.c_str(), DB.N, sites_in,
            DB.M, o.glf.minMaf, o.glf.minInd);
        if (DB.N != DA.N)
          throw std::runtime_error("--input2 " + o.input2 + " has " + std::to_string(DB.N) + " individuals, the main "
                                   "input " + std::to_string(DA.N));
        std::vector<double> w = site_weights(DB.line, sites_in);
        if constexpr (hap_a) {
          if (sw.empty()) w = auto_weights(DA, DB.ids);
        } else {
          no_regions();
        }
        drop_zero(DB, w);
        const Weighted<GLData> WB(DB, std::move(w));
        JointData<std::decay_t<decltype(DA)>, Weighted<GLData>> J(DA, WB, o.input2_weight);
        analyse(J, o, t0);
      } else {
        Genotypes DB = read_genotypes(o.input2);
        const std::vector<std::string> ib = read_fam_ids(o.input2);
        if (ids_a) {
          DB = reorder_individuals(DB, ib, *ids_a, o.input2);
          say("Input 2: genotypes (PLINK) %s: %d SNPs; individuals matched by IID (.fam column 2)\n", o.input2.c_str(),
              DB.M);
        } else {
          if (DB.N != DA.N)
            throw std::runtime_error("--input2 " + o.input2 + " has " + std::to_string(DB.N) + " individuals, the "
                                     "main input " + std::to_string(DA.N));
          say("Input 2: genotypes (PLINK) %s: %d SNPs; individuals taken in the main input's order (the beagle file has "
              "no IDs)\n", o.input2.c_str(), DB.M);
        }
        std::vector<int> lines(DB.M);
        std::iota(lines.begin(), lines.end(), 0);
        std::vector<double> w = site_weights(lines, DB.M);
        if (!hap_a) no_regions();  // (clusters + a .bed are the hapla model, with its per-window weights)
        drop_zero(DB, w);
        const Weighted<Genotypes> WB(DB, std::move(w));
        JointData<std::decay_t<decltype(DA)>, Weighted<Genotypes>> J(DA, WB, o.input2_weight);
        analyse(J, o, t0);
      }
    };
    if (hap) {
      HapData D = read_hapclusters(o.input, o.keep, o.snp, o.snp.empty() ? 1 : o.input2_weight, o.snp.empty() ? SiteWeights() : sw);
      say("Input: haplotype clusters (hapla) for %d individuals%s from %d file(s): %d windows, %d clusters\n", D.N,
          o.keep.empty() ? "" : (" (--keep " + o.keep + ")").c_str(), D.nfiles, D.Wc, D.Jc);
      if (!o.snp.empty() && sw.empty())
        say("SNPs from %s: %d inside cluster windows (weighted %g/#SNPs of their window), %ld outside (dropped)\n",
            o.snp.c_str(), D.M - D.Wc, o.input2_weight, D.snps_out);
      else if (!o.snp.empty())
        say("SNPs from %s: %d inside cluster windows (weights from %s), %ld outside (dropped)\n", o.snp.c_str(),
            D.M - D.Wc, sw.file.c_str(), D.snps_out);
      size_t nmis = 0;
      for (uint8_t z : D.Z) nmis += z == 255;
      say("Missing labels: %zu of %zu (%.2f%%)\n", nmis, D.Z.size(), 100.0 * nmis / D.Z.size());
      say("Data read in %.2f sec\n", omp_get_wtime() - t0);
      if (joint) with_input2(D, &D.ids);
      else analyse(D, o, t0);
    } else if (gl) {
      int sites_in = 0;
      GLData D = read_beagle(o.input, o.glf, &sites_in);
      D.exact_hess = o.hess == "exact";
      size_t nmis = 0;
      for (uint8_t k : D.keep) nmis += !k;
      say("Input: genotype likelihoods (beagle) for %d individuals at %d sites; %d sites after filtering "
          "(minMaf %g, minInd %d)\n", D.N, sites_in, D.M, o.glf.minMaf, o.glf.minInd);
      if (o.glf.skip_missing)
        say("Missing GL entries (max - min GL < %g) left out: %zu of %zu (%.2f%%)\n", o.glf.misTol, nmis,
            D.keep.size(), 100.0 * nmis / D.keep.size());
      else
        say("Missing GL entries are used as data (--keep-missing)\n");
      if (joint) with_input2(D, nullptr);
      else analyse(D, o, t0);
    } else {
      size_t nhet = 0;
      Genotypes D = read_genotypes(o.input, o.pseudohaploid, &nhet);
      if (o.pseudohaploid)
        say("Pseudohaploid analysis: one allele per entry; %zu heterozygous calls (%.3f%% of all) set to a random "
            "allele (fixed hash of SNP and individual number)\n", nhet, 100.0 * nhet / ((double)D.M * D.N));
      if (joint) {
        const std::vector<std::string> ids = read_fam_ids(o.input);
        with_input2(D, &ids);
      } else {
        analyse(D, o, t0);
      }
    }
    say("Log written to %s\n", logname.c_str());
  } catch (const std::exception& e) {
    say_error(e.what());
    if (log_file()) std::fclose(log_file());
    return 1;
  }
  if (log_file()) std::fclose(log_file());
  return 0;
}
