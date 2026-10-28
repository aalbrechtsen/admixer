// admixer: haplotype-cluster input (hapla 1.x .bca/.win/.ids, Meisner et al.) and its model, the multinomial
// ADMIXTURE model of `hapla admix`, optionally with phased SNPs weighted as in `hapla admix --bcf`
// (rdc143/hapla):
//
//   log L = sum_w wt_w sum_i sum_{a=1,2} log( sum_k Q_ik P_{w,z(i,a,w),k} )
//
// z(i,a,w) = cluster label of haplotype a of individual i in window w (255 = missing, left out). Every window
// w has C_w clusters; for every ancestry k the column P_{w,.,k} lies on the simplex, with entries >= bound
// (1e-5, hapla's bound). Cluster windows have weight wt = 1. With --snp, every SNP inside a cluster window is
// appended as a two-allele window (labels = alleles 0/1) of weight 1/(number of SNPs in that window); SNPs
// outside every window are dropped (as hapla).
//
// Algorithm (as Model in model.hpp, and the prototype admix_prog/hapc/hapadmix): block relaxation with one
// Newton/QP step for the P columns of each window given Q, then one for each row of Q given P, accelerated by
// the Fitter's quasi-Newton scheme. The P step of window w is a QP over C_w x K variables: its Hessian is block
// diagonal in the clusters (H_c = sum over haplotypes with label c of q q'/h^2), with K equality constraints
// (sum_c d_ck = 0) and the bounds; it is solved exactly by an active set with a K x K Schur complement for the
// multipliers. The window weight scales the window's gradient and Hessian alike and cancels. The Q step sums
// weighted Hessians and gradients over the windows. Hessians use packed, precomputed outer products (q q' per
// individual, p p' per cluster row). SNPs are fitted by Model<SnpCounts> (model.hpp's BLAS / small-K kernels) on
// f_j = P(allele 1), an exact equivalent of their two-allele windows (see SnpCounts).
#pragma once
#include <omp.h>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "io.hpp"
#include "kernel.hpp"
#include "linalg.hpp"
#include "model.hpp"

// The SNPs of a haplotype-cluster run (--snp) as weighted allele counts, a data type for Model (model.hpp), which
// fits them with its BLAS / small-K kernels. A two-allele window is the ADMIXTURE model of the allele counts:
// with f_j = P(allele 1) in every ancestry (the window's P row of allele 1; allele 0 has 1 - f_j) and h = q_i.f_j,
// individual i contributes wt_j (n1 log h + n0 log(1 - h)), n1 and n0 = its observed copies of alleles 1 and 0
// (0-2; a missing allele is left out). Entries are coded n1 + 4 n0 (0 = both alleles missing). Every per-entry
// quantity is multiplied by the SNP's weight wt_j: the Newton and EM steps for f_j do not change (the weight
// cancels), the Q step and the log-likelihood are weighted, as in hapla admix --bcf.
struct SnpCounts {
  static constexpr const char* kind = "weighted SNP allele counts";
  int M = 0, N = 0;          // SNPs, individuals
  std::vector<uint8_t> G;    // M x N codes n1 + 4 n0
  std::vector<double> wt;    // SNP weights
  std::vector<int> nobs;     // per individual: observed haplotypes in the whole model (clusters and SNPs)
  const uint8_t* row(int j) const { return G.data() + (size_t)j * N; }
  double ll_offset() const { return 0; }
  // MODE 0: log-likelihood only; 1: EM ratios (A = r0 in place of h, B = r1); 2: Newton (A = d, B = w); all times
  // the weight wj (as Genotypes::row_pass, with counts n1, n0 in place of g, 2 - g)
  static constexpr int LANES = 8, PER_LOG = 16, BLK = LANES * PER_LOG;
  template <int MODE, class TB = double>
  [[gnu::always_inline]] static inline double row_pass(const uint8_t* __restrict g, double* __restrict A,
                                                       TB* __restrict B, int n, double lo, double hi, double wj) {
    double pr[BLK], d1[BLK], d0[BLK], prod[LANES], ex[LANES];
    for (int l = 0; l < LANES; l++) prod[l] = 1, ex[l] = 0;
    for (int c0 = 0; c0 < n; c0 += BLK) {
      const int cn = std::min(BLK, n - c0);
      const uint8_t* gc = g + c0;
      double* Ac = A + c0;
      TB* Bc = MODE >= 1 ? B + c0 : nullptr;
      for (int u = 0; u < cn; u++) d1[u] = gc[u] & 3, d0[u] = gc[u] >> 2;
#pragma omp simd
      for (int u = 0; u < cn; u++) {
        double h = Ac[u];
        h = h < lo ? lo : h;
        h = h > hi ? hi : h;
        const double a = 1 - h, inv = 1 / (h * a), ih = a * inv, ia = h * inv;
        const double n1 = d1[u], n0 = d0[u];
        pr[u] = (n1 > 0.5 ? h : 1.0) * (n1 > 1.5 ? h : 1.0) * (n0 > 0.5 ? a : 1.0) * (n0 > 1.5 ? a : 1.0);
        if (MODE >= 1) {
          const double r1 = n1 * ih, r0 = n0 * ia;
          if (MODE == 1) {
            Ac[u] = wj * r0, Bc[u] = (TB)(wj * r1);
          } else {
            Ac[u] = wj * (r1 - r0), Bc[u] = (TB)(wj * (r1 * ih + r0 * ia));
          }
        }
      }
      for (int u = cn; u < BLK; u++) pr[u] = 1;
      for (int r = 0; r < PER_LOG; r++)
        for (int l = 0; l < LANES; l++) prod[l] *= pr[r * LANES + l];
      for (int l = 0; l < LANES; l++) {
        uint64_t b;
        std::memcpy(&b, &prod[l], 8);
        ex[l] += (double)((int64_t)(b >> 52) - 1023);
        b = (b & 0x000FFFFFFFFFFFFFull) | 0x3FF0000000000000ull;
        std::memcpy(&prod[l], &b, 8);
      }
    }
    double ll = 0;
    for (int l = 0; l < LANES; l++) ll += std::log(prod[l]) + ex[l] * 0.69314718055994530942;
    return wj * ll;
  }
  ADMIXER_KERNEL double tile_ll(int j0, int jn, int i0, int in, const double* H, double lo, double hi, bool = false) const {
    double ll = 0;
    for (int jj = 0; jj < jn; jj++)
      ll += row_pass<0, double>(row(j0 + jj) + i0, const_cast<double*>(H) + (size_t)jj * in, nullptr, in, lo, hi,
                                wt[j0 + jj]);  // reads only
    return ll;
  }
  ADMIXER_KERNEL double tile_em(int j0, int jn, int i0, int in, double* R0, double* R1, double lo, double hi) const {
    double ll = 0;
    for (int jj = 0; jj < jn; jj++)
      ll += row_pass<1>(row(j0 + jj) + i0, R0 + (size_t)jj * in, R1 + (size_t)jj * in, in, lo, hi, wt[j0 + jj]);
    return ll;
  }
  ADMIXER_KERNEL double tile_wd(int j0, int jn, int i0, int in, double* T, double* W, double lo, double hi) const {
    double ll = 0;
    for (int jj = 0; jj < jn; jj++)
      ll += row_pass<2>(row(j0 + jj) + i0, T + (size_t)jj * in, W + (size_t)jj * in, in, lo, hi, wt[j0 + jj]);
    return ll;
  }
  ADMIXER_KERNEL double tile_wd(int j0, int jn, int i0, int in, double* T, float* W, double lo, double hi) const {
    double ll = 0;
    for (int jj = 0; jj < jn; jj++)
      ll += row_pass<2, float>(row(j0 + jj) + i0, T + (size_t)jj * in, W + (size_t)jj * in, in, lo, hi, wt[j0 + jj]);
    return ll;
  }
};

// Per-site weights of a second input (--input2-weight=FILE): one weight per line, in the order of the input's
// sites (all of them, before any filter), or 'ID weight' per line (.bim SNP ID, beagle marker name, chrom:pos for
// .gt.gz SNPs). Empty: none.
struct SiteWeights {
  std::string file;
  bool by_id = false;
  std::vector<double> w;              // positional
  std::map<std::string, double> map;  // by ID
  bool empty() const { return w.empty() && map.empty(); }
  size_t count() const { return by_id ? map.size() : w.size(); }
  // the weight of the site on line `line` of its input, with ID id
  double get(size_t line, const std::string& id) const {
    if (by_id) {
      auto it = map.find(id);
      if (it == map.end()) throw std::runtime_error(file + " has no weight for site " + id);
      return it->second;
    }
    if (line >= w.size()) throw std::runtime_error(file + " has fewer weights than the input has sites");
    return w[line];
  }
};
inline SiteWeights read_site_weights(const std::string& fn) {
  SiteWeights sw;
  sw.file = fn;
  std::ifstream f(fn);
  if (!f) throw std::runtime_error("cannot open " + fn);
  int cols = 0;
  for (std::string line; std::getline(f, line);) {
    std::istringstream is(line);
    std::vector<std::string> t;
    for (std::string v; is >> v;) t.push_back(v);
    if (t.empty() || t[0][0] == '#') continue;
    if (t.size() > 2 || (cols && (int)t.size() != cols))
      throw std::runtime_error(fn + ": every line must be 'weight' or 'ID weight': " + line);
    cols = t.size();
    char* e;
    const double v = std::strtod(t.back().c_str(), &e);
    if (*e || !(v >= 0) || !std::isfinite(v)) throw std::runtime_error(fn + ": bad weight: " + line);
    if (cols == 1) sw.w.push_back(v);
    else if (!sw.map.emplace(t[0], v).second) throw std::runtime_error(fn + " lists " + t[0] + " twice");
  }
  sw.by_id = cols == 2;
  if (sw.empty()) throw std::runtime_error(fn + " has no weights");
  return sw;
}

struct HapData {
  static constexpr const char* kind = "haplotype clusters";
  int N = 0;                       // individuals
  int M = 0;                       // windows (cluster windows, then SNPs); the Fitter's "sites"
  int Wc = 0, J = 0, Jc = 0;       // cluster windows; cluster rows of P in all, and of the cluster windows
  int nfiles = 0;
  long snps_out = 0;               // SNPs outside every cluster window (dropped)
  std::vector<int> C, off;         // clusters per window, first row of P of each window (M + 1)
  std::vector<double> wt;          // window weights
  double Wsum = 0;                 // sum of the weights
  // labels of the cluster windows only (the SNPs are in S)
  std::vector<uint8_t> Z;          // Wc x 2N labels (window major), 255 = missing
  std::vector<uint8_t> Zt;         // N x Wc x 2 (individual major), for the Q step
  std::vector<uint32_t> gi;        // per window: individual of each observed haplotype, grouped by cluster
  std::vector<uint32_t> gs;        // start of cluster c of window w in gi (relative to gw[w]): gs[off[w] + w + c]
  std::vector<size_t> gw;          // start of window w in gi
  SnpCounts S;                     // the SNPs (windows Wc..M-1) as weighted allele counts
  std::vector<int> nobs;           // observed haplotypes per individual
  std::vector<std::string> ids;    // individuals (as in the .ids files, after --keep)
  // the cluster windows' intervals per chromosome ('chr' stripped), sorted by start: {start, end, window}
  std::map<std::string, std::vector<std::array<long, 3>>> iv;
  // the cluster window of a site at chr:pos, or -1: the last window starting at or before it, if that window ends
  // at or after it (hapla's rule for its SNPs)
  int window_of(const std::string& chr, long pos) const {
    auto ivc = iv.find(chr);
    if (ivc == iv.end()) return -1;
    const auto& v = ivc->second;
    auto it = std::upper_bound(v.begin(), v.end(), std::array<long, 3>{pos, LONG_MAX, LONG_MAX});
    if (it == v.begin() || pos > (*(it - 1))[1]) return -1;
    return (int)(*(it - 1))[2];
  }
  double ll_offset() const { return 0; }
};

namespace hapc {

inline std::vector<std::string> read_lines(const std::string& fn) {
  std::ifstream f(fn);
  if (!f) throw std::runtime_error("cannot open " + fn);
  std::vector<std::string> v;
  std::string s;
  while (std::getline(f, s)) {
    while (!s.empty() && (s.back() == '\r' || s.back() == ' ' || s.back() == '\t')) s.pop_back();
    if (!s.empty()) v.push_back(s);
  }
  return v;
}
inline std::string strip_chr(const std::string& c) { return c.compare(0, 3, "chr") == 0 ? c.substr(3) : c; }

// one line of a gzip (or plain) file without the newline; false at the end
inline bool gz_line(gzFile f, std::string& line) {
  line.clear();
  char buf[1 << 16];
  while (gzgets(f, buf, sizeof buf)) {
    line += buf;
    if (!line.empty() && line.back() == '\n') {
      line.pop_back();
      if (!line.empty() && line.back() == '\r') line.pop_back();
      return true;
    }
  }
  return !line.empty();
}

}  // namespace hapc

// Cluster prefixes (concatenated in the given order; all with the same .ids), an optional keep list of sample
// IDs (kept in .ids order, as hapla) and an optional SNP file: gzipped or plain text, header line
// "#CHROM POS id1 id2 ...", then one line per SNP "chrom pos GT GT ..." with GT = a|b, a, b in {0, 1, .}
// ('.' missing), e.g. from bcftools:
//   (printf '#CHROM\tPOS'; bcftools query -l in.bcf | awk '{printf "\t%s",$1}'; echo;
//    bcftools query -f '%CHROM\t%POS[\t%GT]\n' in.bcf) | gzip > snps.gt.gz
inline HapData read_hapclusters(const std::vector<std::string>& pfxs, const std::string& keepfile,
                                const std::string& snpfile, double snp_weight = 1, const SiteWeights& sw = {}) {
  using hapc::read_lines;
  HapData D;
  D.nfiles = pfxs.size();
  std::vector<std::string> all_ids;
  std::vector<int> sel;
  struct Win {
    std::string chr;
    long b, e;
  };
  std::vector<Win> wins;
  for (size_t f = 0; f < pfxs.size(); f++) {
    const std::string& pfx = pfxs[f];
    std::vector<std::string> ids = read_lines(pfx + ".ids");
    if (f == 0) {
      all_ids = ids;
      if (keepfile.empty()) {
        for (size_t i = 0; i < ids.size(); i++) sel.push_back(i);
      } else {
        std::map<std::string, int> index;
        for (size_t i = 0; i < ids.size(); i++) index[ids[i]] = i;
        std::vector<char> want(ids.size(), 0);
        for (const auto& k : read_lines(keepfile)) {
          auto it = index.find(k);
          if (it == index.end()) throw std::runtime_error("--keep sample " + k + " is not in " + pfx + ".ids");
          if (want[it->second]) throw std::runtime_error("--keep lists sample " + k + " twice");
          want[it->second] = 1;
        }
        for (size_t i = 0; i < ids.size(); i++)
          if (want[i]) sel.push_back(i);
      }
      D.N = sel.size();
      if (D.N == 0) throw std::runtime_error("no individuals");
      for (int i : sel) D.ids.push_back(all_ids[i]);
    } else if (ids != all_ids) {
      throw std::runtime_error(pfx + ".ids differs from " + pfxs[0] + ".ids");
    }
    const size_t N_all = all_ids.size();
    int Wf = 0;
    for (const auto& line : read_lines(pfx + ".win")) {
      if (line[0] == '#') continue;
      std::istringstream is(line);
      std::string chr;
      long b, e, l, sz;
      int k;
      if (!(is >> chr >> b >> e >> l >> sz >> k) || k < 0 || k > 255)
        throw std::runtime_error("bad line in " + pfx + ".win: " + line);
      D.C.push_back(k);
      wins.push_back({hapc::strip_chr(chr), b, e});
      Wf++;
    }
    FILE* fb = std::fopen((pfx + ".bca").c_str(), "rb");
    if (!fb) throw std::runtime_error("cannot open " + pfx + ".bca");
    char magic[8];
    if (std::fread(magic, 1, 8, fb) != 8 || std::memcmp(magic, "HAPLA\x01\r\n", 8) != 0)
      throw std::runtime_error(pfx + ".bca is not a hapla 1.x .bca file");
    std::vector<uint8_t> row(2 * N_all);
    const size_t z0 = D.Z.size();
    D.Z.resize(z0 + (size_t)Wf * 2 * D.N);
    for (int w = 0; w < Wf; w++) {
      if (std::fread(row.data(), 1, row.size(), fb) != row.size()) throw std::runtime_error(pfx + ".bca is truncated");
      uint8_t* z = D.Z.data() + z0 + (size_t)w * 2 * D.N;
      for (int i = 0; i < D.N; i++) z[2 * i] = row[2 * sel[i]], z[2 * i + 1] = row[2 * sel[i] + 1];
    }
    std::fclose(fb);
  }
  D.Wc = D.C.size();
  D.wt.assign(D.Wc, 1.0);
  for (int w = 0; w < D.Wc; w++) D.iv[wins[w].chr].push_back({wins[w].b, wins[w].e, (long)w});
  for (auto& kv : D.iv) std::sort(kv.second.begin(), kv.second.end());
  if (!snpfile.empty()) {
    std::vector<int> parent;
    std::vector<double> fw;  // the SNPs' weights from --input2-weight=FILE
    size_t nlines = 0;       // SNP lines read
    auto window_of = [&](const std::string& chr, long pos) { return D.window_of(chr, pos); };
    if (ends_with(snpfile, ".bed")) {
      // PLINK: allele 1 = A2 of the .bim (copies of A2 in the .bed), individuals matched by IID (.fam column 2)
      const std::string pre = snpfile.substr(0, snpfile.size() - 4);
      std::map<std::string, int> col;
      int S = 0;
      for (const auto& line : read_lines(pre + ".fam")) {
        std::istringstream is(line);
        std::string fid, iid;
        if (!(is >> fid >> iid)) throw std::runtime_error("bad line in " + pre + ".fam: " + line);
        col[iid] = S++;
      }
      std::vector<int> scol(D.N);
      for (int i = 0; i < D.N; i++) {
        auto it = col.find(D.ids[i]);
        if (it == col.end()) throw std::runtime_error("sample " + D.ids[i] + " is missing from " + pre + ".fam");
        scol[i] = it->second;
      }
      const Genotypes G = read_bed(snpfile);
      int j = 0;
      for (const auto& line : read_lines(pre + ".bim")) {
        std::istringstream is(line);
        std::string chr, id;
        double cm;
        long pos;
        if (!(is >> chr >> id >> cm >> pos)) throw std::runtime_error("bad line in " + pre + ".bim: " + line);
        nlines++;
        const int w = window_of(hapc::strip_chr(chr), pos);
        if (w < 0) {
          D.snps_out++, j++;
          continue;
        }
        parent.push_back(w);
        if (!sw.empty()) fw.push_back(sw.get(nlines - 1, id));
        const size_t g0 = D.S.G.size();
        D.S.G.resize(g0 + (size_t)D.N);
        for (int i = 0; i < D.N; i++) {
          const uint8_t g = G.get(j, scol[i]);
          D.S.G[g0 + i] = g == 3 ? 0 : (uint8_t)(g + 4 * (2 - g));
        }
        D.C.push_back(2);
        j++;
      }
    } else {
      gzFile fs = gzopen(snpfile.c_str(), "rb");
      if (!fs) throw std::runtime_error("cannot open " + snpfile);
      gzbuffer(fs, 1 << 20);
      std::string line;
      if (!hapc::gz_line(fs, line) || line.empty() || line[0] != '#')
        throw std::runtime_error(snpfile + ": expected a header line '#CHROM POS id1 id2 ...'");
      std::vector<std::string> hdr;
      {
        std::istringstream is(line);
        std::string t;
        while (is >> t) hdr.push_back(t);
      }
      std::map<std::string, int> col;
      for (size_t c = 2; c < hdr.size(); c++) col[hdr[c]] = c - 2;
      std::vector<int> scol(D.N);
      for (int i = 0; i < D.N; i++) {
        auto it = col.find(D.ids[i]);
        if (it == col.end()) throw std::runtime_error("sample " + D.ids[i] + " is missing from " + snpfile);
        scol[i] = it->second;
      }
      const int S = hdr.size() - 2;
      std::vector<uint8_t> all(2 * (size_t)S);
      long lineno = 1;
      while (hapc::gz_line(fs, line)) {
        lineno++;
        if (line.empty()) continue;
        const char* p = line.c_str();
        const char* t = std::strchr(p, '\t');
        if (!t) throw std::runtime_error(snpfile + ": bad line " + std::to_string(lineno));
        const std::string chr = hapc::strip_chr(std::string(p, t));
        char* e;
        const long pos = std::strtol(t + 1, &e, 10);
        nlines++;
        const int w = window_of(chr, pos);
        if (w < 0) {
          D.snps_out++;
          continue;
        }
        parent.push_back(w);
        if (!sw.empty()) fw.push_back(sw.get(nlines - 1, chr + ":" + std::to_string(pos)));
        for (int s = 0; s < S; s++) {
          if (*e != '\t') throw std::runtime_error(snpfile + ": too few genotypes on line " + std::to_string(lineno));
          const char* g = e + 1;
          const char a = g[0], b = (g[1] == '|' || g[1] == '/') ? g[2] : 0;
          if ((a != '0' && a != '1' && a != '.') || (b != '0' && b != '1' && b != '.'))
            throw std::runtime_error(snpfile + ": genotypes must be diploid and biallelic (a|b), line " +
                                     std::to_string(lineno));
          all[2 * s] = a == '.' ? 255 : a - '0';
          all[2 * s + 1] = b == '.' ? 255 : b - '0';
          e = (char*)g + 3;
          while (*e && *e != '\t') e++;
        }
        const size_t g0 = D.S.G.size();
        D.S.G.resize(g0 + (size_t)D.N);
        for (int i = 0; i < D.N; i++) {
          const uint8_t a = all[2 * scol[i]], b = all[2 * scol[i] + 1];
          D.S.G[g0 + i] = (uint8_t)((a == 1) + (b == 1) + 4 * ((a == 0) + (b == 0)));
        }
        D.C.push_back(2);
      }
      gzclose(fs);
    }
    if (parent.empty()) throw std::runtime_error(snpfile + ": no SNP lies inside a cluster window");
    std::vector<int> cnt(D.Wc, 0);
    for (int w : parent) cnt[w]++;
    if (!sw.empty() && !sw.by_id && sw.w.size() != nlines)
      throw std::runtime_error(sw.file + " has " + std::to_string(sw.w.size()) + " weights, " + snpfile + " " +
                               std::to_string(nlines) + " SNPs");
    // weights from a file are used as given; otherwise hapla's W / (SNPs in the window)
    for (size_t u = 0; u < parent.size(); u++) D.wt.push_back(sw.empty() ? snp_weight / cnt[parent[u]] : fw[u]);
    D.S.M = parent.size();
    D.S.wt.assign(D.wt.begin() + D.Wc, D.wt.end());
  }
  D.S.N = D.N;
  D.M = D.C.size();
  for (double v : D.wt) D.Wsum += v;
  D.off.assign(D.M + 1, 0);
  for (int w = 0; w < D.M; w++) D.off[w + 1] = D.off[w] + D.C[w];
  D.J = D.off[D.M];
  D.Jc = D.off[D.Wc];
  const int N = D.N, M = D.Wc;  // the label structures cover the cluster windows
  // labels must be below the window's cluster count; observed haplotypes per individual
  std::vector<char> bad(M, 0);
#pragma omp parallel for schedule(static)
  for (int w = 0; w < M; w++)
    for (int h = 0; h < 2 * N; h++) {
      const uint8_t c = D.Z[(size_t)w * 2 * N + h];
      if (c != 255 && c >= D.C[w]) bad[w] = 1;
    }
  for (int w = 0; w < M; w++)
    if (bad[w]) throw std::runtime_error("a cluster label exceeds its window's cluster count (window " + std::to_string(w + 1) + ")");
  // haplotypes grouped by cluster per window (counting sort)
  D.gw.assign(M + 1, 0);
  D.gs.assign((size_t)D.Jc + M, 0);
  for (int w = 0; w < M; w++) {
    const uint8_t* z = D.Z.data() + (size_t)w * 2 * N;
    uint32_t* gs = D.gs.data() + D.off[w] + w;
    for (int h = 0; h < 2 * N; h++)
      if (z[h] != 255) gs[z[h] + 1]++;
    for (int c = 0; c < D.C[w]; c++) gs[c + 1] += gs[c];
    D.gw[w + 1] = D.gw[w] + gs[D.C[w]];
  }
  D.gi.resize(D.gw[M]);
#pragma omp parallel
  {
    std::vector<uint32_t> pos;
#pragma omp for schedule(dynamic, 64)
    for (int w = 0; w < M; w++) {
      const uint8_t* z = D.Z.data() + (size_t)w * 2 * N;
      const uint32_t* gs = D.gs.data() + D.off[w] + w;
      pos.assign(gs, gs + D.C[w]);
      uint32_t* gi = D.gi.data() + D.gw[w];
      for (int h = 0; h < 2 * N; h++)
        if (z[h] != 255) gi[pos[z[h]]++] = h / 2;
    }
  }
  D.Zt.resize(D.Z.size());
  D.nobs.assign(N, 0);
#pragma omp parallel for schedule(static)
  for (int i = 0; i < N; i++) {
    int n = 0;
    for (int w = 0; w < M; w++)
      for (int a = 0; a < 2; a++) {
        const uint8_t c = D.Z[(size_t)w * 2 * N + 2 * i + a];
        D.Zt[((size_t)i * M + w) * 2 + a] = c;
        n += c != 255;
      }
    for (int j = 0; j < D.S.M; j++) {
      const uint8_t g = D.S.G[(size_t)j * N + i];
      n += (g & 3) + (g >> 2);
    }
    D.nobs[i] = n;
  }
  D.S.nobs = D.nobs;
  return D;
}

// INPUT = PREFIX.bca (one cluster set) or a file with one prefix per line (hapla's --filelist)
inline HapData read_hapclusters(const std::string& input, const std::string& keepfile, const std::string& snpfile,
                                double snp_weight = 1, const SiteWeights& sw = {}) {
  std::vector<std::string> pfxs;
  if (input.size() > 4 && input.compare(input.size() - 4, 4, ".bca") == 0) pfxs.push_back(input.substr(0, input.size() - 4));
  else pfxs = hapc::read_lines(input);
  if (pfxs.empty()) throw std::runtime_error(input + " lists no cluster prefixes");
  return read_hapclusters(pfxs, keepfile, snpfile, snp_weight, sw);
}

namespace hapc {

// Projection of a strided vector of length n onto {y >= lo, sum y = 1}. Fast path when the point is already
// feasible up to rounding (the Newton steps keep it feasible): rescale only.
inline void project_col(int n, double* x, int stride, double lo, std::vector<double>& buf) {
  double s = 0, mn = INFINITY;
  for (int j = 0; j < n; j++) s += x[j * stride], mn = std::min(mn, x[j * stride]);
  if (mn >= lo * (1 - 1e-9) && std::fabs(s - 1) < 1e-9) {
    for (int j = 0; j < n; j++) x[j * stride] = std::max(x[j * stride] / s, lo);
    return;
  }
  buf.resize(n);
  for (int j = 0; j < n; j++) buf[j] = x[j * stride];
  project_simplex(n, buf.data(), lo);
  for (int j = 0; j < n; j++) x[j * stride] = buf[j];
}

// Inverse of a small SPD matrix A (n x n) by Cholesky; L is scratch. Returns false if A is not PD.
inline bool spd_inverse(int n, const double* A, double* L, double* Ai) {
  for (int i = 0; i < n; i++)
    for (int j = 0; j <= i; j++) {
      double s = A[i * n + j];
      for (int k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
      if (i == j) {
        if (!(s > 0)) return false;
        L[i * n + i] = std::sqrt(s);
      } else {
        L[i * n + j] = s / L[j * n + j];
      }
    }
  for (int j = 0; j < n; j++)
    for (int i = 0; i < n; i++) {
      double s = (i == j);
      for (int k = j; k < i; k++) s -= L[i * n + k] * Ai[k * n + j];
      Ai[i * n + j] = i < j ? 0 : s / L[i * n + i];
    }
  for (int i = 0; i < n; i++)
    for (int j = 0; j <= i; j++) {
      double s = 0;
      for (int k = i; k < n; k++) s += Ai[k * n + i] * Ai[k * n + j];
      L[i * n + j] = L[j * n + i] = s;
    }
  std::copy(L, L + n * n, Ai);
  return true;
}

// P step accumulation for one window (haplotypes grouped by cluster): gradient g (C x K), packed Hessians
// Hp (C x KP) from the precomputed Zq_i = packed(q_i q_i'), and the window's log-likelihood (unweighted; one log
// per 16 probabilities, each >= bound, so the products do not underflow).
template <int KT>
inline double acc_window(int C, int K, const uint32_t* gi, const uint32_t* gs, const double* Pw, const double* Q,
                         const double* Zq, double* Hp, double* g) {
  const int K_ = KT ? KT : K, KP = K_ * (K_ + 1) / 2;
  double ll = 0, prod = 1;
  int cnt = 0;
  for (int c = 0; c < C; c++) {
    const double* p = Pw + (size_t)c * K_;
    double Hl[KT ? KT * (KT + 1) / 2 : 2080];
    double gl[KT ? KT : 64];
    for (int t = 0; t < KP; t++) Hl[t] = 0;
    for (int k = 0; k < K_; k++) gl[k] = 0;
    for (uint32_t t = gs[c]; t < gs[c + 1]; t++) {
      const double* q = Q + (size_t)gi[t] * K_;
      double h = 0;
      for (int k = 0; k < K_; k++) h += p[k] * q[k];
      prod *= h;
      if (++cnt == 16) ll += std::log(prod), prod = 1, cnt = 0;
      const double ih = 1.0 / h;
      for (int k = 0; k < K_; k++) gl[k] += q[k] * ih;
      const double w2 = ih * ih;
      const double* z = Zq + (size_t)gi[t] * KP;
      for (int u = 0; u < KP; u++) Hl[u] += w2 * z[u];
    }
    std::copy(gl, gl + K_, g + (size_t)c * K_);
    std::copy(Hl, Hl + KP, Hp + (size_t)c * KP);
  }
  return ll + std::log(prod);
}

// Q step accumulation for one individual over all windows (labels zt, M x 2): weighted gradient and packed
// Hessian from the precomputed Zp_j = packed(p_j p_j') of the cluster rows j.
template <int KT>
inline void acc_row(int M, int K, const uint8_t* zt, const int* off, const double* wt, const double* P,
                    const double* q, const double* Zp, double* Hp, double* g) {
  const int K_ = KT ? KT : K, KP = K_ * (K_ + 1) / 2;
  double Hl[KT ? KT * (KT + 1) / 2 : 2080];
  double gl[KT ? KT : 64];
  for (int t = 0; t < KP; t++) Hl[t] = 0;
  for (int k = 0; k < K_; k++) gl[k] = 0;
  for (int w = 0; w < M; w++)
    for (int a = 0; a < 2; a++) {
      const int c = zt[2 * w + a];
      if (c == 255) continue;
      const size_t j = (size_t)(off[w] + c);
      const double* p = P + j * K_;
      double h = 0;
      for (int k = 0; k < K_; k++) h += p[k] * q[k];
      const double ih = 1.0 / h, wih = wt[w] * ih;
      for (int k = 0; k < K_; k++) gl[k] += p[k] * wih;
      const double w2 = wih * ih;
      const double* z = Zp + j * KP;
      for (int u = 0; u < KP; u++) Hl[u] += w2 * z[u];
    }
  std::copy(gl, gl + K_, g);
  std::copy(Hl, Hl + KP, Hp);
}

// log-likelihood of one window (unweighted)
template <int KT>
inline double ll_window(int N, int K, const uint8_t* z, const double* Pw, const double* Q) {
  const int K_ = KT ? KT : K;
  double s = 0, prod = 1;
  int cnt = 0;
  for (int i = 0; i < N; i++) {
    const double* q = Q + (size_t)i * K_;
    for (int a = 0; a < 2; a++) {
      const int c = z[2 * i + a];
      if (c == 255) continue;
      const double* p = Pw + (size_t)c * K_;
      double h = 0;
      for (int k = 0; k < K_; k++) h += p[k] * q[k];
      prod *= h;
      if (++cnt == 16) s += std::log(prod), prod = 1, cnt = 0;
    }
  }
  return s + std::log(prod);
}

// f.template operator()<K>() with K known at compile time for K = 2..10, 12 (0 = run-time K otherwise)
template <class F>
inline decltype(auto) kdispatch(int K, F&& f) {
  switch (K) {
    case 2: return f(std::integral_constant<int, 2>());
    case 3: return f(std::integral_constant<int, 3>());
    case 4: return f(std::integral_constant<int, 4>());
    case 5: return f(std::integral_constant<int, 5>());
    case 6: return f(std::integral_constant<int, 6>());
    case 7: return f(std::integral_constant<int, 7>());
    case 8: return f(std::integral_constant<int, 8>());
    case 9: return f(std::integral_constant<int, 9>());
    case 10: return f(std::integral_constant<int, 10>());
    case 12: return f(std::integral_constant<int, 12>());
    default: return f(std::integral_constant<int, 0>());
  }
}

// EM statistics of one cluster window, haplotypes grouped by cluster: acc_ck = sum over the haplotypes with label c
// of p_ck q_ik / h. Returns the window's (unweighted) log-likelihood.
template <int KT>
inline double em_window(int C, int K, const uint32_t* gi, const uint32_t* gs, const double* Pw, const double* Q,
                        double* acc) {
  const int K_ = KT ? KT : K;
  double ll = 0, prod = 1;
  int cnt = 0;
  for (int c = 0; c < C; c++) {
    const double* p = Pw + (size_t)c * K_;
    double al[KT ? KT : 64];
    for (int k = 0; k < K_; k++) al[k] = 0;
    for (uint32_t t = gs[c]; t < gs[c + 1]; t++) {
      const double* q = Q + (size_t)gi[t] * K_;
      double h = 0;
      for (int k = 0; k < K_; k++) h += p[k] * q[k];
      prod *= h;
      if (++cnt == 16) ll += std::log(prod), prod = 1, cnt = 0;
      const double ih = 1.0 / h;
      for (int k = 0; k < K_; k++) al[k] += q[k] * ih;
    }
    for (int k = 0; k < K_; k++) acc[(size_t)c * K_ + k] = p[k] * al[k];
  }
  return ll + std::log(prod);
}
// EM statistics of one individual over the cluster windows: T_k = sum wt_w p_k / h (the factor q_k left out)
template <int KT>
inline void em_row(int M, int K, const uint8_t* zt, const int* off, const double* wt, const double* P, const double* q,
                   double* T) {
  const int K_ = KT ? KT : K;
  double tl[KT ? KT : 64];
  for (int k = 0; k < K_; k++) tl[k] = 0;
  for (int w = 0; w < M; w++)
    for (int a = 0; a < 2; a++) {
      const int c = zt[2 * w + a];
      if (c == 255) continue;
      const double* p = P + (size_t)(off[w] + c) * K_;
      double h = 0;
      for (int k = 0; k < K_; k++) h += p[k] * q[k];
      const double wih = wt[w] / h;
      for (int k = 0; k < K_; k++) tl[k] += p[k] * wih;
    }
  std::copy(tl, tl + K_, T);
}

}  // namespace hapc

// The model for the Fitter (fit.hpp): parameters x = [P (J x K, row major: the cluster rows of all windows),
// Q (N x K)]. Supervised and projection modes are not supported for haplotype clusters.
struct HapModel {
  const HapData& D;
  int K;
  size_t nP, nQ;
  double EPS = 1e-5;  // P columns and Q rows on the simplex with entries >= EPS (hapla's bound)
  bool pfix = false;
  bool hess_float = false;  // not used (exact double-precision Hessians)
  // the Fitter scores quasi-Newton candidates by log L (one pass, ~1/20 of a P step) before taking a P step
  static constexpr bool CHEAP_LOGLIK = true;
  mutable std::vector<double> Zq, Zp;  // packed outer products of the rows of Q and of the cluster rows of P
  // The SNPs (--snp) are fitted by the genotype model's kernels (Model<SnpCounts>, model.hpp) on f_j = the P row of
  // allele 1 of SNP j; the rows of allele 0 (1 - f_j) are kept in x for the Fitter (extrapolation, projection) and
  // the output. The Q step adds the cluster windows' Hessians and gradients to the Model's before its QPs.
  const int Ms;                        // SNPs
  mutable Model<SnpCounts> sm;
  mutable std::vector<double> xs, ys;  // [F (Ms x K), Q] for the SNP Model; ys: its output
  mutable std::vector<double> QH, QG;  // the cluster windows' Q-step Hessians (N x KP) and gradients (N x K)
  // terms of the second input of a joint model (joint.hpp), as Model's hooks: added to the Q step's Hessians and
  // gradients and to the EM step's Q sums. Null: none.
  const double* q_extra_H = nullptr;
  const double* q_extra_G = nullptr;
  const double* em_extra_T = nullptr;

  HapModel(const HapData& d, int k)
      : D(d), K(k), nP((size_t)d.J * k), nQ((size_t)d.N * k), Ms(d.M - d.Wc), sm(d.S, k) {
    if (K > 64) throw std::runtime_error("haplotype clusters: K must be at most 64");
    sm.set_bound(EPS);
  }
  void set_bound(double b) { EPS = b, sm.set_bound(b); }
  // f of every SNP from x's P rows (allele 1) into xs, and Q into xs (with_q)
  void snp_get(const double* P, const double* Q) const {
    xs.resize((size_t)(Ms + D.N) * K);
    double* F = xs.data();
#pragma omp parallel for schedule(static)
    for (int j = 0; j < Ms; j++)
      for (int k = 0; k < K; k++) F[(size_t)j * K + k] = P[(size_t)(D.Jc + 2 * j + 1) * K + k];
    if (Q) std::copy(Q, Q + nQ, xs.begin() + (size_t)Ms * K);
  }
  // SNP rows [ja, jb) of P from F: allele 0 = 1 - f, allele 1 = f
  void snp_put(const double* F, double* P, int ja, int jb) const {
#pragma omp parallel for schedule(static)
    for (int j = ja; j < jb; j++)
      for (int k = 0; k < K; k++) {
        const double f = F[(size_t)j * K + k];
        P[(size_t)(D.Jc + 2 * j) * K + k] = 1 - f;
        P[(size_t)(D.Jc + 2 * j + 1) * K + k] = f;
      }
  }
  size_t size() const { return nP + nQ; }
  bool fixed(int) const { return false; }
  int KP() const { return K * (K + 1) / 2; }
  // the lower bound of a window's P entries (none for windows with C * bound >= 1)
  double plo(int w) const { return D.C[w] * EPS < 1 ? EPS : 0.0; }

  // Random start (Fitter::init_random draws P uniform in [0.05, 0.95]): normalise the P columns of each window
  // (projecting the raw draws would put most entries of large windows at the bound).
  void normalise_start(double* x) const {
#pragma omp parallel for schedule(dynamic, 64)
    for (int w = 0; w < D.M; w++)
      for (int k = 0; k < K; k++) {
        double s = 0;
        for (int c = 0; c < D.C[w]; c++) s += x[(size_t)(D.off[w] + c) * K + k];
        for (int c = 0; c < D.C[w]; c++) x[(size_t)(D.off[w] + c) * K + k] /= s;
      }
  }
  void project_P(double* x) const {
#pragma omp parallel
    {
      std::vector<double> buf;
#pragma omp for schedule(dynamic, 64)
      for (int w = 0; w < D.M; w++)
        for (int k = 0; k < K; k++) hapc::project_col(D.C[w], x + (size_t)D.off[w] * K + k, K, plo(w), buf);
    }
  }
  void project_Q(double* Q) const {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < D.N; i++) project_simplex(K, Q + (size_t)i * K, EPS);
  }
  void project(double* x) const {
    project_P(x);
    project_Q(x + nP);
  }
  void restore_fixed(double*, const double*) const {}

  double loglik(const double* x, bool = false) const {
    const double* P = x;
    const double* Q = x + nP;
    std::vector<double> part(D.Wc, 0.0);
#pragma omp parallel for schedule(dynamic, 16)
    for (int w = 0; w < D.Wc; w++) {
      const uint8_t* z = D.Z.data() + (size_t)w * 2 * D.N;
      const double* Pw = P + (size_t)D.off[w] * K;
      part[w] = D.wt[w] * hapc::kdispatch(K, [&](auto kc) { return hapc::ll_window<decltype(kc)::value>(D.N, K, z, Pw, Q); });
    }
    double s = 0;
    for (double v : part) s += v;
    if (Ms) {
      snp_get(P, Q);
      s += sm.loglik(xs.data());
    }
    return s;
  }

  // EM step x -> y (hapla's EM: P columns of each window from the posterior counts; q_i from the weighted posterior
  // ancestries of its observed haplotypes, normalised); returns log L(x)
  double em(const double* x, double* y) const {
    const double* P = x;
    const double* Q = x + nP;
    double* P1 = y;
    double* Q1 = y + nP;
    std::vector<double> part(D.Wc, 0.0);
    QG.resize(nQ);  // EM sums of the cluster windows (N x K)
#pragma omp parallel
    {
      std::vector<double> acc;
#pragma omp for schedule(dynamic, 16)
      for (int w = 0; w < D.Wc; w++) {
        const int C = D.C[w];
        if (!C) continue;
        const double* Pw = P + (size_t)D.off[w] * K;
        acc.resize((size_t)C * K);
        part[w] = D.wt[w] * hapc::kdispatch(K, [&](auto kc) {
          return hapc::em_window<decltype(kc)::value>(C, K, D.gi.data() + D.gw[w], D.gs.data() + D.off[w] + w, Pw, Q,
                                                      acc.data());
        });
        for (int k = 0; k < K; k++) {
          double tot = 0;
          for (int c = 0; c < C; c++) tot += acc[(size_t)c * K + k];
          for (int c = 0; c < C; c++)
            P1[(size_t)(D.off[w] + c) * K + k] = tot > 0 ? acc[(size_t)c * K + k] / tot : Pw[(size_t)c * K + k];
        }
      }
#pragma omp for schedule(dynamic, 4)
      for (int i = 0; i < D.N; i++)
        hapc::kdispatch(K, [&](auto kc) {
          hapc::em_row<decltype(kc)::value>(D.Wc, K, D.Zt.data() + (size_t)i * D.Wc * 2, D.off.data(), D.wt.data(), P,
                                            Q + (size_t)i * K, QG.data() + (size_t)i * K);
        });
    }
    if (em_extra_T) {
#pragma omp parallel for schedule(static)
      for (size_t u = 0; u < nQ; u++) QG[u] += em_extra_T[u];
    }
    double s = 0;
    for (double v : part) s += v;
    if (Ms) {  // the SNPs' EM step adds their sums to the cluster windows' and normalises the rows of Q
      snp_get(P, Q);
      ys.resize(xs.size());
      sm.em_extra_T = QG.data();
      s += sm.em(xs.data(), ys.data());
      sm.em_extra_T = nullptr;
      snp_put(ys.data(), P1, 0, Ms);
      std::copy(ys.begin() + (size_t)Ms * K, ys.end(), Q1);
    } else {
#pragma omp parallel for schedule(static)
      for (int i = 0; i < D.N; i++) {
        const double* q = Q + (size_t)i * K;
        double* qo = Q1 + (size_t)i * K;
        double tot = 0;
        for (int k = 0; k < K; k++) tot += (qo[k] = q[k] * QG[(size_t)i * K + k]);
        if (D.nobs[i] == 0 || !(tot > 0)) std::copy(q, q + K, qo);
        else
          for (int k = 0; k < K; k++) qo[k] /= tot;
      }
    }
    project(y);
    return s;
  }

  // Newton/QP step for the P columns of window w given Q: variables d_{c,k}, Hessian block diagonal in c,
  // constraints sum_c d_ck = 0 (every k) and lo <= p + d <= 1 - lo. Exact active-set solution; the multipliers
  // come from the K x K Schur complement S = sum_c (H_c restricted to its free variables)^-1. Scratch per thread.
  struct WS {
    std::vector<double> H, g, d, lo, hi, dstar, Minv, av, Sc, rc, S, r, lam, Sm, M, b, rhs, L, Hp;
    std::vector<int> st, frs, nfr;
    std::vector<char> dirty;
    void size(int C, int K) {
      const size_t n = (size_t)C * K, kk = (size_t)K * K;
      H.resize(n * K), g.resize(n), d.resize(n), lo.resize(n), hi.resize(n), dstar.resize(n);
      Minv.resize(n * K), av.resize(n), Sc.resize(n * K), rc.resize(n), st.resize(n), frs.resize(n);
      nfr.resize(C), dirty.resize(C), S.resize(kk), r.resize(K), lam.resize(K), Sm.resize(kk), M.resize(kk);
      b.resize(K), rhs.resize(K), L.resize(kk);
      Hp.resize((size_t)C * K * (K + 1) / 2);
    }
  };
  // returns the window's unweighted log-likelihood at (P, Q)
  double p_window(int w, const double* P, const double* Q, double* Pout, WS& ws) const {
    const int C = D.C[w];
    if (!C) return 0;
    const int K_ = K, KP_ = KP();
    const size_t KK = (size_t)K_ * K_;
    ws.size(C, K_);
    const double* Pw = P + (size_t)D.off[w] * K_;
    double* Po = Pout + (size_t)D.off[w] * K_;
    double* H = ws.H.data();
    double* g = ws.g.data();
    const double ll = hapc::kdispatch(K_, [&](auto kc) {
      return hapc::acc_window<decltype(kc)::value>(C, K_, D.gi.data() + D.gw[w], D.gs.data() + D.off[w] + w, Pw, Q,
                                                   Zq.data(), ws.Hp.data(), g);
    });
    for (int c = 0; c < C; c++) {
      const double* hp = ws.Hp.data() + (size_t)c * KP_;
      double* Hc = H + (size_t)c * KK;
      for (int k = 0, u = 0; k < K_; k++)
        for (int l = k; l < K_; l++, u++) Hc[k * K_ + l] = Hc[l * K_ + k] = hp[u];
    }
    const int n = C * K_;
    const double lo_b = plo(w);
    double* d = ws.d.data();
    double* lo = ws.lo.data();
    double* hi = ws.hi.data();
    int* st = ws.st.data();  // 0 free, -1 lower, +1 upper
    double tr = 0, gmax = 0;
    for (int v = 0; v < n; v++) {
      d[v] = 0, st[v] = 0;
      lo[v] = lo_b - Pw[v];
      hi[v] = 1 - lo_b - Pw[v];
      if (lo[v] >= 0) st[v] = -1, d[v] = lo[v];
      tr += H[(size_t)(v / K_) * KK + (v % K_) * K_ + (v % K_)];
      gmax = std::max(gmax, std::fabs(g[v]));
    }
    const double ridge = 1e-10 * tr / n + 1e-300, mtol = 1e-12 * (gmax + tr / n) + 1e-300;
    for (int c = 0; c < C; c++) ws.dirty[c] = 1;
    // block c: free set, M^-1, a = M^-1 (g_F - H_FA d_A), contributions Sc (to S) and rc (to the right side)
    auto rebuild = [&](int c) -> bool {
      const double* Hc = H + (size_t)c * KK;
      int* fr = ws.frs.data() + (size_t)c * K_;
      double* Mi = ws.Minv.data() + (size_t)c * KK;
      double* av = ws.av.data() + (size_t)c * K_;
      double* Sc = ws.Sc.data() + (size_t)c * KK;
      double* rc = ws.rc.data() + (size_t)c * K_;
      std::fill(Sc, Sc + KK, 0.0);
      std::fill(rc, rc + K_, 0.0);
      int nf = 0;
      for (int k = 0; k < K_; k++)
        if (st[c * K_ + k] == 0) fr[nf++] = k;
        else rc[k] += d[c * K_ + k];
      ws.nfr[c] = nf;
      if (nf) {
        double* rhs = ws.rhs.data();
        double* b = ws.b.data();
        double* Mm = ws.M.data();
        for (int u = 0; u < nf; u++) {
          double s = g[c * K_ + fr[u]];
          for (int k = 0; k < K_; k++)
            if (st[c * K_ + k] != 0) s -= Hc[fr[u] * K_ + k] * d[c * K_ + k];
          rhs[u] = s;
        }
        for (int u = 0; u < nf; u++) {
          for (int v = 0; v < nf; v++) Mm[u * nf + v] = Hc[fr[u] * K_ + fr[v]];
          Mm[u * nf + u] += ridge;
        }
        if (hapc::spd_inverse(nf, Mm, ws.L.data(), Mi)) {
          for (int u = 0; u < nf; u++) {
            double t = 0;
            for (int v = 0; v < nf; v++) t += Mi[u * nf + v] * rhs[v];
            av[u] = t;
          }
        } else {
          for (int col = 0; col <= nf; col++) {
            for (int u = 0; u < nf; u++) {
              for (int v = 0; v < nf; v++) Mm[u * nf + v] = Hc[fr[u] * K_ + fr[v]];
              Mm[u * nf + u] += ridge;
            }
            for (int u = 0; u < nf; u++) b[u] = col < nf ? (u == col) : rhs[u];
            if (!solve_linear(nf, Mm, b)) return false;
            if (col < nf)
              for (int u = 0; u < nf; u++) Mi[u * nf + col] = b[u];
            else
              for (int u = 0; u < nf; u++) av[u] = b[u];
          }
        }
        for (int u = 0; u < nf; u++) {
          rc[fr[u]] += av[u];
          for (int v = 0; v < nf; v++) Sc[fr[u] * K_ + fr[v]] += Mi[u * nf + v];
        }
      }
      ws.dirty[c] = 0;
      return true;
    };
    double* S = ws.S.data();
    double* r = ws.r.data();
    double* lam = ws.lam.data();
    double* Sm = ws.Sm.data();
    double* dstar = ws.dstar.data();
    for (int it = 0; it < 10 * n + 20; it++) {
      bool ok = true;
      for (int c = 0; c < C && ok; c++)
        if (ws.dirty[c]) ok = rebuild(c);
      if (!ok) break;
      std::fill(S, S + KK, 0.0);  // summed afresh: incremental updates lose precision
      std::fill(r, r + K_, 0.0);
      for (int c = 0; c < C; c++) {
        const double* Sc = ws.Sc.data() + (size_t)c * KK;
        const double* rc = ws.rc.data() + (size_t)c * K_;
        for (size_t t = 0; t < KK; t++) S[t] += Sc[t];
        for (int k = 0; k < K_; k++) r[k] += rc[k];
      }
      // S lam = r; an ancestry with no free variable gets an identity row
      std::copy(S, S + KK, Sm);
      std::copy(r, r + K_, lam);
      for (int k = 0; k < K_; k++) {
        if (Sm[k * K_ + k] <= 0) {
          for (int l = 0; l < K_; l++) Sm[k * K_ + l] = Sm[l * K_ + k] = 0;
          Sm[k * K_ + k] = 1, lam[k] = 0;
        } else {
          Sm[k * K_ + k] *= 1 + 1e-12;
        }
      }
      if (!solve_linear(K_, Sm, lam)) break;
      // d*_F = a - M^-1 lam_F; step towards it, stopping at the first bound
      double t = 1;
      int block = -1, bside = 0;
      for (int c = 0; c < C; c++) {
        const int nf = ws.nfr[c];
        const int* fr = ws.frs.data() + (size_t)c * K_;
        const double* Mi = ws.Minv.data() + (size_t)c * KK;
        const double* av = ws.av.data() + (size_t)c * K_;
        for (int u = 0; u < nf; u++) {
          double s = av[u];
          for (int v = 0; v < nf; v++) s -= Mi[u * nf + v] * lam[fr[v]];
          const int idx = c * K_ + fr[u];
          dstar[idx] = s;
          const double p = s - d[idx];
          if (p < 0 && d[idx] + p < lo[idx]) {
            const double ti = (lo[idx] - d[idx]) / p;
            if (ti < t) t = ti, block = idx, bside = -1;
          } else if (p > 0 && d[idx] + p > hi[idx]) {
            const double ti = (hi[idx] - d[idx]) / p;
            if (ti < t) t = ti, block = idx, bside = 1;
          }
        }
      }
      for (int v = 0; v < n; v++)
        if (st[v] == 0) d[v] += t * (dstar[v] - d[v]);
      if (block >= 0) {
        st[block] = bside;
        d[block] = bside < 0 ? lo[block] : hi[block];
        ws.dirty[block / K_] = 1;
        continue;
      }
      // KKT: multiplier of a variable at a bound, mu = (H_c d_c - g_c)_k + lam_k
      int rel = -1;
      double worst = mtol;
      for (int c = 0; c < C; c++) {
        const double* Hc = H + (size_t)c * KK;
        for (int k = 0; k < K_; k++) {
          const int v = c * K_ + k;
          if (st[v] == 0) continue;
          double s = -g[v] + ridge * d[v] + lam[k];
          for (int l = 0; l < K_; l++) s += Hc[k * K_ + l] * d[c * K_ + l];
          const double viol = st[v] < 0 ? -s : s;
          if (viol > worst) worst = viol, rel = v;
        }
      }
      if (rel < 0) break;
      st[rel] = 0;
      ws.dirty[rel / K_] = 1;
    }
    for (int v = 0; v < n; v++) Po[v] = Pw[v] + d[v];
    return ll;
  }

  // Newton/QP step for every window's P given Q: P1 from P0. Returns log L(P0, Q). Windows [ja, jb) only
  // (the Fitter's mini-batch warm-up, which is off for haplotype clusters, would use it).
  double sqp_P(const double* Q, const double* P0, double* P1, int ja = 0, int jb = -1) const {
    if (jb < 0) jb = D.M;
    const int kp = KP(), wa = std::min(ja, D.Wc), wb = std::min(jb, D.Wc);
    double s = 0;
    if (wb > wa) {
      Zq.resize((size_t)D.N * kp);
#pragma omp parallel for schedule(static)
      for (int i = 0; i < D.N; i++) {
        const double* q = Q + (size_t)i * K;
        double* z = Zq.data() + (size_t)i * kp;
        for (int k = 0, u = 0; k < K; k++)
          for (int l = k; l < K; l++) z[u++] = q[k] * q[l];
      }
      std::vector<double> part(wb - wa, 0.0);
#pragma omp parallel
      {
        WS ws;
        std::vector<double> buf;
#pragma omp for schedule(dynamic, 8)
        for (int w = wa; w < wb; w++) {
          part[w - wa] = D.wt[w] * p_window(w, P0, Q, P1, ws);
          for (int k = 0; k < K; k++) hapc::project_col(D.C[w], P1 + (size_t)D.off[w] * K + k, K, plo(w), buf);
        }
      }
      for (double v : part) s += v;
    }
    const int sa = std::max(ja, D.Wc) - D.Wc, sb = std::max(jb, D.Wc) - D.Wc;
    if (sb > sa) {  // SNPs: the genotype model's Newton/QP step for f (allele 0 follows)
      snp_get(P0, nullptr);
      ys.resize((size_t)Ms * K);
      s += sm.sqp_P(Q, xs.data(), ys.data(), sa, sb);
      snp_put(ys.data(), P1, sa, sb);
    }
    return s;
  }

  // Newton/QP step for every row of Q given P (ADMIXTURE's Q step, weighted multinomial likelihood): the cluster
  // windows' weighted Hessians and gradients per individual, plus (with SNPs) the genotype model's, then one QP per row.
  void sqp_Q(const double* P, const double* Q0, double* Q1, int = 0, int = -1) const {
    const int kp = KP();
    Zp.resize((size_t)D.Jc * kp);
#pragma omp parallel for schedule(static)
    for (int j = 0; j < D.Jc; j++) {
      const double* p = P + (size_t)j * K;
      double* z = Zp.data() + (size_t)j * kp;
      for (int k = 0, u = 0; k < K; k++)
        for (int l = k; l < K; l++) z[u++] = p[k] * p[l];
    }
    QH.resize((size_t)D.N * kp);
    QG.resize(nQ);
#pragma omp parallel for schedule(dynamic, 4)
    for (int i = 0; i < D.N; i++)
      hapc::kdispatch(K, [&](auto kc) {
        hapc::acc_row<decltype(kc)::value>(D.Wc, K, D.Zt.data() + (size_t)i * D.Wc * 2, D.off.data(), D.wt.data(), P,
                                           Q0 + (size_t)i * K, Zp.data(), QH.data() + (size_t)i * kp,
                                           QG.data() + (size_t)i * K);
      });
    if (q_extra_H) {
#pragma omp parallel for schedule(static)
      for (size_t u = 0; u < (size_t)D.N * kp; u++) QH[u] += q_extra_H[u];
#pragma omp parallel for schedule(static)
      for (size_t u = 0; u < nQ; u++) QG[u] += q_extra_G[u];
    }
    if (Ms) {
      snp_get(P, nullptr);
      sm.q_extra_H = QH.data(), sm.q_extra_G = QG.data();
      sm.sqp_Q(xs.data(), Q0, Q1);
      sm.q_extra_H = sm.q_extra_G = nullptr;
      return;
    }
#pragma omp parallel
    {
      std::vector<double> H((size_t)K * K), lo(K), hi(K), d(K);
#pragma omp for schedule(static)
      for (int i = 0; i < D.N; i++) {
        const double* q = Q0 + (size_t)i * K;
        double* qo = Q1 + (size_t)i * K;
        if (D.nobs[i] == 0) {
          std::copy(q, q + K, qo);
          continue;
        }
        const double* Hp = QH.data() + (size_t)i * kp;
        for (int k = 0, u = 0; k < K; k++)
          for (int l = k; l < K; l++, u++) H[k * K + l] = H[l * K + k] = Hp[u];
        for (int k = 0; k < K; k++) lo[k] = EPS - q[k], hi[k] = 1 - q[k];
        qp_active_set(K, H.data(), QG.data() + (size_t)i * K, lo.data(), hi.data(), true, d.data());
        for (int k = 0; k < K; k++) qo[k] = q[k] + d[k];
        project_simplex(K, qo, EPS);
      }
    }
  }

  // y = F(x): P step given Q, then Q step given the new P. Returns log L(x).
  double block_relax(const double* x, double* y) const {
    const double ll = sqp_P(x + nP, x, y);
    sqp_Q(y, x + nP, y + nP);
    return ll;
  }

  // Fits P to the Q in x (Q fixed): Newton steps until log L gains less than tol (at most max_steps).
  // Returns the number of steps; ll gets log L.
  int fit_P(double* x, double tol, int max_steps, double& ll) const {
    std::vector<double> y(nP);
    double prev = -INFINITY;
    int s;
    for (s = 1; s <= max_steps; s++) {
      ll = sqp_P(x + nP, x, y.data());  // log L before this step
      if (ll - prev < tol) break;
      std::copy(y.begin(), y.end(), x);
      prev = ll;
    }
    ll = loglik(x);
    return s;
  }

  // First-order (KKT) optimality, as Model::kkt: the projected-gradient mapping with a unit step on scaled
  // gradients. P: for every window and ancestry, max |proj(p + g/(2N)) - p| over the column (g = gradient of the
  // window's own, unweighted log-likelihood: the weight does not change stationarity); Q rows:
  // max |proj(q + g/(2 sum wt)) - q|. 0 exactly at a KKT point; not inflated by entries just above a bound.
  std::pair<double, double> kkt(const double* x) const {
    const double* P = x;
    const double* Q = x + nP;
    std::vector<double> G(nP + nQ, 0.0);  // cluster rows of P (unweighted) and Q (weighted)
#pragma omp parallel for schedule(dynamic, 16)
    for (int w = 0; w < D.Wc; w++) {
      const uint8_t* z = D.Z.data() + (size_t)w * 2 * D.N;
      for (int i = 0; i < D.N; i++)
        for (int a = 0; a < 2; a++) {
          const int c = z[2 * i + a];
          if (c == 255) continue;
          const double* p = P + (size_t)(D.off[w] + c) * K;
          const double* q = Q + (size_t)i * K;
          double h = 0;
          for (int k = 0; k < K; k++) h += p[k] * q[k];
          for (int k = 0; k < K; k++) G[(size_t)(D.off[w] + c) * K + k] += q[k] / h;
        }
    }
#pragma omp parallel for schedule(static)
    for (int i = 0; i < D.N; i++) {
      const double* q = Q + (size_t)i * K;
      for (int w = 0; w < D.Wc; w++)
        for (int a = 0; a < 2; a++) {
          const int c = D.Zt[((size_t)i * D.Wc + w) * 2 + a];
          if (c == 255) continue;
          const double* p = P + (size_t)(D.off[w] + c) * K;
          double h = 0;
          for (int k = 0; k < K; k++) h += p[k] * q[k];
          for (int k = 0; k < K; k++) G[nP + (size_t)i * K + k] += D.wt[w] * p[k] / h;
        }
    }
    double vp = 0, vq = 0;
#pragma omp parallel reduction(max : vp)
    {
      std::vector<double> z, buf;
#pragma omp for schedule(dynamic, 64)
      for (int w = 0; w < D.Wc; w++) {
        const int C = D.C[w];
        z.resize(C);
        for (int k = 0; k < K; k++) {
          for (int c = 0; c < C; c++) {
            const size_t t = (size_t)(D.off[w] + c) * K + k;
            z[c] = P[t] + G[t] / (2.0 * D.N);
          }
          hapc::project_col(C, z.data(), 1, plo(w), buf);
          for (int c = 0; c < C; c++) vp = std::max(vp, std::fabs(z[c] - P[(size_t)(D.off[w] + c) * K + k]));
        }
      }
    }
    if (Ms) {
      // SNP j: the column (1 - f, f) moved by (G0, G1)/(2N) and projected onto the two-point simplex moves f by
      // (G1 - G0)/(4N) = (dlogL_j/df)/(4N), clamped to the bounds; the Model's gradient is weighted by wt_j
      snp_get(P, Q);
      std::vector<double> g(xs.size());
      sm.gradient(xs.data(), g.data());
      const double* F = xs.data();
      for (int j = 0; j < Ms; j++)
        for (int k = 0; k < K; k++) {
          const double f = F[(size_t)j * K + k], lo = plo(D.Wc + j);
          const double z = std::min(std::max(f + g[(size_t)j * K + k] / D.S.wt[j] / (4.0 * D.N), lo), 1 - lo);
          vp = std::max(vp, std::fabs(z - f));
        }
      for (size_t u = 0; u < nQ; u++) G[nP + u] += g[(size_t)Ms * K + u];
    }
    std::vector<double> z(K);
    for (int i = 0; i < D.N; i++) {
      if (D.nobs[i] == 0) continue;
      const double* q = Q + (size_t)i * K;
      for (int k = 0; k < K; k++) z[k] = q[k] + G[nP + (size_t)i * K + k] / (2.0 * D.Wsum);
      project_simplex(K, z.data(), EPS);
      for (int k = 0; k < K; k++) vq = std::max(vq, std::fabs(z[k] - q[k]));
    }
    return {vp, vq};
  }
};
