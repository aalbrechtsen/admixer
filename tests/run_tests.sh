#!/bin/bash
# admixer test suite: correctness, all modes, both input types, output formats and regressions against
# the reference results in tests/expected.tsv. Runs in well under 2 minutes.
#
# usage: tests/run_tests.sh [--bin PATH] [-j THREADS] [--update] [--keep]
#   --bin PATH  admixer binary to test (default ./admixer, built with make)
#   -j N        threads per run (default 8)
#   --update    write tests/expected.tsv from this run (after an intended change of results)
#   --keep      keep the work directory (tests/work)
# Exit code: number of failed checks (0 = all passed).
#
# Checks that compare with tests/expected.tsv: the log-likelihood must be within LLTOL of the reference
# (higher by more is reported as IMPROVED and passes); iterations and times are reported, and more than
# 1.5x the reference iterations or 2x the reference time gives a warning, not a failure.
set -u
export LC_ALL=C
cd "$(dirname "$0")/.."
ROOT=$PWD
BIN=$ROOT/admixer
TH=8
UPDATE=0
KEEP=0
LLTOL=0.01
while [ $# -gt 0 ]; do
  case $1 in
    --bin) BIN=$(readlink -f "$2"); shift ;;
    -j) TH=$2; shift ;;
    --update) UPDATE=1 ;;
    --keep) KEEP=1 ;;
    *) echo "unknown option $1"; exit 99 ;;
  esac
  shift
done
T0=$(date +%s.%N)
make -s tests/unit tests/qdist || { echo "cannot build the test helpers"; exit 99; }
[ -x "$BIN" ] || { echo "no admixer binary at $BIN (run make)"; exit 99; }
W=$ROOT/tests/work
rm -rf "$W"; mkdir -p "$W"; cd "$W"
for f in "$ROOT"/tests/data/*; do ln -s "$f" .; done
EXP=$ROOT/tests/expected.tsv
NEW=$W/expected.new.tsv
printf "test\tloglik\titerations\tseconds\n" > "$NEW"
FAILS=0 WARNS=0
pass() { printf "  %-62s ok\n" "$1"; }
fail() { printf "  %-62s FAILED %s\n" "$1" "${2:-}"; FAILS=$((FAILS + 1)); }
warn() { printf "  %-62s warning: %s\n" "$1" "$2"; WARNS=$((WARNS + 1)); }
# numeric comparison: ok "description" "awk condition using a, b" a b
# (a value that is not a finite number, e.g. nan or empty, always fails)
ok() {
  if [[ $3 =~ ^[-+]?[0-9.]+([eE][-+]?[0-9]+)?$ ]] && awk -v a="$3" -v b="${4:-0}" "BEGIN{exit !($2)}"; then pass "$1"
  else fail "$1" "(values: $3 ${4:-})"; fi
}
field() { grep -m1 "^$2" "$1" | sed "s/^$2 *//"; }   # value after a log prefix
ll_of() { field "$1" "Loglikelihood:" | awk '{print $1}'; }
iters_of() { grep -m1 "^Converged in" "$1" | awk '{print $3}'; }
secs_of() { grep -m1 "^Converged in" "$1" | sed 's/.*(\([0-9.]*\) sec).*/\1/'; }
kkt_of() { grep -m1 "^Optimality check" "$1" | sed 's/.*P \([^,]*\), Q \(.*\)/\1 \2/'; }
nrows() { if [[ $1 == *.gz ]]; then zcat "$1" | wc -l; else wc -l < "$1"; fi; }
# run NAME args... : runs admixer with output prefix NAME; stdout+stderr in NAME.out
run() { local n=$1; shift; "$BIN" -j"$TH" -o "$n" "$@" > "$n.out" 2>&1; echo $? > "$n.rc"; }
# reference check of a finished run
refcheck() {
  local n=$1 log=$2 ll it s ref rit rs
  ll=$(ll_of "$log"); it=$(iters_of "$log"); s=$(secs_of "$log")
  printf "%s\t%s\t%s\t%s\n" "$n" "$ll" "$it" "$s" >> "$NEW"
  [ $UPDATE = 1 ] && { pass "$n: reference updated (loglik $ll, $it iterations, $s s)"; return; }
  read -r ref rit rs < <(awk -F'\t' -v n="$n" '$1 == n {print $2, $3, $4}' "$EXP" 2>/dev/null)
  if [ -z "${ref:-}" ]; then warn "$n" "no reference in tests/expected.tsv (run with --update)"; return; fi
  if awk -v a="$ll" -v b="$ref" -v t=$LLTOL 'BEGIN{exit !(a > b + t)}'; then
    printf "  %-62s IMPROVED (%s vs reference %s)\n" "$n: log-likelihood" "$ll" "$ref"
  else
    ok "$n: log-likelihood $ll = reference $ref (±$LLTOL)" "a >= b - $LLTOL" "$ll" "$ref"
  fi
  awk -v a="$it" -v b="$rit" 'BEGIN{exit !(a > 1.5 * b)}' && warn "$n: iterations" "$it vs reference $rit"
  awk -v a="$s" -v b="$rs" 'BEGIN{exit !(a > 2 * b && a > 1)}' && warn "$n: time" "${s}s vs reference ${rs}s"
  printf "  %-62s %s iterations (ref %s), %s s (ref %s)\n" "$n: cost" "$it" "$rit" "$s" "$rs"
}
# format checks of Q (N x K rows summing to 1) and P (M x K)
formats() {
  local n=$1 K=$2 N=$3 M=$4 pfile=$1.$2.P.gz
  ok "$n: Q has $N rows" "a == b" "$(nrows "$n.$K.Q")" "$N"
  ok "$n: Q has $K columns and rows sum to 1" "a == 0" \
    "$(awk -v K="$K" '{s=0; for(k=1;k<=NF;k++) s+=$k; if (NF != K || s < 0.9999 || s > 1.0001) bad++} END{print bad+0}' "$n.$K.Q")"
  ok "$n: P has $M rows in [0,1]" "a == b" \
    "$(zcat "$pfile" | awk -v K="$K" 'NF == K {g=1; for(k=1;k<=NF;k++) if ($k < 0 || $k > 1) g=0; n+=g} END{print n+0}')" "$M"
  ok "$n: log file written" "a == 1" "$(grep -c '^Log written' "$n.$K.log")"
}

# parental (and with paired = 1, paired) ancestry file of run n: header + N rows, simplices summing to 1, log L of the
# model >= log L of the ADMIXTURE model
parfiles() {
  local n=$1 K=$2 N=$3 f=$1.$2.parental
  ok "$n: parental file has a header and $N rows" "a == b + 1" "$(nrows "$f")" "$N"
  ok "$n: parental: 2K + 2 columns, both parents sum to 1" "a == 0" \
    "$(awk -v K="$K" 'NR > 1 {s=0; t=0; for(k=1;k<=K;k++) {s+=$k; t+=$(K+k)} if (NF != 2*K+2 || s < 0.9999 || s > 1.0001 || t < 0.9999 || t > 1.0001) bad++} END{print bad+0}' "$f")"
  ok "$n: parental log L >= ADMIXTURE log L" "a == 0" "$(awk -v K="$K" 'NR > 1 && $(2*K+1) < $(2*K+2) - 1e-6 {bad++} END{print bad+0}' "$f")"
  if [ "${4:-0}" = 1 ]; then
    local kp=$((K * (K + 1) / 2)) g=$1.$2.paired
    ok "$n: paired file has a header and $N rows" "a == b + 1" "$(nrows "$g")" "$N"
    ok "$n: paired: K(K+1)/2 + 2 columns summing to 1" "a == 0" \
      "$(awk -v P="$kp" 'NR > 1 {s=0; for(k=1;k<=P;k++) s+=$k; if (NF != P+2 || s < 0.9999 || s > 1.0001) bad++} END{print bad+0}' "$g")"
    ok "$n: paired log L >= ADMIXTURE log L" "a == 0" "$(awk -v P="$kp" 'NR > 1 && $(P+1) < $(P+2) - 1e-6 {bad++} END{print bad+0}' "$g")"
  fi
}

echo "== unit tests"
if "$ROOT/tests/unit" > unit.out 2>&1; then pass "unit tests (tests/unit.cpp)"; else cat unit.out; fail "unit tests"; fi

echo "== command line"
"$BIN" --help > help.out 2>&1; ok "--help exits with 0" "a == 0" $?
"$BIN" nonexistent.bed 3 > e1.out 2>&1; rc=$?
ok "missing input file: non-zero exit" "a != 0" $rc
ok "missing input file: error message" "a >= 1" "$(grep -c '^Error' e1.out)"
"$BIN" sim.bed 0 > e2.out 2>&1; ok "K = 0 is rejected" "a != 0" $?
run e3 --supervised sim.bed 4; ok "supervised with K != number of populations is rejected" "a != 0" "$(cat e3.rc)"

echo "== PLINK input (sim: 200 individuals, 4000 SNPs, K = 3)"
run plink sim.bed 3 -s 1
ok "plink: exit code 0" "a == 0" "$(cat plink.rc)"
refcheck plink plink.3.log
read -r kp kq < <(kkt_of plink.3.log)
ok "plink: KKT P < 1e-3" "a < 1e-3" "$kp"; ok "plink: KKT Q < 1e-5" "a < 1e-5" "$kq"
# the stopping rule: the run ends on a change below -C (1e-4), and no change is of the size of log L itself
# (GCC 11 -O3 -march=native once miscompiled ll - prev into -ll, so the rule never fired)
ok "plink: last log-likelihood change < -C (1e-4)" "a < 1e-4 && a > -1e-4" \
  "$(grep 'QN/Block' plink.3.log | tail -1 | sed 's/.*(delta): //')"
ok "plink: no log-likelihood change of the size of log L" "a == 0" \
  "$(grep 'QN/Block' plink.3.log | awk -F'\t' 'NR > 1 {split($3, l, " "); split($4, d, " "); if (d[2] > 0.01 * -l[2]) n++} END{print n+0}')"
formats plink 3 200 4000
ok "plink: no parental file by default" "a == 0" "$( [ ! -e plink.3.parental ]; echo $?)"
ok "plink: evalAdmix correlations 200 x 200" "a == 40000" "$(awk '{n+=NF} END{print n}' plink.3.corres.txt)"
read -r qmax qms qrmse < <("$ROOT/tests/qdist" plink.3.Q sim.true.Q 3)
ok "plink: Q close to the truth (RMSE < 0.05)" "a < 0.05" "$qrmse"
run plink_rep sim.bed 3 -s 1
ok "plink: same seed gives the same Q" "a == 0" "$(cmp -s plink.3.Q plink_rep.3.Q; echo $?)"
run plink_noP sim.bed 3 -s 1 --no-P --no-evaladmix
run plink_pair sim.bed 3 -s 1 --no-evaladmix --parental --paired
parfiles plink_pair 3 200 1
# --from: parental and paired ancestry from the P and Q files of the run above, no fit
run plink_from sim.bed 3 --from plink_pair --paired --parental
ok "plink --from: exit code 0" "a == 0" "$(cat plink_from.rc)"
ok "plink --from: no fit, no Q or P written" "a == 0" \
  "$( { grep -c 'QN/Block' plink_from.3.from.log; ls plink_from.3.Q plink_from.3.P.gz 2>/dev/null | wc -l; } | awk '{s += $1} END{print s}')"
parfiles plink_from 3 200 1
ok "plink --from: same parental log L as after the fit (|d| < 1e-3)" "a < 1e-3" \
  "$(paste <(tail -n +2 plink_pair.3.parental) <(tail -n +2 plink_from.3.parental) | awk '{d = $7 - $15; if (d < 0) d = -d; if (d > m) m = d} END{print m+0}')"
ok "plink --no-P: no P file, same Q" "a == 0" "$( [ ! -e plink_noP.3.P.gz ] && [ ! -e plink_noP.3.P ] && cmp -s plink.3.Q plink_noP.3.Q; echo $?)"
run plink_plain sim.bed 3 -s 1 --no-gzip --no-evaladmix
ok "plink: P.gz (one gzip member per chunk of rows) = --no-gzip text" "a == 0" "$(zcat plink.3.P.gz | cmp -s - plink_plain.3.P; echo $?)"
run plink_j1 sim.bed 3 -s 1 -j1
ok "plink: 1 thread gives the same optimum (|dll| < 1e-3)" "a < 1e-3 && a > -1e-3" \
  "$(awk -v a="$(ll_of plink_j1.3.log)" -v b="$(ll_of plink.3.log)" 'BEGIN{print a-b}')"
run plink_conv sim.bed 3 -s 1 --conv 2 -m 4
ok "plink --conv: converged" "a == 1" "$(grep -c '^Converged: ' plink_conv.3.log)"
ok "plink --conv: table has one row per run" "a >= 3" "$(nrows plink_conv.3.conv)"
ok "plink --conv: best run >= single run" "a >= b - $LLTOL" "$(ll_of plink_conv.3.log)" "$(ll_of plink.3.log)"
# --Qin/--Pin: continuing a converged run stays at its optimum
run plink_qin sim.bed 3 --Qin=plink.3.Q --no-evaladmix
ok "plink --Qin: exit code 0" "a == 0" "$(cat plink_qin.rc)"
ok "plink --Qin: same optimum as the run it continues (|dll| < 0.01)" "a < 0.01 && a > -0.01" \
  "$(awk -v a="$(ll_of plink_qin.3.log)" -v b="$(ll_of plink.3.log)" 'BEGIN{print a-b}')"
run plink_qpin sim.bed 3 --Qin=plink.3.Q --Pin=plink.3.P.gz --no-evaladmix
ok "plink --Qin --Pin: same optimum, few iterations" "a < 0.01 && a > -0.01 && b <= 5" \
  "$(awk -v a="$(ll_of plink_qpin.3.log)" -v b="$(ll_of plink.3.log)" 'BEGIN{print a-b}')" "$(iters_of plink_qpin.3.log)"
run e6 sim.bed 3 --Pin=plink.3.P.gz; ok "--Pin without --Qin is rejected" "a != 0" "$(cat e6.rc)"
run e7 sim.bed 3 --Qin=plink.3.Q --conv 2; ok "--Qin with --conv is rejected" "a != 0" "$(cat e7.rc)"
run plink_sconv sim.bed 3 -s 1 --search=3 --conv 2 -m 3 --no-evaladmix
ok "plink --search --conv: converged" "a == 1" "$(grep -c '^Converged: ' plink_sconv.3.log)"
ok "plink --search --conv: one move table per run" "a >= 2" "$(ls plink_sconv.3.run*.search | wc -l)"
ok "plink --search --conv: converged, still mixed, a mix row" "a == 1 && b == 1" "$(grep -c '^Mixing the [0-9]* searches' plink_sconv.3.log)" "$(grep -c '^mix' plink_sconv.3.conv)"
ok "plink --search --conv: log L >= the best search" "a >= b - $LLTOL" "$(ll_of plink_sconv.3.log)" \
  "$(awk 'NR > 1 && $1 != "mix" {print $3}' plink_sconv.3.conv | sort -g | tail -1)"
run plink_smix sim.bed 3 -s 1 --search=3 --conv 3 -m 2 --no-evaladmix
ok "plink --search --conv 3 -m 2: not converged" "a == 1" "$(grep -c '^Not converged: ' plink_smix.3.log)"
ok "plink --search --conv 3 -m 2: searches mixed, a mix row" "a == 1 && b == 1" "$(grep -c '^Mixing the 2 searches' plink_smix.3.log)" "$(grep -c '^mix' plink_smix.3.conv)"
ok "plink --search --conv 3 -m 2: log L >= the best search" "a >= b - $LLTOL" "$(ll_of plink_smix.3.log)" \
  "$(awk 'NR > 1 && $1 != "mix" {print $3}' plink_smix.3.conv | sort -g | tail -1)"
# --svd: SVD/ALS start (randomised SVD + alternating least squares)
run plink_svd sim.bed 3 -s 1 --svd --no-evaladmix
ok "plink --svd: exit code 0" "a == 0" "$(cat plink_svd.rc)"
ok "plink --svd: SVD/ALS start reported" "a == 1" "$(grep -c '^Start: SVD/ALS' plink_svd.3.log)"
ok "plink --svd: same optimum as the random start (|dll| < 0.01)" "a < 0.01 && a > -0.01" \
  "$(awk -v a="$(ll_of plink_svd.3.log)" -v b="$(ll_of plink.3.log)" 'BEGIN{print a-b}')"
run plink_svd0 sim.bed 3 -s 1 --conv 2 -m 3 --svd=0 --no-evaladmix
ok "plink --conv --svd=0: no SVD start" "a == 0" "$(grep -c '^Start: SVD/ALS' plink_svd0.3.log)"
ok "plink --conv: no SVD start unless --svd" "a == 0" "$(grep -c '^Start: SVD/ALS' plink_conv.3.log)"
# --search: split-merge moves within a budget of standard runs
run plink_search sim.bed 3 -s 1 --search=4 --no-evaladmix
ok "plink --search: exit code 0" "a == 0" "$(cat plink_search.rc)"
ok "plink --search: log L >= single run" "a >= b - $LLTOL" "$(ll_of plink_search.3.log)" "$(ll_of plink.3.log)"
ok "plink --search: move table has a header and the refits" "a >= 3" "$(nrows plink_search.3.search)"
formats plink_search 3 200 4000
run plink_search_x sim.bed 3 -s 1 --search=4 --search-patience=0 --search-abort-frac=0 --search-order=random --no-evaladmix
ok "plink --search, patience/early stop off, random order: log L >= single run" "a >= b - $LLTOL" "$(ll_of plink_search_x.3.log)" "$(ll_of plink.3.log)"
run plink_search_d sim.bed 3 -s 1 --search=4 --search-patience=6 --search-abort-frac=0.001 --search-order=split --no-evaladmix
ok "plink --search: the defaults are patience 6, early stop 0.001, split order" "a == 0" "$(cmp -s plink_search.3.Q plink_search_d.3.Q; echo $?)"
run plink_search_rep sim.bed 3 -s 1 --search=4 --no-evaladmix
ok "plink --search: same seed, same Q" "a == 0" "$(cmp -s plink_search.3.Q plink_search_rep.3.Q; echo $?)"
run plink_sup --supervised sim.bed 3 -s 1
ok "plink --supervised: exit code 0" "a == 0" "$(cat plink_sup.rc)"
refcheck plink_sup plink_sup.3.log
ok "plink --supervised: labelled individuals keep their population" "a == 30" \
  "$(paste sim.pop plink_sup.3.Q | awk '$1 != "-" {c = index("ABC", $1) + 1; if ($c > 0.999) n++} END{print n+0}')"
zcat plink.3.P.gz > sim.3.P.in
run plink_proj -P sim.bed 3 -s 2
ok "plink -P: exit code 0" "a == 0" "$(cat plink_proj.rc)"
read -r qmax qms qrmse < <("$ROOT/tests/qdist" plink_proj.3.Q plink.3.Q 3)
ok "plink -P: Q from the fixed P equals the joint fit (max |dQ| < 1e-3)" "a < 1e-3" "$qmax"
rm -f sim.3.P.in
# pseudohaploid: one allele per entry (heterozygous calls: an allele from a fixed hash of SNP and individual)
run plink_hap sim.bed 3 -s 1 --pseudohaploid
ok "plink --pseudohaploid: exit code 0" "a == 0" "$(cat plink_hap.rc)"
refcheck plink_hap plink_hap.3.log
read -r kp kq < <(kkt_of plink_hap.3.log)
ok "plink --pseudohaploid: KKT P < 1e-3" "a < 1e-3" "$kp"; ok "plink --pseudohaploid: KKT Q < 1e-5" "a < 1e-5" "$kq"
formats plink_hap 3 200 4000
ok "plink --pseudohaploid: heterozygous calls reported" "a == 1" "$(grep -c '^Pseudohaploid analysis: one allele per entry; [1-9]' plink_hap.3.log)"
read -r qmax qms qrmse < <("$ROOT/tests/qdist" plink_hap.3.Q sim.true.Q 3)
ok "plink --pseudohaploid: Q close to the truth (RMSE < 0.1)" "a < 0.1" "$qrmse"
ok "plink --pseudohaploid: evalAdmix correlations ~0 under the correct model (|mean| < 0.01)" "a < 0.01 && a > -0.01" \
  "$(awk '{for (i = 1; i <= NF; i++) if ($i != "nan" && $i != "NA") {s += $i; n++}} END{print s / n}' plink_hap.3.corres.txt)"
run plink_hap_rep sim.bed 3 -s 1 --pseudohaploid
ok "plink --pseudohaploid: same seed gives the same Q" "a == 0" "$(cmp -s plink_hap.3.Q plink_hap_rep.3.Q; echo $?)"
run e4 sim.bed 3 --pseudohaploid --parental; ok "--pseudohaploid with --parental is rejected" "a != 0" "$(cat e4.rc)"
run e5 sim_d3.beagle.gz 3 --pseudohaploid; ok "--pseudohaploid with beagle input is rejected" "a != 0" "$(cat e5.rc)"

echo "== beagle input (GLs of the first 2000 SNPs: 3x depth; mixed 0.5-6x depth)"
for d in d3 mixed; do
  n=bgl_$d
  run $n sim_$d.beagle.gz 3 -s 1
  ok "$n: exit code 0" "a == 0" "$(cat $n.rc)"
  refcheck $n $n.3.log
  read -r kp kq < <(kkt_of $n.3.log)
  ok "$n: KKT P < 1e-3" "a < 1e-3" "$kp"; ok "$n: KKT Q < 1e-5" "a < 1e-5" "$kq"
  M=$(grep -m1 '^Input: genotype likelihoods' $n.3.log | sed 's/.*; \([0-9]*\) sites after filtering.*/\1/')
  formats $n 3 200 "$M"
  run ${n}_from sim_$d.beagle.gz 3 --from $n
  parfiles ${n}_from 3 200
  ok "$n: full log-likelihood reported" "a == 1" "$(grep -c '^Loglikelihood over all GL entries' $n.3.log)"
  read -r qmax qms qrmse < <("$ROOT/tests/qdist" $n.3.Q sim.true.Q 3)
  ok "$n: Q close to the truth (RMSE < 0.12)" "a < 0.12" "$qrmse"
  ok "$n: evalAdmix correlations 200 x 200" "a == 40000" "$(awk '{n+=NF} END{print n}' $n.3.corres.txt)"
  ok "$n: evalAdmix correlations ~0 under the correct model (|mean| < 0.01)" "a < 0.01 && a > -0.01" \
    "$(awk '{for(k=1;k<=NF;k++) if ($k != "NA") {s+=$k; n++}} END{print s/n}' $n.3.corres.txt)"
done
# evalAdmix for GLs against the genotypes: a misfit (K = 2 for 3 populations) of the first 2000 SNPs. The GL
# fit's P is given to the true genotypes (sim2000.bed, projection -P), so both evaluate the same model; the GL
# correlations must show the same pattern as the genotype ones
run gl2 sim_d3.beagle.gz 2 -s 1 --minMaf=0
zcat gl2.2.P.gz > sim2000.2.P.in
run gt2 -P sim2000.bed 2 -s 1
rm -f sim2000.2.P.in
ok "evalAdmix GL vs genotypes, misfit K = 2: correlation of the matrices > 0.75" "a > 0.75" \
  "$(paste gt2.2.corres.txt gl2.2.corres.txt | awk '{n=NF/2; for(k=1;k<=n;k++) if ($k != "NA") {x=$k; y=$(k+n); sx+=x; sy+=y; sxx+=x*x; syy+=y*y; sxy+=x*y; m++}} END{print (sxy-sx*sy/m)/sqrt((sxx-sx*sx/m)*(syy-sy*sy/m))}')"
run bgl_rep sim_d3.beagle.gz 3 -s 1
ok "beagle: same seed gives the same Q" "a == 0" "$(cmp -s bgl_d3.3.Q bgl_rep.3.Q; echo $?)"
run bgl_keep sim_mixed.beagle.gz 3 -s 1 --keep-missing
full=$(field bgl_mixed.3.log "Loglikelihood over all GL entries, missing ones included (as NGSadmix):")
ok "beagle --keep-missing: full log-likelihood >= that of the default fit" "a >= b - 1e-3" "$(ll_of bgl_keep.3.log)" "$full"
run bgl_emh sim_d3.beagle.gz 3 -s 1 --hess=em
ok "beagle --hess=em: same optimum as the exact curvature (|dll| < 0.05)" "a < 0.05 && a > -0.05" \
  "$(awk -v a="$(ll_of bgl_emh.3.log)" -v b="$(ll_of bgl_d3.3.log)" 'BEGIN{print a-b}')"
run bgl_sup --supervised sim_d3.beagle.gz 3 -s 1
ok "beagle --supervised: exit code 0" "a == 0" "$(cat bgl_sup.rc)"
refcheck bgl_sup bgl_sup.3.log
ok "beagle --supervised: labelled individuals keep their population" "a == 30" \
  "$(paste sim.pop bgl_sup.3.Q | awk '$1 != "-" {c = index("ABC", $1) + 1; if ($c > 0.999) n++} END{print n+0}')"
zcat bgl_d3.3.P.gz > sim_d3.3.P.in
run bgl_proj -P sim_d3.beagle.gz 3 -s 2
read -r qmax qms qrmse < <("$ROOT/tests/qdist" bgl_proj.3.Q bgl_d3.3.Q 3)
ok "beagle -P: Q from the fixed P equals the joint fit (max |dQ| < 1e-3)" "a < 1e-3" "$qmax"
rm -f sim_d3.3.P.in
run bgl_conv sim_d3.beagle.gz 3 -s 1 --conv 2 -m 4
ok "beagle --conv: converged" "a == 1" "$(grep -c '^Converged: ' bgl_conv.3.log)"
run bgl_svd sim_d3.beagle.gz 3 -s 1 --svd --no-evaladmix
ok "beagle --svd: same optimum as the random start (|dll| < 0.01)" "a < 0.01 && a > -0.01" \
  "$(awk -v a="$(ll_of bgl_svd.3.log)" -v b="$(ll_of bgl_d3.3.log)" 'BEGIN{print a-b}')"
run bgl_search sim_d3.beagle.gz 3 -s 1 --search=4 --no-evaladmix
ok "beagle --search: exit code 0" "a == 0" "$(cat bgl_search.rc)"
ok "beagle --search: log L >= single run" "a >= b - $LLTOL" "$(ll_of bgl_search.3.log)" "$(ll_of bgl_d3.3.log)"
run bgl_qin sim_d3.beagle.gz 3 --Qin=bgl_d3.3.Q --Pin=bgl_d3.3.P.gz --no-evaladmix
ok "beagle --Qin --Pin: same optimum (|dll| < 0.01)" "a < 0.01 && a > -0.01" \
  "$(awk -v a="$(ll_of bgl_qin.3.log)" -v b="$(ll_of bgl_d3.3.log)" 'BEGIN{print a-b}')"

echo "== haplotype clusters (hapla .bca: 1000 Genomes chr20, 660 individuals, 150 windows, 3725 clusters, K = 3)"
run hap hapc.bca 3 -s 1
ok "hap: exit code 0" "a == 0" "$(cat hap.rc)"
refcheck hap hap.3.log
read -r kp kq < <(kkt_of hap.3.log)
ok "hap: KKT P < 1e-3" "a < 1e-3" "$kp"; ok "hap: KKT Q < 1e-5" "a < 1e-5" "$kq"
formats hap 3 660 3725
ok "hap: ids file with 660 rows" "a == 660" "$(nrows hap.3.ids)"
ok "hap: P columns sum to 1 within each window" "a == 0" "$(zcat hap.3.P.gz | awk -v W=hapc.win 'BEGIN{while ((getline l < W) > 0) if (l !~ /^#/) {split(l, f, "\t"); C[++nw] = f[6]}; w = 1; r = 0}
  {for (k = 1; k <= NF; k++) s[k] += $k; if (++r == C[w]) {for (k = 1; k <= NF; k++) {if (s[k] < 0.9999 || s[k] > 1.0001) bad++; s[k] = 0}; r = 0; w++}}
  END{print bad + 0}')"
run hap_list hapc.filelist 3 -s 1
ok "hap: two files in a .filelist give the same Q as one" "a == 0" "$(cmp -s hap.3.Q hap_list.3.Q; echo $?)"
run hap_snp hapc.bca 3 -s 1 --keep=hapc.keep --snp=hapc_snp.gt.gz
ok "hap --snp: exit code 0" "a == 0" "$(cat hap_snp.rc)"
refcheck hap_snp hap_snp.3.log
ok "hap --snp: 600 SNPs inside windows, 70 dropped" "a == 1" "$(grep -c '600 inside cluster windows .*, 70 outside' hap_snp.3.log)"
read -r kp kq < <(kkt_of hap_snp.3.log)
ok "hap --snp: KKT P < 1e-3" "a < 1e-3" "$kp"; ok "hap --snp: KKT Q < 1e-5" "a < 1e-5" "$kq"
formats hap_snp 3 400 3725
ok "hap --snp: SNP P with 2 rows per SNP" "a == 1200" "$(nrows hap_snp.3.snp.P.gz)"
ok "hap --keep: ids are the kept individuals" "a == 0" "$(cmp -s hap_snp.3.ids hapc.keep; echo $?)"
run hap_score hapc.bca 3 --keep=hapc.keep --snp=hapc_snp.gt.gz --Qin=hap_snp.3.Q --Pin=hap_snp.3.P.gz,hap_snp.3.snp.P.gz \
  --prime=0 --max-iter=0
ok "hap --Qin --Pin --max-iter=0: log L of the written fit (6 decimals) within 0.05" "a > b - 0.05 && a < b + 0.05" \
  "$(ll_of hap_score.3.log)" "$(ll_of hap_snp.3.log)"
run hap_qin hapc.bca 3 --keep=hapc.keep --snp=hapc_snp.gt.gz --Qin=hap_snp.3.Q
ok "hap --Qin: continuing the fit gives log L >= the fit's - 1e-3" "a >= b - 1e-3" "$(ll_of hap_qin.3.log)" "$(ll_of hap_snp.3.log)"
# --search on haplotype clusters (split direction from cluster counts, P refitted by Newton steps)
run hap_search hapc.bca 3 -s 1 --search=4
ok "hap --search: log L >= single run" "a >= b - $LLTOL" "$(ll_of hap_search.3.log)" "$(ll_of hap.3.log)"
ok "hap --search: move table written" "a >= 2" "$(nrows hap_search.3.search)"
run hap_sconv hapc.bca 3 -s 1 --keep=hapc.keep --snp=hapc_snp.gt.gz --search=3 --conv 2 -m 2
ok "hap --snp --conv --search: exit code 0" "a == 0" "$(cat hap_sconv.rc)"
ok "hap --snp --conv --search: searches mixed, a mix row" "a == 1 && b == 1" \
  "$(grep -c '^Mixing the 2 searches' hap_sconv.3.log)" "$(grep -c '^mix' hap_sconv.3.conv)"
ok "hap --snp --conv --search: log L >= single run" "a >= b - $LLTOL" "$(ll_of hap_sconv.3.log)" "$(ll_of hap_snp.3.log)"
# --input2: SNPs from a PLINK .bed with clusters (the --snp model), and joint models with a shared Q
run hap_in2 hapc.bca 3 -s 1 --keep=hapc.keep --input2=hapc_snp.bed
ok "hap --input2=.bed: same Q as --snp=.gt.gz" "a == 0" "$(cmp -s hap_in2.3.Q hap_snp.3.Q; echo $?)"
run hap_in2w hapc.bca 3 -s 1 --keep=hapc.keep --input2=hapc_snp.bed --input2-weight=3
ok "hap --input2-weight=3: SNPs weighted 3/#SNPs" "a == 1" "$(grep -c 'weighted 3/#SNPs' hap_in2w.3.log)"
run joint_same sim.bed 3 -s 1 --input2=sim.bed --input2-weight=2
ok "joint: the same .bed twice (W = 2): log L = 3 x the single run's" "a < 0.05 && a > -0.05" \
  "$(awk -v a="$(ll_of joint_same.3.log)" -v b="$(ll_of plink.3.log)" 'BEGIN{print a - 3 * b}')"
read -r qmax qms qrmse < <("$ROOT/tests/qdist" joint_same.3.Q plink.3.Q 3)
ok "joint: the same .bed twice: Q of the single run (max |dQ| < 1e-3)" "a < 1e-3" "$qmax"
run joint_bgl sim.bed 3 -s 1 --input2=sim_d3.beagle.gz
ok "joint .bed + beagle: exit code 0" "a == 0" "$(cat joint_bgl.rc)"
ok "joint .bed + beagle: KKT Q < 1e-5" "a < 1e-5" "$(awk '/^Optimality/ {print $NF}' joint_bgl.3.log)"
ok "joint .bed + beagle: P of both inputs written" "a == 1 && b == 1" "$(ls joint_bgl.3.P.gz | wc -l)" "$(ls joint_bgl.3.input2.P.gz | wc -l)"
run joint_s sim_d3.beagle.gz 3 -s 1 --input2=sim.bed --input2-weight=0.5 --search=3 --conv 2 -m 2
ok "joint beagle + .bed --conv --search: exit code 0, a mix row" "a == 0 && b == 1" "$(cat joint_s.rc)" "$(grep -c '^mix' joint_s.3.conv)"
# --input2-weight=FILE: a weight per site of the second input (one per line, in the input's order)
awk '{print 2}' sim.bim > w_two.txt
awk '{print $2, 2}' sim.bim > w_two_id.txt
run joint_wf sim.bed 3 -s 1 --input2=sim.bed --input2-weight=w_two.txt
ok "joint: a weight file of 2s = --input2-weight=2 (log L)" "a == b" "$(ll_of joint_wf.3.log)" "$(ll_of joint_same.3.log)"
read -r qmax qms qrmse < <("$ROOT/tests/qdist" joint_wf.3.Q joint_same.3.Q 3)
ok "joint: a weight file of 2s = --input2-weight=2 (Q, max |dQ| < 1e-6)" "a < 1e-6" "$qmax"
run joint_wid sim.bed 3 -s 1 --input2=sim.bed --input2-weight=w_two_id.txt
ok "joint: 'ID weight' lines are rejected (weights are by line only)" "a != 0" "$(cat joint_wid.rc)"
awk '{print 1}' sim.bim | head -2000 > w_bgl.txt
run joint_wbgl sim.bed 3 -s 1 --input2=sim_d3.beagle.gz --input2-weight=w_bgl.txt
ok "joint: weights by line for a filtered beagle file (1s) = no file (log L)" "a == b" "$(ll_of joint_wbgl.3.log)" "$(ll_of joint_bgl.3.log)"
head -3 w_two.txt > w_short.txt
run joint_wshort sim.bed 3 --input2=sim.bed --input2-weight=w_short.txt
ok "joint: a weight file with the wrong count is rejected" "a != 0" "$(cat joint_wshort.rc)"
# hapla's weights given as a file (1 / SNPs in the window; 0 outside every window) reproduce the default
awk 'NR == FNR { if ($1 !~ /^#/) { sub(/^chr/, "", $1); nw++; c[nw] = $1; b[nw] = $2; e[nw] = $3 } next }
     { ch = $1; sub(/^chr/, "", ch); w = 0
       for (k = 1; k <= nw; k++) if (c[k] == ch && b[k] <= $4) w = k
       par[FNR] = (w && $4 <= e[w]) ? w : 0; if (par[FNR]) n[par[FNR]]++ }
     END { for (j = 1; j <= FNR; j++) print par[j] ? 1 / n[par[j]] : 0 }' hapc.win hapc_snp.bim > w_hapla.txt
run hap_wf hapc.bca 3 -s 1 --keep=hapc.keep --input2=hapc_snp.bed --input2-weight=w_hapla.txt
ok "hap --input2-weight=FILE with hapla's weights = the default (log L)" "a < 1e-3 && a > -1e-3" \
  "$(awk -v a="$(ll_of hap_wf.3.log)" -v b="$(ll_of hap_in2.3.log)" 'BEGIN{print a - b}')"
# --input2-weight=auto (the default): clusters + beagle sites placed in the windows by their marker names (chr_pos),
# 1/(sites in the window); the beagle of the test SNPs (GL 1 for the called genotype) is then the clusters + .bed
# model, up to the constant sum_j w_j (hets_j) log 2 = 11768.0795 of the GLs
run hap_bgl hapc.bca 3 -s 1 --keep=hapc.keep --input2=hapc_snp.beagle.gz --minMaf=0
ok "hap + beagle auto: 600 sites in 150 windows, 70 outside left out" "a == 1 && b == 1" \
  "$(grep -c '600 sites in 150 windows' hap_bgl.3.log)" "$(grep -c '70 sites of weight 0' hap_bgl.3.log)"
run hap_bgl_a hapc.bca 3 -s 1 --keep=hapc.keep --input2=hapc_snp.beagle.gz --minMaf=0 --input2-weight=auto
ok "hap + beagle: the default is --input2-weight=auto" "a == 0" "$(cmp -s hap_bgl.3.Q hap_bgl_a.3.Q; echo $?)"
run hap_bgl_q hapc.bca 3 --keep=hapc.keep --input2=hapc_snp.beagle.gz --minMaf=0 --Qin=hap_in2.3.Q
read -r qmax qms qrmse < <("$ROOT/tests/qdist" hap_bgl_q.3.Q hap_in2.3.Q 3)
ok "hap + beagle auto from the clusters + .bed fit stays there (max |dQ| < 1e-3)" "a < 1e-3" "$qmax"
ok "hap + beagle auto: log L = clusters + .bed + the GL constant (+-0.05)" "a < 0.05 && a > -0.05" \
  "$(awk -v a="$(ll_of hap_bgl_q.3.log)" -v b="$(ll_of hap_in2.3.log)" 'BEGIN{print a - b - 11768.0795}')"
run joint_auto sim.bed 3 -s 1 --input2=sim_d3.beagle.gz
ok "joint .bed + beagle: auto has no regions (1 per site)" "a == 1" "$(grep -c 'no haplotype-cluster windows' joint_auto.3.log)"
zcat hapc_snp.beagle.gz | awk 'NR == 1 {print; next} {$1 = "m" NR; print}' OFS='\t' | gzip > bgl_nopos.beagle.gz
run hap_nopos hapc.bca 3 --keep=hapc.keep --input2=bgl_nopos.beagle.gz --minMaf=0
ok "hap + beagle auto: marker names without a position are rejected" "a != 0" "$(cat hap_nopos.rc)"
run joint_e1 sim.bed 3 --input2=hapc.bca; ok "--input2 with haplotype clusters second is rejected" "a != 0" "$(cat joint_e1.rc)"
run joint_e2 sim.bed 3 --input2=sim.bed --supervised; ok "--input2 --supervised is rejected" "a != 0" "$(cat joint_e2.rc)"
run hap_e1 hapc.bca 3 --supervised; ok "hap: --supervised is rejected" "a != 0" "$(cat hap_e1.rc)"
run hap_e2 sim.bed 3 --snp=hapc_snp.gt.gz; ok "--snp with PLINK input is rejected" "a != 0" "$(cat hap_e2.rc)"

if [ $UPDATE = 1 ]; then cp "$NEW" "$EXP"; echo "reference results written to tests/expected.tsv"; fi
T=$(awk -v a="$T0" -v b="$(date +%s.%N)" 'BEGIN{printf "%.0f", b-a}')
echo
if [ $FAILS = 0 ]; then echo "ALL TESTS PASSED ($WARNS warnings, ${T}s; binary $BIN)"; else echo "$FAILS CHECK(S) FAILED ($WARNS warnings, ${T}s)"; fi
cd "$ROOT"; [ $KEEP = 1 ] || rm -rf "$W"
exit $FAILS
