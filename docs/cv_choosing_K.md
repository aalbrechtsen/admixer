# Why standard CV is inappropriate for determining K

8 December 2026

## Summary

**K = 7 is the best K for these data.** At K = 7 the admixture proportions cluster every individual with its own locality: each of the 7 localities gets its own component. Standard CV nevertheless picks K = 4.

Standard CV (as in ADMIXTURE: one random start, warm-start folds, raw deviance) is unreliable for choosing K, for three reasons:

1. **The fits do not reach the maximum at high K.** Single starts find the global maximum in about half the runs at K = 6–7 and never at K ≥ 8, and the fold fits inherit this. At K = 7, non-converged fits give CV error 0.790–0.880 against 0.790 when converged, and every value at K ≥ 8 comes from non-converged fits.
2. **Masking genotypes makes the estimates worse.** Each fold fit loses the masked genotypes: 20 % of the data with 5 folds. The fold estimates of P and Q are therefore worse than the full-data fit, and most so for components fitted on few individuals. This shows as a CV error that falls as the number of folds grows and less is masked: from 5 to 100 folds it drops by 0.022 at K = 4 and 0.080 at K = 7 (raw), and by 0.009 at K = 5 and 0.013 at K = 7 with P shrunk. Because the loss grows with K, 5-fold CV penalises high K for a reason that has nothing to do with the full-data fit.
3. **The main reason: the effective sample size is small at high K.** Each component is then fitted on only a few individuals (about 10 per locality here). Their allele frequencies hit the 1e−5 bound at SNPs where those individuals carry no copy of an allele, and masked genotypes at those SNPs dominate the deviance. Because of this, even fully converged folds put the CV minimum at K = 4.

Fixing reason 1 alone (converged fits) does not move the minimum, and more folds (reason 2) only lower it. Fixing reason 3 as well, by shrinking P with a pseudo-count of 0.5–2 before scoring, moves it to K = 6, with K = 7 nearly tied.

**evalAdmix is a better alternative.** There is no true K, only more or less useful ones. evalAdmix's correlation of residuals shows what structure each K leaves unexplained. Here K = 7 is the smallest K that leaves none, and K = 8–10 add nothing. This needs one converged fit per K and no folds, and admixer computes it by default.

Data: blue wildebeest (Liu et al. 2024, Nature Communications 15:2921), N = 73 individuals from 7 localities, M = 37,567 SNPs after LD pruning of 990,980 called SNPs.

- **Convergence.** Single starts (ADMIXTURE or admixer) find the global maximum in about half the runs at K = 6–7 and never at K ≥ 8. `--conv 5 -m 50` converges for K = 2–7 and never converges at K ≥ 8.
- **CV with converged folds.** Running 5–50 random starts per fold, with the `--conv` test inside each fold, gives the same CV error as ADMIXTURE-style warm-start folds at K = 2–5 and 7. It does not lower CV at K = 6–7.
- **Effect of non-convergence.** Mixed: at K = 7 non-converged fits score higher (0.790–0.880 vs 0.790); at K = 6 the local optimum scores lower (0.723 vs 0.770).
- **More folds** (5 → 100) lower the CV error, most at high K, but raw CV still picks K = 4.
- **P shrinkage** with a = 0.5–2 picks K = 6 at every fold count; K = 7 is within 0.004.

## Data and methods

All runs use the blue wildebeest data from Liu et al. (2024), *Introgression and disruption of migration routes have shaped the genetic integrity of wildebeest populations*, Nature Communications 15:2921 ([doi:10.1038/s41467-024-47015-y](https://doi.org/10.1038/s41467-024-47015-y)). It is the admixer README example: N = 73 individuals from 7 localities (3–28 per locality, about 10 on average). The 990,980 called SNPs were LD-pruned with PCAone (`--ld`), which corrects for population structure, leaving **M = 37,567 SNPs** (PLINK bed, "noLD"). The README's K = 7 solution (log L −2,906,767.50) is the global maximum found here.

**CV error.** Both programs mask a random set of non-missing genotypes per fold, refit, and score the masked entries by the binomial deviance d = g·log(g/μ) + (2−g)·log((2−g)/(2−μ)), with μ = 2·Σ_k q_ik·p_jk. CV error = mean d over all masked entries. admixer's scale matches ADMIXTURE's (K = 3: 0.6762 vs 0.6765).

**ADMIXTURE 1.3.0** `--cv=5`: one full-data fit from one random start, then each fold refit warm-started from that fit with a looser convergence criterion. One seed per CV; the seed also changes the fold split. Run for seeds 1–10, K = 2–10.

**admixer --cv** (test build 0.2.13-cv, branch `cv`): a fixed fold split (`--cv-seed=1`) so methods are compared on identical folds. Fold fits run in one of two modes:

| Mode | Full-data fit | Each fold |
|---|---|---|
| warm (as ADMIXTURE) | 1 start, or `--conv` (best of several) | 1 refit, warm-started from the full fit |
| multi (random starts) | `--conv` | `--conv` test inside the fold: 5–50 random starts, the best-log L fit predicts |

**Convergence.** `--conv X -m 50` runs random starts until X runs agree with the best run (max |ΔQ| < 0.01 after matching components), up to 50 runs. A run is called converged only when it reached that agreed best solution. ADMIXTURE's convergence is unknown: it has no multi-start test.

**P shrinkage.** For prediction only, each fold's P is shrunk by a pseudo-count a: p′ = (n_k·p + a)/(n_k + 2a), where n_k = training alleles assigned to component k (Σ_i 2·q_ik over training individuals). The fit itself is unchanged.

## How ADMIXTURE CV works

ADMIXTURE CV (`--cv=5`) fits the full data from one random start and splits the observed genotypes into 5 random folds. For each fold it sets that fold's genotypes to missing, refits Q and P starting from the full fit, and predicts each masked genotype from h = Σ_k q_ik·p_kj. The CV error is the mean binomial deviance of the masked genotypes, and the K with the lowest CV error is chosen. One overconfident prediction (h = 0.00001 for a heterozygote) costs 10.1, so a few such genotypes can dominate the average.

![How ADMIXTURE CV works, on toy data (10 individuals, 14 SNPs): 1 fit all the data from one random start; 2 split the observed genotypes into 5 random folds; 3 set one fold to missing and refit Q and P starting from the full fit; 4 predict each masked genotype from h = Σ_k q_ik p_kj, score it with the binomial deviance, and average over all masked genotypes. An overconfident prediction (h = 0.00001 for a heterozygote) costs 10.1.](cv_choosing_K/admixture_cv_schematic.png)

## Admixture proportions: K = 7 clusters individuals by locality

Before looking at CV, look at the admixture proportions of the converged fits (`admixer --conv 5 -m 50 -s 1`, K = 2–7). Each K from 3 to 7 gives one more locality its own ancestry. K = 3 separates W-Serengeti from B-Ethosha, C-Luangwa and N-Selous. K = 4 gives E-Monduli its own ancestry, K = 5 B-Ethosha, K = 6 C-Luangwa, and K = 7 separates E-Amboseli from E-Nairobi. **At K = 7 every individual is clustered with its own locality**: each of the 7 localities has its own component, and each locality's mean proportion of that component is 0.95–1.00. **K = 7 is therefore the best K for these data.** The rest of this report shows why standard CV does not find it, and how evalAdmix confirms it.

![Admixture proportions for K = 2–7 (admixer --conv 5 -m 50 -s 1, all converged), drawn with evalAdmix's plotAdmix. Components are matched across K so each ancestry keeps its colour; individuals are grouped by locality.](cv_choosing_K/admix_K2-7.png)

## Issue 1: the fits do not reach the maximum

At high K a single random start often stops at a local optimum, so ADMIXTURE CV scores a different fit for each seed. Converging the fits removes this spread but does not move the CV minimum.

### Convergence of the full-data fit

Single starts reach the global maximum reliably only for K ≤ 5; at K = 6–7 about half do, and at K ≥ 8 none of 10 do. ADMIXTURE and admixer behave the same.

![Log likelihood landscape with two local optima and one global maximum. Random starts climb to the nearest peak; --conv can agree on a local peak; the split-merge search (--search) jumps from a local peak to the global one.](cv_choosing_K/local_global.png)

| K | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|
| admixer single starts at the best solution (of 10) | 10 | 10 | 9 | 10 | 5 | 5 | 0 | 0 | 0 |
| ADMIXTURE single starts at the best solution (of 10) | 10 | 10 | 9 | 10 | 3 | 5 | 0 | 0 | 0 |
| admixer `--conv 5 -m 50` at the best solution (of 10 seeds) | 10 | 10 | 10 | 10 | 7 | 10 | 2 | 0 | 1 |
| admixer `--search` at the best solution (of 10) | 10 | 10 | 10 | 10 | 10 | 10 | 2 | 3 | 0 |

**K = 2–5 and K = 7 converge correctly** with `--conv 3` and `--conv 5` for every seed (`--conv 3`: seeds 1, 101, 201; `--conv 5`: 10 seeds, 1, 101, …, 901). The K = 7 solution equals the README example.

**K ≥ 8 never converges.** With `--conv 5 -m 50`, every seed ended with “1 of 50 runs agree” at K = 8, 9 and 10: each start lands on a different solution.

**`--search` finds the global maximum for K ≤ 7.** EM only climbs, so each start ends on the nearest peak. admixer `--search` (split-merge: merge two components, split another, from a random start) jumps between peaks. With 10 seeds per K it reached the best solution in every seed for K = 2–7, including K = 6, where single starts reached it in 3–5 of 10 and `--conv 5` in 7 of 10 seeds (the other three agreed on a local optimum 17,345 log L units below the best). The cost is similar to `--conv`: 1–14 standard runs per fit (mean 9–10 at K = 4–7) against 5–21 for `--conv 5`. At K ≥ 8 no method finds the same solution twice; the best fits seen came from `--search` (K = 8 and 9; 2 and 3 of 10 seeds) and `--conv` (K = 8 and 10). The best solution is the highest log L over all runs of every method (single starts, `--conv`, `--search`); a run is at it when max |ΔQ| < 0.01 after matching components.

**Inside CV folds** (random starts per fold, `--conv 5 -m 50`, 5 folds × 3 seeds) the starts needed per fold were:

| K | starts per fold | folds converged |
|---|---|---|
| 2–3 | 5 | 15 of 15 |
| 4–5 | 5–7 | 15 of 15 |
| 6 | 5–28 | 15 of 15 |
| 7 | 6–21 | 15 of 15 |
| 8 | 23–50 | 9 of 15 |
| 9–10 | 50 | 0 of 15 |

### CV error by K: ADMIXTURE vs admixer (5 folds)

All methods put the CV minimum at K = 3–4 (CV error 0.676), whether or not the fold fits converge. Converged random-start folds do not give a lower CV error than ADMIXTURE's single warm-start folds; at K = 2–5 they give the same value to 3 decimals.

![Boxplots of CV error by K, 5 folds: ADMIXTURE (10 seeds) and admixer --conv 5 -m 50 with warm-start or random-start folds (10 seeds each). Dots are seeds: in the method colour when converged (full fit at the best solution; random-start folds also need all 5 folds converged), yellow when not.](cv_choosing_K/cv_by_K_box.png)

Median CV error over seeds (range in brackets). ADMIXTURE and admixer single start: 10 seeds each. admixer `--conv 5 -m 50`: 10 seeds (1, 101, …, 901).

| K | ADMIXTURE (1 seed per CV) | admixer, 1 start, warm folds | admixer --conv 5, warm folds | admixer --conv 5, 5–50 random starts per fold |
|---|---|---|---|---|
| 2 | 0.712 | 0.712 | 0.712 | 0.712 |
| 3 | 0.676 | 0.676 | 0.676 | 0.676 |
| 4 | 0.676 (0.674–0.697) | 0.676 (0.676–0.702) | 0.676 | 0.676 |
| 5 | 0.697 (0.693–0.701) | 0.701 | 0.701 | 0.701 |
| 6 | 0.767 (0.709–0.805) | 0.746 (0.723–0.770) | 0.770 (0.723–0.770) | 0.761 (0.741–0.770) |
| 7 | 0.785 (0.774–0.874) | 0.794 (0.790–0.880) | 0.790 | 0.790 |
| 8 | 0.867 (0.830–0.890) | 0.888 (0.863–0.917) | 0.895 (0.888–0.911) | 0.872 (0.870–0.886) |
| 9 | 0.972 (0.910–0.982) | 0.983 (0.968–0.992) | 0.988 (0.951–1.005) | 0.984 (0.981–0.996) |
| 10 | 1.046 (0.959–1.071) | 1.083 (1.034–1.105) | 1.073 (1.050–1.112) | 1.095 (1.085–1.100) |

- **ADMIXTURE's spread comes from two sources:** the fold split changes with its seed, and its full fit lands on different optima. admixer keeps one fold split, so its spread is only the optimum.
- **At K = 6 a non-converged fit can score better.** The local optimum (log L −2,956,299) gives CV 0.723 with warm folds; the global maximum gives 0.770. Why the worse fit predicts better was not examined.
- **At K = 7 all converged fits give 0.790.** Non-converged single starts give 0.790–0.880, i.e. higher, which supports the original hypothesis for this K, but the converged value is still far above K = 3–4.
- **K ≥ 8 values come from non-converged fits** in every method; they rise steeply and do not affect the choice of K.

#### The global maximum gives a higher CV error than a local optimum

The wildebeest K = 6 case above is not a one-off. In a reindeer subset (N = 96 from 12 localities of 2–19 individuals, M = 107,002 SNPs) I ran 5-fold CV with warm-start folds for K = 2–12. Each K got 10 single random starts (admixer's default, equivalent to `--svd 0` and to ADMIXTURE) and one split-merge search (`--search`), which finds the best fit. All runs used the same fold split, so the only difference between runs is which full-data solution the folds start from.

![Left: CV error by K for 10 single random starts and the --search fit, reindeer N = 96, M = 107k. Right: for K = 9–12, CV error against how far each fit's log likelihood is below the best found.](cv_choosing_K/globalmax_cv.png)

- **Where fits converge easily (K = 2, 4–8), every start reaches the same solution** and gets the same CV error. CV picks K = 5 for every run.
- **Where they do not (K ≥ 10), the better the full-data fit, the higher the CV error.** At K = 12 the `--search` fit gives 0.647, while single starts 20,000–64,000 log-likelihood units below it give 0.559–0.606. At K = 11 it is 0.566 against 0.516–0.553.
- So failing to converge does not inflate the CV error at high K; here it lowers it. Reaching the global maximum fits a few individuals more closely, which makes the allele frequencies more overconfident for the held-out genotypes (the effective sample size, below).
- In this data set the choice of K is the same either way, because the CV minimum (K = 5) sits at a K that converges easily. More data sets are in [CV.md](CV.md).

## Issue 2: masking makes the fold fits worse

Each fold is fitted without its masked genotypes (20 % of the data with 5 folds), so the fold fits are worse than the full fit, and more so at high K. More folds reduce this loss, but CV still picks K = 4.

### Number of folds: 5 to 100

More folds lower the CV error, most at high K, but raw CV still picks K = 4 at every fold count. Going from 5 to 100 folds lowers K = 4 by 0.022 and K = 7 by 0.080. Beyond 50 folds the values barely change.

![ADMIXTURE CV error (raw P) by K for 5, 10, 20, 50 and 100 folds, random-start folds](cv_choosing_K/cv_by_folds.png)

admixer `--cv=V --conv 5 -m 50`, seed 1 (the global maximum at every K ≤ 7), 5–50 random starts per fold, one fold split (`--cv-seed=1`). Every fold converged for K ≤ 7 at every fold count.

| K | 5 folds (20% masked) | 10 folds (10%) | 20 folds (5%) | 50 folds (2%) | 100 folds (1%) |
|---|---|---|---|---|---|
| 2 | 0.712 | 0.709 | 0.708 | 0.708 | 0.707 |
| 3 | 0.676 | 0.668 | 0.665 | 0.662 | 0.662 |
| 4 | **0.676** | **0.663** | **0.658** | **0.654** | **0.654** |
| 5 | 0.701 | 0.674 | 0.666 | 0.662 | 0.661 |
| 6 | 0.761 | 0.727 | 0.711 | 0.699 | 0.696 |
| 7 | 0.790 | 0.741 | 0.723 | 0.713 | 0.710 |
| 8 | 0.870 (3 of 5 folds converged) | 0.833 (5 of 10) | 0.811 (10 of 20) | 0.800† | 0.799† |

† warm-start folds from the pseudo-count runs; the random-start runs at these settings were stopped (100 folds) or had not finished (50 folds).

The gap between K = 4 and K = 5 shrinks from 0.025 to 0.007, so with many folds the CV curve is nearly flat from K = 3 to 5. K = 7 stays 0.056 above the minimum. The cost per fold also grows with V: 100-fold CV at K = 8 with random starts would take about 6 hours on 2 threads.

## Issue 3 (main reason): small effective sample size

At high K each component is fitted on a few individuals, so the fitted allele frequencies P are overfitted. A few masked genotypes at the 10⁻⁵ bound dominate the CV error. Shrinking P shows the overfitting directly, and adding SNPs does not remove it.

### Why CV penalises K = 7: overconfident allele frequencies

The rise in CV error above K = 4 comes almost entirely from a small set of masked entries whose predicted allele frequency h = Σ_k q_ik·p_jk is within 0.001 of 0 or 1. On all other entries the error keeps falling up to K = 6–7.

With 7 localities of about 10 individuals, components at K ≥ 5 are each fitted on a few individuals. Their P estimates hit the bound (1e−5) at any SNP where the training individuals happen to carry no copy of an allele. A masked genotype that carries it then costs a very large deviance. The share of such extreme predictions grows with K, and so does their cost.

| K | CV error | masked entries with min(h, 1−h) < 0.001 | their contribution to CV error | contribution of all other entries |
|---|---|---|---|---|
| 2 | 0.712 | 1.0% | 0.002 | 0.710 |
| 3 | 0.677 | 3.1% | 0.019 | 0.658 |
| 4 | 0.676 | 5.0% | 0.035 | 0.640 |
| 5 | 0.701 | 7.2% | 0.081 | 0.620 |
| 6 | 0.770 | 9.7% | 0.170 | 0.600 |
| 7 | 0.790 | 11.4% | 0.192 | 0.598 |
| 8 | 0.888 | 13.0% | 0.296 | 0.592 |
| 10 | 1.064 | 16.0% | 0.485 | 0.579 |

admixer 5-fold CV, `--conv 3` full fit (seed 1, global maximum for K ≤ 7), warm-start folds. Contributions sum to the CV error (entries with h within 0.001–0.01 of the bounds add ≤ 0.002).

So the CV minimum at K = 3–4 is a property of the deviance score on small groups, not of the fits. The fix tested here is to shrink P towards 0.5 before predicting (sections below). Their cost shrinks as fewer genotypes are masked per fold (more folds) and as the pseudo-count grows.

### Pseudo-count: the fitted P are overfitted

**Shrinking P lowers the CV error at every K, and by far the most at high K. This shows that the fitted P are severely overfitted.** With 5 folds the CV error drops from 0.676 to 0.646 at K = 4 and from 0.790 to 0.635 at K = 7; with 100 folds from 0.654 to 0.639 at K = 4 and from 0.710 to 0.622 at K = 7. A prediction that improves when the estimated allele frequencies are pulled away from their fitted values is overfitted: the P estimated from the training genotypes are too extreme for genotypes the fit has not seen. Only P is shrunk; Q is used exactly as fitted. So it is P that is overfitted, not Q. This is expected: each individual's Q is estimated from about 30,000 unmasked genotypes (37,567 SNPs, 20 % masked), whereas a component's allele frequency at a SNP rests on as few as 5 training allele copies (C-Luangwa). The overfitting grows with K because each component is fitted on fewer individuals. Raw CV therefore penalises high K for overfitting P, not for adding a component the data do not support. This is the main reason standard CV misses K = 7.

![ADMIXTURE CV (raw P) and CV with P shrunk by a pseudo-count of 1, by K, for 5 and 100 folds. The shaded gap is the overfitting.](cv_choosing_K/cv_overfit.png)

#### How a pseudo-count of 1 works

**What a pseudo-count of 1 means.** In p′ = (n_k·p + a)/(n_k + 2a), n_k is the number of training allele copies assigned to component k (2·Σᵢ q_ik, times (V−1)/V for the share of genotypes left in the training set). n_k·p is then the count of the counted allele in component k. With a = 1 the numerator gains one copy of that allele and the denominator two copies. That is exactly one extra individual per component, with Q fixed at 100 % in that component, who is heterozygous at every site. It is also the EM update for P with Q held fixed when that individual is added. As a prior it is Beta(1, 1), uniform on each allele frequency; a = 0.5 (Jeffreys) is half such a heterozygote.

![How a pseudo-count of 1 works. A: one SNP in C-Luangwa where no training copy carries allele A; adding one unadmixed heterozygote moves p from the 1e-5 bound to 0.14. B: the frequency used for an unseen allele against the number of training allele copies in the component. C: deviance of a masked genotype with raw and shrunk P.](cv_choosing_K/pseudo_demo.png)

The figure follows one SNP in C-Luangwa (3 individuals, about 5.2 training allele copies) where none of the training copies carry allele A, and one individual's masked genotype is a heterozygote. The fit puts that component's frequency of A at the 10⁻⁵ bound, so the masked heterozygote is predicted with probability 0.00002 and costs 10.1 deviance units. Adding one unadmixed heterozygote gives p′ = 1/7.2 = 0.14, the probability of the heterozygote becomes 0.24, and its deviance drops to 0.74. The price is small: a masked homozygote for the common allele, which raw P predicts perfectly, now costs 0.30 instead of 0. In W-Serengeti (28 individuals, 45 training copies) the same added heterozygote only moves the frequency to 0.02: the heterozygote still costs 2.5, and the common homozygote 0.04. A few such SNPs in small components dominate the raw CV error, which is why shrinking helps most at the K where small localities get their own component.

The extra individual is added only when predicting the masked genotypes; the fit itself is not redone, so the other individuals' Q and P do not adjust to it. Its weight depends on the cluster size. For C-Luangwa (3 individuals, about 5 training allele copies) one heterozygote moves the allele frequencies a lot. For W-Serengeti (28 individuals) it barely matters. That is why shrinkage helps most at the K where small localities get their own component.

#### Choosing the pseudo-count

With a pseudo-count a = 0.5–2, CV picks K = 6 at every fold count, and K = 7 is within 0.001–0.004 of it. Without shrinkage it picks K = 4; with too little (a ≤ 0.1) or too much (a = 10) it picks K = 4–5.

![CV error by K for pseudo-counts 0.01 to 10 at each fold count, with ADMIXTURE CV (no shrinkage) as the dashed line, and the K with the lowest CV error](cv_choosing_K/cv_pseudo.png)

admixer `--conv 5 -m 50` full fit, seed 1, warm-start folds, fold split `--cv-seed=1`. P is shrunk only when scoring the masked entries: p′ = (n_k·p + a)/(n_k + 2a).

| Pseudo-count a | 5 folds | 10 folds | 20 folds | 50 folds | 100 folds |
|---|---|---|---|---|---|
| ADMIXTURE CV | 4 | 4 | 4 | 4 | 4 |
| 0.01 | 4 | 4 | 5 | 5 | 5 |
| 0.05 | 4 | 5 | 5 | 5 | 5 |
| 0.1 | 5 | 5 | 5 | 5 | 5 |
| 0.25 | 5 | 5 | 6 | 6 | 6 |
| 0.5 | 6 | 6 | 6 | 6 | 6 |
| 1 | 6 | 6 | 6 | 6 | 6 |
| 2 | 6 | 6 | 6 | 6 | 6 |
| 5 | 5 | 5 | 5 | 6 | 6 |
| 10 | 5 | 5 | 5 | 5 | 5 |

K with the lowest CV error for each pseudo-count and fold count.

**The best pseudo-count is a = 1** (a Beta(1, 1) prior): it gives the lowest CV error at K = 5–7 for every fold count (a = 2 is within 0.001). At 100 folds it scores K = 5 / 6 / 7 at 0.6258 / 0.6209 / 0.6221; at 5 folds, 0.6350 / 0.6322 / 0.6350. So K = 6 and 7 are nearly tied and both clearly beat K = 3–4 (0.639–0.660), in line with evalAdmix's support for K = 7.

With a pseudo-count of 1, every fold count from 5 to 100 picks K = 6, with K = 7 only 0.0012 (100 folds) to 0.0028 (5 folds) above it. More folds still lower the CV error (by 0.009 at K = 5 and 0.013 at K = 7 from 5 to 100 folds), but with P shrunk the choice of K no longer depends on the fold count.

Large a pulls every P towards 0.5 and penalises all K; this is why a = 10 moves the minimum back down.

### Number of SNPs: more sites do not fix CV

More SNPs do not change the K that CV picks. From 10,000 to 990,980 SNPs, ADMIXTURE CV picks K = 3 every time, never K = 7. With a pseudo-count of 1 it picks K = 5 or K = 6 at every size. The overfitting of P comes from the few individuals in each component, not from too few sites, so adding sites does not remove it.

**Data.** The same N = 73 individuals. The 990,980 called SNPs of Liu et al. (2024), not LD-pruned, and a random 500,000 of them. A set LD-pruned at r² 0.2 (185,861 SNPs), and random subsets of it of 10,000, 25,000, 50,000 and 100,000 SNPs (`plink2 --thin-count`, seed 1). The rest of the report uses a set of 37,567 SNPs that was pruned more strictly with PCAone.

**Runs.** For each set and K = 2–10: `admixer --conv 5 -m 20` for the full fit, then 5 warm-start folds on the same fold split (`--cv-seed=1`). CV error is scored with raw P (ADMIXTURE CV) and with P shrunk by a pseudo-count of 1.

![CV error by K for 10,000 to 990,980 SNPs](cv_choosing_K/cv_sites.png)

*Left: ADMIXTURE CV (raw P); right: P shrunk by a pseudo-count of 1. Blue lines: the r² 0.2 pruned set and its subsets; orange lines: the not-LD-pruned set and its 500,000-SNP subset. Open circle: minimum; triangle: full fit not converged within 20 starts.*

| SNPs (M) | SNP set | K picked, ADMIXTURE CV | K picked, pseudo-count 1 | ADMIXTURE CV at K = 3 | ADMIXTURE CV at K = 7 |
|---|---|---|---|---|---|
| 10,000 | subset of r² 0.2 set | 3 | 6 | 0.589 | 0.704 |
| 25,000 | subset of r² 0.2 set | 3 | 5 | 0.588 | 0.702 |
| 50,000 | subset of r² 0.2 set | 3 | 6 | 0.588 | 0.701 |
| 100,000 | subset of r² 0.2 set | 3 | 6 | 0.587 | 0.701 |
| 185,861 | r² 0.2 pruned | 3 | 6 | 0.587 | 0.700 |
| 500,000 | subset, not LD-pruned | 3 | 5 (K = 6 within 0.001) | 0.535 | 0.629 |
| 990,980 | not LD-pruned | 3 | 5 (K = 6 within 0.001) | 0.535 | 0.629 |

- **The curves for each SNP set lie almost on top of each other.** From 10,000 to 185,861 SNPs, the CV error at each converged K changes by about 0.002. The 500,000 and 990,980 curves cannot be told apart.
- **Why more sites do not help.** CV error is an average per masked genotype. A component fitted on 3–10 individuals gives overconfident allele frequencies at a similar share of SNPs whatever M is, so the average stays the same. Only more individuals per component, or shrinking P, removes the overfitting.
- **The not-LD-pruned sets have lower CV error overall,** probably because of LD and a different spread of allele frequencies. The shape of the curve and the K picked are the same.
- **ADMIXTURE CV picks K = 3 here and K = 4 on the 37,567-SNP set.** K = 3 and K = 4 are close in both.
- **Convergence.** With at most 20 starts, the full fit did not converge at K ≥ 8 in any set, and at K = 6 in four of the r² 0.2 sets (triangles). This does not change the conclusion: the minimum is at K ≤ 6 in every set.

## evalAdmix: choosing the most useful K

There is no true K. The admixture model is a simplification of the population history, and each K is a different summary of the data. The question is not which K is true but which is useful. A practical answer is the smallest K whose fit leaves no structure unexplained.

The admixture proportions (see above) already show that K = 7 clusters every individual with its own locality. evalAdmix checks whether that K leaves anything unexplained. It correlates the residuals (observed genotype minus the genotype predicted from Q and P) between every pair of individuals. If the model fits, the residuals are uncorrelated. Structure the model misses shows up as positive correlation within a group, and negative correlation between groups that share a component they should not. admixer writes these correlations by default (`NAME.K.corres.txt`, 0.1 s here), so this costs nothing beyond the fits.

For each K we averaged the residual correlations within each locality and between each pair of localities, and took the largest absolute mean:

![Largest absolute mean residual correlation within a locality (blue) and between two localities (grey) for K = 2–10. K = 8–10 (shaded) did not converge.](cv_choosing_K/evaladmix_summary.png)

![evalAdmix correlation of residuals for K = 2–10, drawn with evalAdmix's plotCorRes (visFuns.R). Upper triangle: correlation between each pair of individuals. Lower triangle: mean correlation for each pair of localities. Colour scale −0.1 to 0.1.](cv_choosing_K/evaladmix_corres_K2-10.png)

The figure is drawn with evalAdmix's own plotCorRes. The lower triangle shows the locality means that the table summarises. At K = 7 every locality block is neutral, and K = 8–10 look the same.

| K | largest within a locality | largest between two localities | mean \|r\| | fit |
|---|---|---|---|---|
| 2 | 0.496 (C-Luangwa) | 0.234 | 0.072 | converged |
| 3 | 0.355 (C-Luangwa) | 0.145 | 0.028 | converged |
| 4 | 0.355 (C-Luangwa) | 0.146 | 0.015 | converged |
| 5 | 0.357 (C-Luangwa) | 0.104 | 0.010 | converged |
| 6 | 0.056 (E-Amboseli) | 0.039 | 0.008 | converged |
| **7** | **0.003** | **0.001** | **0.005** | converged |
| 8 | 0.003 | 0.001 | 0.005 | not converged |
| 9 | 0.003 | 0.001 | 0.005 | not converged |
| 10 | 0.003 | 0.001 | 0.005 | not converged |

admixer --conv 5 -m 50 -s 1 on the full data (N = 73, M = 37,567). K = 2–7 converged to the global maxima (K = 6: −2,938,954.71; K = 7: −2,906,767.50); K = 8–10 are the best of 50 starts. Localities have 3 (C-Luangwa) to 28 (W-Serengeti) individuals.

- **K = 2–5** leave whole localities unexplained: C-Luangwa (0.36) until K = 6, B-Ethosha (0.28) and N-Selous (0.20) at K = 3–4, E-Monduli and E-Nairobi at K = 3.
- **K = 6** leaves E-Amboseli (0.056), with negative correlation to E-Nairobi: the two share a component.
- **K = 7** leaves no locality-level structure; every block mean is ≤ 0.003.
- **K = 8–10** do not change the residuals at all, and their fits do not converge.

So K = 7 is the most useful K here: the smallest K that explains the population structure, with nothing gained beyond it. This is read off one plot, needs no CV folds, and does not depend on how well small groups predict masked genotypes. A few single pairs of individuals (in B-Ethosha, N-Selous and E-Nairobi) keep higher correlations at every K ≥ 6. They are pairs, not localities, and more components do not remove them.

## Conclusions and next steps

**Choose K with evalAdmix, not CV.** There is no true K to find. Pick the smallest K whose converged fit leaves no structure in the evalAdmix residuals: K = 7 here. If CV is reported as well, it needs the fixes below.

All three reasons have to be handled. The fits must be converged, the fold fits must not lose too much data, and the score must not reward overconfident P from small groups. A converged full fit followed by warm-start folds is enough for the first. Multi-start folds are much more expensive and gave the same CV error here at K ≤ 7. The second needs more folds, so that each fold fit loses less data. The third, the main one, needs a change to how CV scores predictions.

- **Score with shrunk P.** Report CV error with a pseudo-count of 1 (Beta(1, 1)) as the main number, and the raw deviance beside it for comparison with ADMIXTURE.
- **Use 10–20 folds.** They remove most of the masking effect; 50–100 add little and cost far more.
- **Converge the full fit, then warm-start folds.** Random starts inside folds cost 5–50× more and changed no conclusion here.
- **Not yet tested:** other data sets (larger groups, real data such as 1000 Genomes chr20), and whether a = 1 holds when group sizes differ.

**Code and files.** admixer test build 0.2.13-cv, branch `cv` in `admixer_cv` (`src/cv.hpp`; options `--cv[=V]`, `--cv-mode=warm|multi|both`, `--cv-seed`). The pseudo-count scoring and sweep are in the same file. Runs and plots are in `cv_test/`: `c5/` (`--conv 5`), `cvV/` (fold counts), `sweep/` (pseudo-counts), `adm_seeds/` (ADMIXTURE), with `cv_by_K.png`, `cv_by_folds.png` and `cv_pseudo.png`.
