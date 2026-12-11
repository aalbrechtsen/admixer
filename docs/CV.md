# CV error from global vs ADMIXTURE-like fits

Does it matter for choosing K whether the CV error is computed from the global maximum or from a single random start, which is what ADMIXTURE does and what often does not reach the global maximum? This file collects the tests. The full argument is in [cv_choosing_K.md](cv_choosing_K.md).

## Setup

All runs use the admixer CV test build (branch `cv`, `src/cv.hpp`) with 5-fold CV and `--cv-seed=1`, so every run of a data set uses the same fold split. The only difference between runs is the full-data fit the folds start from (warm-start folds, as in ADMIXTURE):

- **Single random start**: admixer's default start, equivalent to `--svd 0` and to ADMIXTURE. 10 seeds (reindeer) or 5 seeds (1000 Genomes).
- **Global fit**: `--search` (split-merge search) for reindeer; `--conv 3 -m 15 --cv-mode=warm` for 1000 Genomes.

"At best fit" counts the single starts within 1 log-likelihood unit of the best fit found for that K. CV error is the mean binomial deviance of the masked genotypes, without shrinking P.

## Reindeer subset: N = 96, M = 107,002

12 localities of 2–19 individuals, K = 2–12.

![Left: CV error by K for 10 single random starts and the --search fit. Right: for K = 9–12, CV error against how far each fit's log likelihood is below the best found.](cv_choosing_K/globalmax_cv.png)

| K | `--search` | single starts, median (range) | single starts at best fit |
|---|---|---|---|
| 2 | 0.4622 | 0.4622 (0.4622–0.4622) | 10/10 |
| 3 | 0.4204 | 0.4268 (0.4204–0.4298) | 4/10 |
| 4 | 0.3870 | 0.3870 (0.3870–0.4152) | 8/10 |
| 5 | **0.3722** | 0.3722 (0.3722–0.3722) | 10/10 |
| 6 | 0.3828 | 0.3828 (0.3828–0.3828) | 10/10 |
| 7 | 0.4057 | 0.4057 (0.3912–0.4057) | 9/10 |
| 8 | 0.4144 | 0.4144 (0.4144–0.4144) | 4/10 |
| 9 | 0.4661 | 0.4661 (0.4299–0.4676) | 7/10 |
| 10 | 0.5139 | 0.4948 (0.4870–0.5260) | 2/10 |
| 11 | 0.5664 | 0.5449 (0.5157–0.5526) | 0/10 |
| 12 | 0.6472 | 0.5784 (0.5586–0.6058) | 0/10 |

- All 11 runs pick K = 5, with and without shrinking P (pseudo-counts 0.1–1).
- At K ≥ 10 the global fit scores a **higher** CV error than most single starts. At K = 12 it is 0.647 against 0.559–0.606 for starts 20,000–64,000 log-likelihood units below it. A better fit of the full data fits a few individuals more closely and predicts held-out genotypes worse.
- At low K (K = 3) the global fit scores lower, as expected.

## 1000 Genomes chr20: N = 2,590, M = 157,318

26 populations of about 100 individuals, K = 4–14.

| K | `--conv 3` | single starts, median (range) | single starts at best fit |
|---|---|---|---|
| 4 | 0.4833 | 0.4833 (0.4833–0.4833) | 5/5 |
| 5 | 0.4787 | 0.4787 (0.4787–0.4787) | 5/5 |
| 6 | 0.4768 | 0.4768 (0.4768–0.4768) | 3/5 |
| 7 | 0.4753 | 0.4756 (0.4753–0.4757) | 2/5 |
| 8 | 0.4742 | 0.4743 (0.4742–0.4748) | 0/5 |
| 9 | 0.4731 | 0.4731 (0.4731–0.4735) | 2/5 |
| 10 | 0.4723 | 0.4723 (0.4723–0.4724) | 1/5 |
| 11 | 0.4717 | 0.4717 (0.4717–0.4718) | 1/5 |
| 12 | 0.4712 | 0.4713 (0.4711–0.4713) | 0/5 |
| 13 | 0.4704 | 0.4706 (0.4704–0.4707) | 1/5 |
| 14 | **0.4699** | 0.4702 (0.4700–0.4702) | 0/5 |

- CV error keeps falling to K = 14; every run picks K = 14. With groups this large there is no CV minimum in range.
- From K = 8 at most 2 of 5 single starts reach the best fit, but that costs only 0.0001–0.0005 in CV error, less than the 0.0005–0.001 drop from one more K.

## 1000 Genomes chr20, 15 per population: N = 323, M = 157,318

26 populations of 9–15 individuals (15 sampled per population; 323 of them are in the chr20 set), K = 4–14.

| K | `--conv 3` | single starts, median (range) | single starts at best fit |
|---|---|---|---|
| 4 | 0.4885 | 0.4885 (0.4885–0.4885) | 5/5 |
| 5 | **0.4880** | 0.4880 (0.4880–0.4894) | 4/5 |
| 6 | 0.4884 | 0.4884 (0.4884–0.4892) | 3/5 |
| 7 | 0.4897 | 0.4897 (0.4897–0.4906) | 3/5 |
| 8 | 0.4915 | 0.4919 (0.4919–0.4923) | 0/5 |
| 9 | 0.4942 | 0.4937 (0.4936–0.4950) | 1/5 |
| 10 | 0.4971 | 0.4978 (0.4958–0.4982) | 0/5 |
| 11 | 0.5000 | 0.5001 (0.4994–0.5007) | 0/5 |
| 12 | 0.5023 | 0.5028 (0.5018–0.5032) | 0/5 |
| 13 | 0.5056 | 0.5062 (0.5057–0.5074) | 0/5 |
| 14 | 0.5096 | 0.5111 (0.5110–0.5134) | 1/5 |

- The global fit and 4 of 5 single starts pick K = 5. Seed 4 lands on a local optimum at K = 5 (CV 0.4894) and picks K = 4: the only case in these tests where a single start picks a different K.
- With shrinking P (pseudo-count 0.1–1) the global fit picks K = 6; single starts pick K = 5–7.
- Here the global fit usually scores slightly lower CV error at high K, the opposite of the reindeer data.

## Conclusion

In these data sets non-convergence rarely changes the K that CV picks. It adds noise of about 0.001 to the CV error, and changes the pick only where the CV curve is flat near its minimum (1000 Genomes subset, K = 4–6). Where groups are very small (reindeer, 2–19 per locality) the global maximum gives a **higher** CV error than local optima at high K, so converging the fits does not rescue CV there. This supports choosing K with evalAdmix instead ([cv_choosing_K.md](cv_choosing_K.md)).

Scripts: `cv_test/summarise_cv.py` (tables) and `cv_test/plot_globalmax_cv.py` (figure), outside this repository.
