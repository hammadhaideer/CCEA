# P72 deviation 2: resume the shuffled-label control with the solver fallback (written 18 Dec 2026, before any further run)

* Deviation 1 (17 Dec 2026) decided not to resume the shuffled-label control after the lane stopped at seed 7203 with "E10 logistic regression failed to converge", and to report it as 2 of 30, incomplete.
* Reason for this change: the failure is a solver check, not an outcome. The fallback of deviation 1 refitted one cell with one fallback fit and reproduced the unchanged fits to 6.7e-8. There is enough time before the pre-registered cutoff (19 Dec 2026 12:00 Beijing) if the runs go in parallel on the 48-CPU server.
* Known when this was written: sham runs 7201 and 7202 finished. Neither interval lower bound was above zero (K = 0 of 2). No result of seeds 7203 to 7230 exists. The decision does not depend on any of them.
* Change: runs 7203 to 7230 are started with `tools/p72_cell2_fallback.py` wrapping the unchanged `p72_directions_null.py` (mode `sham`), started in seed order, several at once. A fit that fails the torch gradient check is refitted by the existing scikit-learn solver of `e10_text_acoustic.py` (same objective and C; it raises if it does not converge). The number of fallback fits per run is reported.
* Unchanged: sham labels, seeds, folds, features, 2,000-draw bootstrap with seed 20261206, the positive-run rule, the cutoff and the exact one-sided bound if fewer than 30 finish. A run that raises an error again counts as not completed. The K >= 3 flag rule applies only if all 30 runs finish.
* Not changed: seeds 7201 and 7202 (already finished with the unchanged solver) are kept as they are.
* The result is added to the paper as an error-rate check of the residual test. It cannot change the real-data result or the +1.0 gate.

## Status (18 Dec 2026)
Not executed: no GPU instance was available. The shuffled-label control stays at 2 of 30 runs and is reported as incomplete, as decided in deviation 1. No run of seeds 7203 to 7230 was started under this deviation.

## Status (18 Dec 2026, 03:26 Beijing): started on a second server
* Runs 7203 to 7230 were started on the lab server `hammad` (64 cores, shared), in a private folder (mode 0700), with `tools/p72_cell2_fallback.py` wrapping the unchanged `p72_directions_null.py` (mode `sham`). Inputs are byte-identical copies of the files used on the first server (archive checksum fbf834d4cd97d6b6 checked after copying); the same package versions were installed (numpy 1.26.4, scipy 1.15.3, scikit-learn 1.7.2, torch 2.1.2, CPU).
* 15 runs at a time, each on one core: seeds 7203 to 7217 first, then 7218 to 7230 as runs finish; seeds are started in order. The empty start marker `sham7202.lock` was created in the new output folder (the original 7202 run is in the first server's results); its result files are copied across before the analysis step.
* No sham seed, fold, label permutation, bootstrap setting, positive-run rule or cutoff changed. A run that raises an error counts as not completed.

## Outcome (19 Dec 2026, 09:55 Beijing, before the 12:00 cutoff)
* 22 of the 28 runs finished. Seeds 7219, 7222, 7224, 7227, 7229 and 7230 stopped at the start-order check before any fit, because the launch script queued them before the preceding seed had started. They were not rerun: a run takes several hours and could not finish by the cutoff. They count as not completed.
* The frozen analysis requires the finished runs to be the first seeds in order, so it was run on 7201 to 7218: m = 18, K = 2 (seeds 7213 and 7216), gate crossings 0, exact one-sided 95% upper bound 0.31. Seeds 7220, 7221, 7223, 7225, 7226 and 7228 also finished; none was positive. These six are reported separately and are outside the planned analysis.
* The copy of the inputs on the second server was deleted after the results were saved.
* Saved aggregates: `results_P72_sham_20261219/`.
