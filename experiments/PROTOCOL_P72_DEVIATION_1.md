# P72 deviation 1: solver fallback for cell 2 (written 17 Dec 2026, before the re-run)

* Cell 2 (video, seed 703) stopped in outer fold 1: one logistic fit failed the torch solver's gradient check (1e-5). It produced no result.
* Known when this was written: cells 0, 1, 3, 4 and 5 had finished (their point estimates were in the run log); shuffled-label runs 7201 and 7202 had finished. No cell 2 outcome existed.
* Re-run: same direction, amplitude, seed, folds and code (`tools/p72_cell2_fallback.py` wraps the unchanged runner). Only a fit that fails the check is refitted with the existing scikit-learn solver of `e10_text_acoustic.py` (same objective and C, which raises if it does not converge). The number of such fits is reported.
* If the re-run fails, cell 2 counts as not passing.
* Shuffled-label control: the lane stopped at seed 7203 with the same failure. It is not resumed. It is reported as incomplete (2 of 30) and the K >= 3 flag rule is not applied.
