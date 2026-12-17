# Protocol 72: low-variance planted directions and a sham-label control (fixed 16 Dec 2026, after independent review next_experiments_20261216, before any outcome)

Development participants only (153); the 40 reserved participants are not loaded. No amplitude, seed, direction rule, arm or margin is added after an outcome. Frozen P54 code and the P70 fold runner are imported unchanged.

## R1. What the real-data interval excludes (no new fit)
CCEA - C2 on MDPE (P54): -0.2 [-0.6, +0.3]. The paper states that the upper limit is below the +1.0-point target, so a gain of that size is excluded under this evaluation. No equivalence claim and no symmetric margin (no rationale for tolerating a loss of 1 point).

## A. Six planted directions (P72-A)
- Same planting as P70 at a = 0.35 only (inherited from P70): each answer gets a * s * (y - 9/21) along u, s the pooled within-participant SD of the projection on u; each participant's signal sums to zero.
- u: a seeded (PCG64) Gaussian vector projected on the bottom quarter (rounded up) of the non-null eigenmodes (eigenvalue > 1e-10 times the largest) of the between-participant scatter of the column-standardised block, normalised. Label-free, built from all development rows as in P70.
- Cells in fixed order, one block each: audio seeds 701, 702; video seeds 703, 704; text (T_b) seeds 705, 706.
- Arms as P70: C2, CCEA, STACK, CCEA-noW, REF (REF = person-centred projection on u, C = 0.1, on the cross-fitted C2 offset). G = W(REF) - W(C2); D = W(CCEA) - W(C2); H = D - G/2.
- REF's projection is computed from the planted matrix itself (imputation and standardisation of the original block), so a missing entry carries no signal. Added after the engineering review, before any outcome; the runner enforces start order, exclusive outputs and the cutoff.
- Check at every cell: person means of the signal vanish; observed-entry person-mean shift in column SDs is recorded; missing entries stay missing.
- P72 starts by verifying that the P70 a = 0 file reproduces C2 .620793 and CCEA .619130.
- Rule: a cell qualifies if G lies in [.01, .03] and its pointwise 95% lower bound is above zero. One simultaneous 95% band (maximum absolute deviation over all contrasts D and H of the finished cells) as in P70. A qualifying cell passes if simultaneous lower bounds give D > 0 and H >= 0. "Recovery across all six prescribed plants" only if all six qualify and pass. Otherwise report the counts and every cell; an unqualified cell means the reference advantage was not established there. All absolute W (C2 included) are reported.
- Deviation from the draft: the direction is built once from all development rows (as in P70), not separately in each outer training fold. Reason: label-free, identical features in every nested fit, one direction per cell.

## B. Sham-label negative control (P72-B)
- Real features, participants, durations and folds; labels replaced by sham labels: nine positives drawn uniformly among each participant's 21 answers (PCG64 seeds 7201 to 7230, in order). Evaluation pairs are rebuilt from the sham labels; the full C2 and CCEA pipelines are refitted including specialists, cross-fitting and inner selection.
- Same 2,000-draw participant bootstrap, seed 20261206. A run is positive if the lower endpoint of the 95% paired interval of CCEA - C2 is above zero. K = number of positive runs. Excess positives are flagged only if all 30 runs finish and K >= 3 (exact binomial P(K >= 3 | 30, .025) = .038). Crossings of the +1.0 gate are reported separately.
- Runs go in seed order and stop at a wall-clock cutoff, 19 Dec 2026 12:00 (Beijing time). If fewer than 30 finish the family is reported as incomplete with K/m and the exact one-sided 95% bound (K = 0: 1 - .05^(1/m)), without the flag rule.
- Limits: checks gross inflation under a global no-signal generator; cannot certify nominal size.

## Not run (decided now)
Another amplitude, seed, encoder, layer, residual architecture, margin or the 40 sealed participants.

## Reading the outcome
Results are added to the paper as sensitivity and error-rate checks of the residual test. None can change the real-data result or satisfy the +1.0 gate.
