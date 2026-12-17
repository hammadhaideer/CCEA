# Protocol 70: sensitivity of the CCEA residual test (fixed 15 Dec 2026, after independent review p70_protocol_review, before any outcome)

Written before any P70 outcome. Development participants only (153); the 40 reserved participants are not loaded.

## Question
How small an available within-person gain over the joint estimator (C2) does CCEA detect at the real feature dimension?

## Planting (semi-synthetic)
Real features, participants, folds and labels of P54. Only the audio block is changed.
- u: leading eigenvector of the between-participant scatter of the column-standardised audio block (label-free, all development rows).
- s: pooled within-participant SD of the projection on u.
- Each answer gets a * s * (y - 9/21) added along u (mapped back to raw column units), a >= 0. Each participant's mean is unchanged.

Check at every amplitude: each participant's mean projection is unchanged to numerical tolerance. All arms see the same planted audio; every fit and selection is redone at each amplitude.

## Arms
- C2: frozen joint estimator. CCEA: frozen P54 selection and grids. STACK and CCEA without the within-person group (noW): frozen P54 definitions, for attribution.
- REF (known direction): the person-centred projection on u, scaled by its fitting-row SD, as one feature with fixed C = 0.1 and a free intercept, on the cross-fitted C2 score as offset. G = W(REF) - W(C2) is what this reference achieves; it is not a ceiling.

## Runs
a in {0, 0.15, 0.25, 0.35, 0.5}, all arms at every amplitude; no selection, interpolation or added amplitude. a = 0 runs first and must reproduce C2 = .620793 and CCEA = .619130 to six decimals, otherwise stop.

## Pass rule
Metric as P54 (duration-matched W); 2,000 participant draws, seed 20261206, paired across arms and amplitudes. D = W(CCEA) - W(C2), H = D - G/2. Simultaneous 95% lower bounds over the four positive amplitudes for D and H (max absolute bootstrap deviation).
An amplitude qualifies if its G point estimate lies in [.01, .03] and G has a pointwise 95% lower bound > 0.
PASS: a qualifying amplitude has simultaneous lower bounds D > 0 and H >= 0. If none qualifies: "target gain not produced". If one qualifies but misses the rule: "recovery not demonstrated". All amplitudes are reported.

## Reading the outcome
PASS: recovery is documented at the reported amplitude, for this linear audio plant on these development folds; report G, D and D/G. Attribution to the within-person group needs CCEA - noW and CCEA - STACK.
Otherwise: sensitivity to gains of 1 to 3 points stays unresolved; the paper says so and weakens its conclusion.
Limits: one direction, one block, a linear effect on a high between-person direction, the case CCEA was designed for. No real-data result changes.

## Review points not adopted
- Recompute u and s inside each fit split: rejected. The plant is the data-generating process; per-split planting would give one answer different features in nested fits. No estimator except REF receives u, and u uses no labels.
- Require the whole G band inside [.01, .03]: replaced by the point-and-lower-bound rule, because no amplitude is selected and a .02 window is narrower than the likely simultaneous band.
