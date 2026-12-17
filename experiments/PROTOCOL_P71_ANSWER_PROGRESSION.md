# Protocol 71: answer-progression text contrast (fixed 2026-12-15, before any score)

Status: exploratory extension on the 153 development participants, after earlier extensions failed. Reported whatever its sign and counted with them.

Source: proposal in the independent code audit of 2026-12-14. Deviation, decided before outcomes: the released Baichuan member is one pooled vector per answer, so token states come from a local model.

## Input (label-free)
Transcript only (MDPE, processed on AutoDL). Qwen2.5-7B-Instruct, hidden state after decoder layer 20, no prompt, at most 1024 tokens. With L tokens: mean of the last floor(L/2) states minus mean of the first floor(L/2); zero if L < 2.

## Model
Inside every fitting partition: centre on the fitting rows, 32 unwhitened principal components from the fitting rows, appended to the T_b block before the existing standardisation. Everything else is the frozen P54 code (same folds, grids, selection). One run. No other layer, model, split point, dimension or second attempt.

Arms: C2+K (joint only), CCEA+K. References: frozen C2 and CCEA (P70 amplitude-0 draws, which must reproduce 0.620793 and 0.619130). Metric W, 2,000 participant-cluster draws, seed 20261206.

## Rule
* GATE: CCEA+K minus frozen C2 >= +0.010 and paired two-sided 95% lower bound > 0.
* ATTRIBUTION to CCEA: CCEA+K minus C2+K, lower bound > 0.
* Gate passed without attribution: report an input gain only.
* Gate failed: stop.
* The 40 sealed participants are not opened by this protocol. A pass requires the research lead's approval for one confirmatory evaluation.
