# Protocol 73: nuisance-only control (fixed 19 Dec 2026, before any outcome)
* Question: does the joint estimator (JE, text+voice+face+nuisance) add within-person ranking beyond the nuisance variables alone (log duration, character length, order splines, question one-hot)?
* Arm N: the frozen `e10_text_acoustic.fit_arm_fold` with block N only; same outer folds, inner folds, C grid, matching pairs and metric W as the main results. JE is not refitted: its draws are the saved P70 a = 0 draws (same 2,000-draw participant bootstrap, seed 20261206).
* One primary contrast: JE minus N. JE is reported as adding evidence beyond the tested nuisance variables only if the lower bound of the paired 95% interval is above zero. CCEA minus N is reported alongside, descriptively.
* One run; development participants only; aggregates only; whatever the result, it is reported.
* Amendment before any outcome (19 Dec): one torch fit failed the convergence check; the whole arm N is fitted with the project's validated scikit-learn solver (same objective and C grid, E10_SOLVER=sklearn).
