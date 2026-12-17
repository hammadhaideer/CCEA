"""P72 cell 2 re-run (PROTOCOL_P72_DEVIATION_1.md).

Runs the unchanged P72 runner. Only a logistic fit that fails the torch convergence
check is refitted with the project's existing scikit-learn solver (same objective,
same C; it raises too if it does not converge). Every other fit is unchanged.
"""
import sys

import e10_text_acoustic as e10
import p72_directions_null as R

torch_fit = e10._fit_logits_torch


def fit(x_train, y_train, x_test, c):
    try:
        return torch_fit(x_train, y_train, x_test, c)
    except ValueError:
        print(f"FALLBACK sklearn c={c} shape={x_train.shape}", flush=True)
        saved, e10.SOLVER = e10.SOLVER, "sklearn"
        try:
            return e10.fit_logits(x_train, y_train, x_test, c)
        finally:
            e10.SOLVER = saved


e10._fit_logits_torch = fit

if __name__ == "__main__":
    sys.exit(R.main())
