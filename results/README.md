# Saved results

Aggregate result files behind the tables and figures of the manuscript. They hold summary statistics, confidence
intervals and run settings only: no per-answer scores, no participant identifiers and no features.

| File or folder | Content | Script |
|---|---|---|
| `P54/results_P54.json` | CCEA, joint estimator, ablations and robustness on MDPE | `experiments/p54_ccea.py` |
| `P53/results_P53.json` | Joint estimator on MDPE | `experiments/p53_joint.py` |
| `P56/results_P56.json` | DOLOS (clip AUROC) | `experiments/p56_dolos_ccea.py` |
| `results_P63.json` | SEUMLD | `experiments/p63_seumld_ccea.py` |
| `results_P59.json`, `results_P60.json` | Bag-of-Lies and its controls | `experiments/p59_bol.py`, `p60_bol_controls.py` |
| `results_P58.json`, `results_P58b.json` | Controlled simulation and mechanism controls | `experiments/p58_sim.py`, `p58b_mech.py` |
| `results_P57.json` | Pairwise within-person loss | `experiments/p57_pair.py` |
| `FUSION_BASELINES_final.json`, `DOLOS_COMPARE3.json` | Adapted published fusion methods | `experiments/fusion_baselines*.py`, `dolos_compare*.py` |
| `P70/`, `P71/` | Signals planted in real MDPE features; answer progression | `experiments/p70_sensitivity.py`, `p71_progression.py` |
| `P72/` | Six low-scatter planted directions. `sham7201.json` and `sham7202.json` are the shuffled-label control; it was stopped after two of 30 runs (solver convergence failure at seed 7203) and is incomplete | `experiments/p72_directions_null.py`, `p72_cell2_fallback.py` |

To check a number from the manuscript, open the file named here and compare it with the table. Intervals are
participant-cluster bootstrap with 2,000 draws.
