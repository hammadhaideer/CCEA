<h1 align="center">CCEA: Cross-modal Conditional Evidence Adjudication<br>for Within-Person Multimodal Deception Detection</h1>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="License">
  <img src="https://img.shields.io/badge/status-submitted%20to%20Pattern%20Recognition-orange" alt="Status">
</p>

Official code for the manuscript *CCEA: Cross-modal Conditional Evidence Adjudication for Within-Person Multimodal Deception Detection* (submitted to *Pattern Recognition*). The repository contains the CCEA estimator, a runner for your own features, and the
scripts behind every number in the manuscript. It contains no data.

<p align="center"><img src="assets/overview.png" width="85%" alt="CCEA architecture"></p>

## Overview

Deception is judged by comparing the answers of the same person, yet face and, less strongly, voice representations differ
considerably between people. A second-order analysis shows that, when every person has the same share of deceptive answers,
pooled logistic fitting penalises a modality in proportion to its between-person scatter.

CCEA keeps a cross-fitted joint logistic estimate as a fixed offset and adds a residual with three groups of evidence:

1. the cross-fitted score of each modality specialist (text, voice, face);
2. low-rank products between pairs of modalities;
3. within-person deviations, with a separate identity shrinkage `gamma` per modality chosen on held-out participants.

<p align="center"><img src="assets/modules.png" width="85%" alt="Cross-fitted offset and cross-modal products"></p>

With zero residual slopes CCEA ranks the answers of a fitted model exactly as the joint estimator does, so differences in W come from the residual.

## Main findings (within-person AUROC, W, in points)

| Corpus | Joint estimator | CCEA | CCEA minus joint [95% interval] |
|---|---|---|---|
| MDPE | 62.1 | 61.9 | -0.2 [-0.6, +0.3] |
| DOLOS (clip AUROC) | 59.7 | 60.2 | +0.5 [-1.0, +2.0] |
| SEUMLD | 63.2 | 63.4 | +0.1 [-1.0, +1.3] |
| Bag-of-Lies | 82.6 | 82.8 | +0.2 [-1.4, +2.0] |

* On real recordings no gain over joint estimation is measurable on the primary metric; every interval includes zero.
  On Bag-of-Lies a secondary metric, pooled AUROC, favours CCEA by 3.6 points [1.6, 6.0].
* On Bag-of-Lies the text specialist (86.9) and ReDA with text (85.1) score above CCEA (82.8).
* In a controlled simulation with within-person evidence along identity directions, CCEA exceeds the joint estimator by 9 to 11 points.
* For a signal planted in real MDPE features, CCEA gains 2.8 points along a direction with large between-person differences, but passes none of three qualifying directions with small ones.

<p align="center"><img src="assets/residual_test.png" width="70%" alt="Residual test"></p>

Intervals are cluster bootstrap (2,000 draws) over participants, or over source videos on DOLOS. Full tables and protocols are in the manuscript.

## Installation

```bash
git clone https://github.com/hammadhaideer/CCEA.git
cd CCEA
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Quick start

```bash
python run_ccea.py --demo
```

The demo needs no data and no GPU. It uses synthetic data in which the audio block carries within-person evidence along
an identity direction, and prints:

```
score                         W    AUROC   (0-100 scale)
joint estimation only      61.0     59.7
joint + specialists        62.9     61.2
CCEA                       69.9     69.0
```

The demo prints W over all lie-truth pairs of a person; on MDPE the manuscript restricts pairs to answers of similar
duration. These are synthetic numbers, not results on deception data. Small differences between library versions are normal.

## Use your own data

Save one row per answer in an `.npz` file:

| Key | Shape | Meaning |
|---|---|---|
| `y` | (answers,) | 1 deceptive, 0 truthful |
| `pid` | (answers,) | participant number |
| `text`, `audio`, `video` | (answers, d) | frozen features of each modality |
| `nuis` | (answers, k), optional | properties that must not count as evidence (length, question, ...) |
| `fold` | (answers,), optional | outer fold; each participant must stay in one fold |

```python
import numpy as np
np.savez("my_data.npz", y=y, pid=pid, text=T, audio=A, video=V)
```

```bash
python run_ccea.py my_data.npz --fast              # reduced grid, first check
python run_ccea.py my_data.npz --out scores.npz    # full grid
```

Only participants with both truthful and deceptive answers count towards `W`.

## Repository layout

```
run_ccea.py                 run CCEA on your features
experiments/                estimator (p54_ccea.py, p54_isr.py) and the scripts behind the manuscript
results/                    saved aggregate results behind every table (see results/README.md)
bag_of_lies/                Bag-of-Lies preprocessing and features
assets/                     figures used in this README
REPRODUCIBILITY.md          what can be checked, at which level, and the known limits
requirements.txt            core libraries
requirements-extraction.txt extra libraries for feature extraction
```

## Reproducing the manuscript

Saved aggregate results for every table are in [`results/`](results/), so numbers can be checked without the datasets.
See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for three levels of checking.

The datasets are not included. Obtain each from its owners under its own agreement:

| Dataset | Address |
|---|---|
| MDPE | https://huggingface.co/datasets/MDPEdataset/MDPE_Dataset |
| DOLOS | https://rose1.ntu.edu.sg/dataset/DOLOS/ |
| SEUMLD | https://github.com/xxl-seu/SEUMLD |
| Bag-of-Lies | https://iab-rubric.org/caaxr2020 |

1. Install `requirements-extraction.txt`.
2. Extract features with `experiments/e1_extract.py`, `e1_visual.py` and `build_mdpe_table.py` (MDPE),
   `dolos_features.py` (DOLOS) and `bag_of_lies/bol_features.py` (Bag-of-Lies). Paths are set through environment variables
   (`MDPE_TOOLS`, `MDPE_PW_FILE`, `CCEA_WORK`, `SEUMLD_TOOLS`, `SEUMLD_ARCHIVE`). Split files are not distributed:
   create your own participant-disjoint split (source-video-disjoint on DOLOS; the Bag-of-Lies script builds its own). Details and limits: [REPRODUCIBILITY.md](REPRODUCIBILITY.md).
3. Run the evaluations:

```bash
cd experiments
python p54_ccea.py TABLE SPLIT TEXT_DIR LABELS OUT
python p59_bol.py FEATURES_DIR ANNOTATIONS_CSV OUT_DIR
python p58_sim.py OUT_JSON          # simulation, no data needed
```

| Result | Scripts |
|---|---|
| Comparison with other fusion methods | `fusion_baselines*.py`, `pub_deception_baselines.py`, `mdpe_official_baseline.py`, `dolos_compare*.py` |
| CCEA, modalities and ablations on MDPE | `p54_ccea.py`, `p53_joint.py`, `ccea_p1.py`, `e10_text_acoustic.py` |
| DOLOS | `p56_dolos_ccea.py` |
| SEUMLD | `p63_seumld_ccea.py` |
| Bag-of-Lies | `p59_bol.py`, `p60_bol_controls.py` |
| Participant clustering and occlusion maps (Bag-of-Lies) | `bag_of_lies/bol_face_crops.py`, `bag_of_lies/bol_visualisations.py` |
| Controlled simulation | `p58_sim.py`, `p58b_mech.py` |
| Signal planted in real features | `p70_sensitivity.py` (rules: `PROTOCOL_P70_SENSITIVITY.md`) |
| Within-answer progression | `p71_progression.py` (rules: `PROTOCOL_P71_ANSWER_PROGRESSION.md`) |
| Six low-scatter planted directions | `p72_directions_null.py`, `p72_cell2_fallback.py` (rules: `PROTOCOL_P72_DIRECTIONS_AND_NULL.md`, `PROTOCOL_P72_DEVIATION_1.md`, `PROTOCOL_P72_DEVIATION_2.md`) |
| Nuisance-only control | `p73_nuisance.py` (rules: `PROTOCOL_P73_NUISANCE_ONLY.md`) |

## Environment used

Python 3.10, PyTorch 2.1.2 (CUDA 11.8), scikit-learn 1.7.2 and NumPy 1.26.4 for the server runs. The quick start was
checked on CPU with PyTorch 2.12, scikit-learn 1.8.0 and NumPy 2.4.6.

## Scope and responsible use

This is research code. It does not decide whether a particular person is lying and must not be used for that purpose.
The datasets have their own licences and access terms; follow them.

## Citation

The manuscript has been submitted to *Pattern Recognition*. A citation entry will be added here when it is available.

## License

Released under the MIT License (see `LICENSE`).

## Contact

Hammad Ali Haider, Xinjiang University. Questions and issues: please open a GitHub issue.
