# Reproducibility

What can be checked, and how far, without access to the restricted datasets.

## Level 1: no data needed

| Check | Command | Expected |
|---|---|---|
| CCEA on synthetic data | `python run_ccea.py --demo` | W: joint 61.0, joint + specialists 62.9, CCEA 69.9 |
| Controlled simulation (several hours on CPU) | `cd experiments && python p58_sim.py OUT.json` | compare with `results/results_P58.json` |
| Manuscript numbers | open the files in `results/` | see `results/README.md` |

## Level 2: your own features

`python run_ccea.py my_data.npz` (format in the README). Use a participant-disjoint outer split.

## Level 3: the real corpora

The datasets are access-controlled and are not redistributed here. Request each from its owners (addresses in the README).

1. Feature extraction needs the dataset itself. The MDPE extraction scripts read the archive password from the file
   named by `MDPE_PW_FILE`; keep that file outside the repository. They also import `fetch_member.py`, a helper that
   we do not distribute because it handles the licensed archive; it must be supplied from the MDPE owners' access
   instructions.
2. Set the environment variables used by the scripts instead of editing them: `MDPE_TOOLS`, `MDPE_PW_FILE`,
   `CCEA_WORK`, `CCEA_PYTHON`, `SEUMLD_TOOLS`, `SEUMLD_ARCHIVE`.
3. Splits are not distributed. The MDPE evaluation scripts expect a table with one row per answer and a `fold` column
   (five folds); the Bag-of-Lies script builds its own folds. Each participant must be in exactly one fold; on DOLOS the grouping unit is the source video, and the
   image-grouped Bag-of-Lies analysis groups by stimulus image. For participant grouping use, for example,
   `sklearn.model_selection.GroupKFold(5)`. Because our fold assignment is not published, expect numbers close to but not
   identical with the manuscript. The intervals in `results/` describe resampling of participants or source videos, not
   the variation from rebuilding the folds.
4. Run the scripts listed in the README. Log the fold assignment you used.

## Known limits

* The real-data scripts have been run only on our servers (Python 3.10, PyTorch 2.1.2, scikit-learn 1.7.2).
* Only the demo was rerun from this repository. The simulation takes several hours on a CPU and was not rerun; level 3 was not rerun.
* The shuffled-label control of `results/P72/` is incomplete (18 of 30 runs in the planned order, plus six later runs reported separately).
