# Does ProKeR Need Support-Set Residuals?

CSCI 567 · Reproduction files for the RN50 experiments on DTD, Caltech101 and OxfordPets

The main study uses 40 paired draws per dataset, seeds 46 through 85, with 16 support images and four validation images per class. Use the commands below from the directory containing this README. The archived scores and frozen CLIP features are included. The report is distributed separately.

## 1. Verify the archive

Run this before regenerating any files. Only Python 3.9 or newer is required. Preserve the original line endings and the hidden `.gitattributes` file when copying the repository.

```bash
python -B verify_package.py
```

This read-only check verifies file hashes, trial counts, 630 condition means and the nine primary paired confidence intervals. The manifest applies to the files as distributed. Run experiments in a separate working copy.

## 2. Recompute the reported statistics on CPU

The original environment used Python 3.9.17. Create an isolated environment for the pinned dependencies. The statistics and independent audit use NumPy and SciPy and require no GPU, model weights or image downloads.

```bash
python -m pip install -r requirements-analysis.txt
python -B followup/rho_stats.py --preview
```

The preview reads the 16-shot trial records and prints the primary paired comparisons. To regenerate all four CSV files and independently recompute 117 correct-prediction counts from frozen features at seed 46, run the following in the working copy.

```bash
python -B followup/rho_stats.py
python -B followup/rho_audit.py
```

The audit compares double-precision CPU counts with the original single-precision GPU counts. Its tolerance is one test image per setting. Seed 6 checks agreement with the pilot and is excluded from the 40-draw estimates.

## 3. Rerun the main experiment from frozen features

Install CUDA-enabled PyTorch in addition to the analysis dependencies. The archived GPU run used PyTorch 2.0.1 and torchvision 0.15.2. Use a fresh working copy that omits only `followup/rho_matched/`. The runner otherwise reuses saved trials. Keep `results/`, `downloads/`, `features/` and `followup/episodes/` in place.

```bash
python -B followup/rho_run.py
python -B followup/rho_stats.py
python -B followup/rho_audit.py
```

The runner checks cached split and code fingerprints. It uses shared support and validation draws, selects the first validation maximum on a 7 by 8 grid for each method, then evaluates the selected parameters on the fixed test set. Small numerical differences can change validation ties when rerunning on different hardware.

## 4. Locate the reported quantities

Use `shot=16` and `validation=small` for the primary comparisons. All paths in this table are relative to `followup/`.

| Report item | Data or implementation |
| --- | --- |
| Eq. (2) and Table 1 | `rho_run.py`, `study.py`, and `../experiment.py` implement the scoring rule and the kernel solve. |
| Table 2 | `rho_summary.csv` gives mean top-1 accuracy in `mean` and the zero-shot baseline in `zero`. |
| Table 3 | `rho_contrasts.csv` gives paired differences, two-sided 95% intervals and Holm-adjusted one-sided p-values for the nine primary contrasts. Filter for nonempty `holm`. |
| Figure 1 | In `rho_summary.csv`, subtract C from G, r25, r50, r75, C, r125, r150 and r200. Use the corresponding `@C` variants for the fixed-parameter series. |
| Table 4 | Set z to `zero / 100`. Multiply the G minus T difference in `fixed` by (1 - z) and the difference in `lost` by z. Subtract the second quantity from the first before rounding. |
| Pilot and sensitivity settings | `contrasts.csv` includes the pilot. Additional shot counts and the full validation split are in `rho_summary.csv` and `rho_contrasts.csv`. |

C fits support residuals. G fits one-hot labels. Both use the standard kernel ridge correction in the report's Eq. (2), with no extra lambda multiplier. The [authors' implementation](https://github.com/ybendou/ProKeR/blob/main/trainers/proker.py#L31-L50) follows Eq. (14) in the [paper](https://arxiv.org/pdf/2501.11175#page=5). T uses local label votes. M averages the fitted G coefficients within class. KRR alone omits the query CLIP scores. A suffix such as `@C` fixes hyperparameters to those selected for C on the same draw.

## 5. File guide

- `followup/rho_matched/` contains the final trial records. `rho_scores.csv` contains 25,200 rows after excluding the replication seed. `rho_protocol.md` records the final design.
- `features/` contains the nine RN50 train, validation and test arrays, the text prompts and split metadata. `downloads/` contains the three split files.
- `results/` contains the initial runs for seeds 1 through 5. `followup/episodes/` contains pilot and replication runs. `followup/compression/` holds the separate compression study. Earlier analyses use their own seed sets.
- `run.py` is the initial experiment entry point. To rebuild from raw images, consult `inputs.py` for the archive names and checksums. The raw images, RN50 weights and CLIP source are external inputs. Run `python -B verify_and_run567.py --check` only after providing those inputs.
- The optional plotting scripts generate historical diagnostics. Refer to the submitted PDF for the report and to the main CSV files for the reported estimates.

