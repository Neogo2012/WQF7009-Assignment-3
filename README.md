# WQF7009 Assignment 3 — Pneumonia Classification & Logit-Aligned Dual XAI (Grad-CAM & LIME)

- **Student**: WANG SIRU (`26057473`)
- **Course**: WQF7009 Explainable Artificial Intelligence (XAI), OCC1, Semester 1, 2026/2027
- **GitHub Repository**: https://github.com/Neogo2012/WQF7009-Assignment-3
- **Full Checkpoints Release**: https://github.com/Neogo2012/WQF7009-Assignment-3/releases/tag/assignment-3
- **Primary Report**: `submission/WQF7009_Assignment_3_26057473_WANG_SIRU.pdf` (12 pages, and editable `.docx`)
- **Executed Notebook**: `WQF7009_Assignment_3_Pneumonia_XAI.ipynb` (6 genuinely executed cells `In [1]–[6]`, `0` errors, `8` embedded PNGs; **all core Task 1–6 functions defined directly inline**; `RUN_TRAINING = False` by default to inspect verified outputs and run live integrity checks; set `True` to re-run end-to-end)

## Directory Structure
- `requirements/`: Untouched official assignment brief, rubric, and Word report template
- `code/`:
  - `01_prepare_data.py` — Dataset audit, duplicate/prefix check, filename-prefix-grouped (patient proxy) split (`seed = 42`), Figure 1
  - `02_train_models.py` — Train & compare M1 (VGG16), M2 (DenseNet-121), M3 (VGG16-GAP + Logistic Regression); portable pretrained VGG16 loader, Figures 2 & A1
  - `03_run_xai.py` — Grad-CAM + primary Logit-Space LIME + Sigmoid-LIME ablation on verified M1 checkpoint, blank-baseline bias audit, dual-space deletion faithfulness (`n = 20`), stability (`seed = 42` vs `123`), class-split border-energy audit (`n = 40`), cross-model M2 DenseNet-121 Grad-CAM check, borderline contrast cases `C5`/`C6` (supports `--extra-only`), Figures 3–5 & A2–A3
  - `04_build_report.py` — Generates final 12-page DOCX report dynamically from verified JSON outputs & figures
  - `05_build_notebook.py` — Builds self-contained visible-code Jupyter notebook (executed via `jupyter nbconvert --execute --inplace`)
- `results/`: `data_audit.json`, `split_manifest.csv`, `training_history.json`, `metrics_summary.json`, `test_predictions.csv`, `xai_cases.json`, `xai_summary.json`, `xai_maps.npz`, `checkpoints/`
- `figures/`: Figures 1–5 + Appendix Figures A1–A3
- `submission/`: Final PDF, DOCX, compact code/results ZIP (SPeCTRUM-ready), and full backup ZIP with DL checkpoints

## Reproduction Order
```powershell
python code/01_prepare_data.py
python code/02_train_models.py
python code/03_run_xai.py          # or: python code/03_run_xai.py --extra-only for C5/C6
python code/04_build_report.py
python code/05_build_notebook.py
jupyter nbconvert --to notebook --execute --inplace WQF7009_Assignment_3_Pneumonia_XAI.ipynb
```

## Key Checkpoints & SHA-256
- **M1 VGG16 (selected for XAI by validation)**: `results/checkpoints/m1_vgg16_best.pt` — `63321d349f001256f7f7bcee51165c730384e7f303721af56f3a6c6ba3184aff`
- **M2 DenseNet-121 (also used for Figure A2 cross-model check)**: `results/checkpoints/m2_densenet121_best.pt` — `abc19b9fbb2601b4bb1dff30e8979c5b096698722e9024517f0fc57b87bcc517`
- **M3 VGG16-GAP + LogReg**: `results/checkpoints/m3_vgg16_logreg.joblib` — `9835082918935c52f4576375825eea416754276c5096125324128e75ca2873a6`
