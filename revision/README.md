# Additions made in revision

| Path | Content |
|---|---|
| `paper4_revision_analysis.ipynb` | Notebook of the additional analyses. Parts A and B need the validation and replay images (Zenodo 22646875 and 22030623) packed as the notebook describes; part C needs only the logs in `data/`. |
| `tables/` | Its output. `A*` validation accuracy, `B*` box-level results and per-image predictions on the 281 replay images, `C*` tables from the 77 run logs. |
| `figures/` | Figs. S1-S3. |
| `runs_train/` | Original Ultralytics training outputs of the three detectors (`results.csv`, `args.yaml`, curves, confusion matrices). The curves drawn by the framework at the end of training use `best.pt`. |
| `val_plots/` | Curves and confusion matrices of the deployed ONNX files (final epoch). |
| `weights/` | `last.pt` (final epoch, exported to ONNX and deployed) and `best.pt` for each detector. |
| `versions.json` | Library versions used for the notebook. |
