# Additions made in revision

| Path | Content |
|---|---|
| `paper4_revision_analysis.ipynb` | Notebook of the additional analyses. Parts A and B need the validation and replay images (Zenodo 22646875 and 22030623) packed as the notebook describes; part C needs only the logs in `data/`. |
| `tables/` | Its output. `A*` validation accuracy, `B*` box-level results and per-image predictions on the 281 replay images, `C*` tables from the 77 run logs. `data_footprint.csv` is the output of `data_footprint.py`. |
| `data_footprint.py` | Table 10: image resolution and data volume per image, per tree and per hectare. Run from the repository root: `python -I revision/data_footprint.py --repo . --out revision/tables/data_footprint.csv`. It reads `data/replay1_raw.zip`, `data/sabah_labels/` and `tables/B0_sabah_predictions_conf020.csv`; the archive sizes of the two image records and the planting densities are written in the script with their sources. |
| `figures/` | Figs. S1-S3, and `unit_photo.jpg` with `unit_photo_labels.json`: the photograph of the unit as tested (Fig. 1a) and the positions of its labels. |
| `runs_train/` | Original Ultralytics training outputs of the three detectors (`results.csv`, `args.yaml`, curves, confusion matrices). The curves drawn by the framework at the end of training use `best.pt`. |
| `val_plots/` | Curves and confusion matrices of the deployed ONNX files (final epoch). |
| `weights/` | `last.pt` (final epoch, exported to ONNX and deployed) and `best.pt` for each detector. |
| `versions.json` | Library versions used for the notebook. |
