#!/usr/bin/env python3
"""
data_footprint.py - Table 10: image resolution and data volume per image, tree and hectare.

  python -I revision/data_footprint.py --repo . --out revision/tables/data_footprint.csv

Inputs from this repository:
  data/replay1_raw.zip                        logs of the ten complete replay runs
  revision/tables/B0_sabah_predictions_conf020.csv   box-level answers of both detectors
  data/sabah_labels/                          label files and image list of the replay set
Inputs from the image archives (archive size and image count as listed on the record pages):
  Lin (2026b), https://doi.org/10.5281/zenodo.22030623: sabah_images.zip, 17.3 MB, 281 images, 640 x 640
  Lin (2026a), https://doi.org/10.5281/zenodo.22646875: unified_1280.zip, 363.8 MB, 1372 images
Planting density: 11 m x 11 m, or 82.6 trees per hectare (Department of Agriculture Sarawak, 2006);
range 69-125 trees per hectare (10-12 m square or 10 m x 8 m, Department of Primary Industry,
Fisheries and Mines, Northern Territory, 2003).
"""
import argparse
import csv
import glob
import io
import os
import re
import statistics
import zipfile

TREES_HA, TREES_LO, TREES_HI = 10000 / 121, 10000 / 144, 10000 / 80
SABAH_ZIP_MB, SABAH_N = 17.3, 281
U1280_ZIP_MB, U1280_N = 363.8, 1372


def replay_log_bytes_per_presentation(repo):
    z = zipfile.ZipFile(os.path.join(repo, "data", "replay1_raw.zip"))
    runs = sorted({n.split("/")[1] for n in z.namelist()
                   if n.count("/") >= 2 and n.split("/")[1].startswith("rp_") and "failed" not in n})
    per = []
    for r in runs:
        files = [i for i in z.infolist() if i.filename.startswith(f"replay1/{r}/") and not i.is_dir()]
        total = sum(i.file_size for i in files)
        n_pres = len(z.read(f"replay1/{r}/replay.csv").decode().strip().splitlines()) - 1
        per.append(total / n_pres)
    return statistics.median(per), min(per), max(per), len(runs)


def images_per_tree(repo):
    names = [l.strip() for l in open(os.path.join(repo, "data", "sabah_labels", "images.txt")) if l.strip()]
    trees = {re.match(r"(o\d+t\d+)_", os.path.basename(n)).group(1) for n in names}
    return len(names) / len(trees), len(names), len(trees)


def box_sides(repo):
    sides, by_class = [], {}
    for f in glob.glob(os.path.join(repo, "data", "sabah_labels", "*.txt")):
        if os.path.basename(f) == "images.txt":
            continue
        for line in open(f):
            p = line.split()
            if len(p) == 5:
                s = (float(p[3]) * 640 * float(p[4]) * 640) ** 0.5
                sides.append(s)
                by_class.setdefault(int(p[0]), []).append(s)
    return sides, by_class


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ipt, n_img, n_tree = images_per_tree(a.repo)
    answers_kb = os.path.getsize(os.path.join(a.repo, "revision", "tables",
                                              "B0_sabah_predictions_conf020.csv")) / SABAH_N / 1e3
    logs_med, logs_lo, logs_hi, n_runs = replay_log_bytes_per_presentation(a.repo)
    logs_kb = logs_med / 1e3
    img640_kb = SABAH_ZIP_MB * 1e3 / SABAH_N
    img1280_kb = U1280_ZIP_MB * 1e3 / U1280_N
    sides, by_class = box_sides(a.repo)
    rows = []
    for item, res, kb in (("Answers of both detectors (class, confidence and box)", "", answers_kb),
                          ("Research logs of this study, per image presentation", "", logs_kb),
                          ("One stored image per stop, JPEG, replay archive", "640 x 640", img640_kb),
                          ("One stored image per stop, JPEG, 1280-pixel training export", "1280", img1280_kb)):
        rows.append({"item": item, "resolution_px": res, "per_image_kB": round(kb, 3),
                     "per_tree_kB": round(kb * ipt, 1),
                     "per_ha_MB": round(kb * ipt * TREES_HA / 1e3, 3),
                     "per_ha_MB_low": round(kb * ipt * TREES_LO / 1e3, 3),
                     "per_ha_MB_high": round(kb * ipt * TREES_HI / 1e3, 3)})
    print(f"images per tree {ipt:.2f} ({n_img} images, {n_tree} trees); replay runs {n_runs}; "
          f"log bytes per presentation median {logs_med:.0f} (range {logs_lo:.0f}-{logs_hi:.0f})")
    print(f"labelled boxes {len(sides)}: median side {statistics.median(sides):.1f} px, "
          f"{sum(s < 16 for s in sides) / len(sides):.1%} below 16 px, {sum(s < 32 for s in sides) / len(sides):.1%} below 32 px; "
          + ", ".join(f"class {k}: {statistics.median(v):.1f} px" for k, v in sorted(by_class.items())))
    for r in rows:
        print(r)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
