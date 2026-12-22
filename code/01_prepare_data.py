"""Task 1: Dataset audit, exact-duplicate & patient-group check, reproducible split,
and representative class example figure for WQF7009 Assignment 3.
"""
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data" / "chest_xray"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
CLASS_TO_IDX = {"NORMAL": 0, "PNEUMONIA": 1}
VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_patient_group(filename: str, label_name: str) -> str:
    stem = Path(filename).stem
    if label_name == "PNEUMONIA":
        m = re.match(r"^(person\d+)_", stem, re.IGNORECASE)
        if m:
            return m.group(1).lower()
    else:
        # NORMAL filenames typically look like IM-0115-0001.jpeg or NORMAL2-IM-1427-0001.jpeg
        m = re.match(r"^(NORMAL2-IM-\d+|IM-\d+)", stem, re.IGNORECASE)
        if m:
            return m.group(1).upper()
    return f"UNK_{stem}"


def make_group_stratified_val_split(df: pd.DataFrame, val_ratio: float = 0.15, seed: int = 42):
    """Patient-grouped stratified train/val split without external dependencies."""
    rng = np.random.RandomState(seed)
    val_groups = set()
    # Split groups separately by class (groups in this dataset are class-pure)
    for label_val in [0, 1]:
        sub = df[df["label"] == label_val]
        grp_counts = sub.groupby("patient_group").size().to_dict()
        groups = list(grp_counts.keys())
        rng.shuffle(groups)
        target_val = int(round(len(sub) * val_ratio))
        acc = 0
        for g in groups:
            if acc >= target_val:
                break
            val_groups.add(g)
            acc += grp_counts[g]
    return df["patient_group"].isin(val_groups).values


def main():
    records = []
    excluded = []
    orig_counts = {}

    for split in ["train", "val", "test"]:
        orig_counts[split] = {}
        for cls_name in ["NORMAL", "PNEUMONIA"]:
            folder = DATA_ROOT / split / cls_name
            if not folder.exists():
                raise FileNotFoundError(f"Missing expected folder: {folder}")
            valid_here = 0
            for entry in sorted(folder.iterdir()):
                if not entry.is_file():
                    continue
                if entry.suffix.lower() not in VALID_EXTS:
                    excluded.append({"path": str(entry.relative_to(DATA_ROOT)), "reason": f"non-image extension ({entry.suffix})"})
                    continue
                try:
                    with Image.open(entry) as im:
                        w, h = im.size
                        mode = im.mode
                        fmt = im.format
                        im.load()
                except Exception as exc:
                    excluded.append({"path": str(entry.relative_to(DATA_ROOT)), "reason": f"unreadable: {exc}"})
                    continue

                rel_path = entry.relative_to(DATA_ROOT).as_posix()
                records.append({
                    "filepath": str(entry),
                    "rel_path": rel_path,
                    "filename": entry.name,
                    "orig_split": split,
                    "label_name": cls_name,
                    "label": CLASS_TO_IDX[cls_name],
                    "patient_group": extract_patient_group(entry.name, cls_name),
                    "sha256": sha256_file(entry),
                    "width": w,
                    "height": h,
                    "mode": mode,
                    "format": fmt,
                })
                valid_here += 1
            orig_counts[split][cls_name] = valid_here

    df = pd.DataFrame(records)
    total_loaded = len(df)
    print(f"Loaded {total_loaded} valid images; excluded {len(excluded)} non-image/unreadable files.")
    print("Original split counts:", orig_counts)

    # Image stats
    mode_counts = df["mode"].value_counts().to_dict()
    fmt_counts = df["format"].value_counts().to_dict()
    size_stats = {
        "width_min": int(df["width"].min()),
        "width_median": int(df["width"].median()),
        "width_max": int(df["width"].max()),
        "height_min": int(df["height"].min()),
        "height_median": int(df["height"].median()),
        "height_max": int(df["height"].max()),
    }

    # Subtype check for pneumonia (bacterial vs viral)
    pneu_sub = Counter()
    for fn in df[df["label_name"] == "PNEUMONIA"]["filename"]:
        fn_l = fn.lower()
        if "bacteria" in fn_l:
            pneu_sub["bacteria"] += 1
        elif "virus" in fn_l:
            pneu_sub["virus"] += 1
        else:
            pneu_sub["other"] += 1

    # Duplicate & patient overlap audit BEFORE deduplicating train+val
    tv_df = df[df["orig_split"].isin(["train", "val"])].copy().reset_index(drop=True)
    test_df = df[df["orig_split"] == "test"].copy().reset_index(drop=True)

    # Check exact-byte duplicates inside train+val
    tv_dup_mask = tv_df.duplicated(subset=["sha256"], keep="first")
    tv_dup_count = int(tv_dup_mask.sum())
    tv_dup_label_conflict = 0
    for h_val, g in tv_df.groupby("sha256"):
        if g["label"].nunique() > 1:
            tv_dup_label_conflict += 1

    # Deduplicate inside train+val deterministically (keeping train before val)
    tv_df["split_rank"] = tv_df["orig_split"].map({"train": 0, "val": 1})
    tv_df = tv_df.sort_values(["split_rank", "rel_path"]).drop_duplicates(subset=["sha256"], keep="first").drop(columns=["split_rank"]).reset_index(drop=True)

    # Check exact-byte duplicates inside official test (audit only, do NOT alter test set)
    test_dup_internal = int(test_df.duplicated(subset=["sha256"], keep="first").sum())

    # Check cross-split exact-byte overlap & patient-group overlap between train+val and official test
    tv_hashes = set(tv_df["sha256"])
    test_hash_overlap_count = int(test_df["sha256"].isin(tv_hashes).sum())
    test_exact_dup_flags = test_df["sha256"].isin(tv_hashes)

    tv_groups = set(tv_df["patient_group"])
    test_groups = set(test_df["patient_group"])
    cross_group_overlap = sorted(tv_groups & test_groups)
    test_group_overlap_images = int(test_df["patient_group"].isin(tv_groups).sum())

    # Check if any patient_group spans both classes inside train+val
    multi_class_groups_tv = int((tv_df.groupby("patient_group")["label"].nunique() > 1).sum())

    # Perform patient-grouped stratified 85% / 15% train/val split
    val_mask = make_group_stratified_val_split(tv_df, val_ratio=0.15, seed=SEED)
    tv_df["final_split"] = np.where(val_mask, "val", "train")
    test_df["final_split"] = "test"

    # Annotate exact overlap flag on test rows for transparency
    tv_df["in_trainval_dup_removed"] = False
    tv_df["exact_dup_in_trainval"] = False
    tv_df["patient_overlap_with_trainval"] = False
    test_df["in_trainval_dup_removed"] = False
    test_df["exact_dup_in_trainval"] = test_exact_dup_flags.values
    test_df["patient_overlap_with_trainval"] = test_df["patient_group"].isin(tv_groups).values

    # Verify zero overlap between final train and final val
    tr_g = set(tv_df[tv_df["final_split"] == "train"]["patient_group"])
    va_g = set(tv_df[tv_df["final_split"] == "val"]["patient_group"])
    tr_h = set(tv_df[tv_df["final_split"] == "train"]["sha256"])
    va_h = set(tv_df[tv_df["final_split"] == "val"]["sha256"])
    assert len(tr_g & va_g) == 0, "Patient group leakage between final train and val!"
    assert len(tr_h & va_h) == 0, "Exact byte duplicate leakage between final train and val!"

    final_df = pd.concat([tv_df, test_df], ignore_index=True)
    manifest_path = RESULTS_DIR / "split_manifest.csv"
    final_df.to_csv(manifest_path, index=False, encoding="utf-8")

    # Also compute final split table
    final_counts = {}
    for sp in ["train", "val", "test"]:
        sub = final_df[final_df["final_split"] == sp]
        final_counts[sp] = {
            "NORMAL": int((sub["label"] == 0).sum()),
            "PNEUMONIA": int((sub["label"] == 1).sum()),
            "total": int(len(sub)),
            "unique_patient_groups": int(sub["patient_group"].nunique()),
        }

    # Check source.json if present
    source_meta = {}
    src_json = PROJECT_ROOT / "data" / "source.json"
    if src_json.exists():
        source_meta = json.loads(src_json.read_text(encoding="utf-8"))

    audit = {
        "seed": SEED,
        "class_to_idx": CLASS_TO_IDX,
        "positive_class": "PNEUMONIA",
        "source": source_meta,
        "original_loaded_total": total_loaded,
        "original_counts": orig_counts,
        "excluded_files": excluded,
        "image_modes": mode_counts,
        "image_formats": fmt_counts,
        "image_size_stats": size_stats,
        "pneumonia_filename_subtypes": dict(pneu_sub),
        "trainval_exact_duplicates_removed": tv_dup_count,
        "trainval_duplicate_label_conflicts": tv_dup_label_conflict,
        "trainval_multiclass_patient_groups": multi_class_groups_tv,
        "test_internal_exact_duplicates": test_dup_internal,
        "test_exact_byte_overlap_with_trainval": test_hash_overlap_count,
        "test_patient_group_overlap_count": len(cross_group_overlap),
        "test_patient_group_overlap_images": test_group_overlap_images,
        "test_patient_group_overlap_examples": cross_group_overlap[:10],
        "final_train_val_group_overlap": len(tr_g & va_g),
        "final_train_val_hash_overlap": len(tr_h & va_h),
        "final_counts": final_counts,
        "final_total_used": int(len(final_df)),
        "pos_weight_train": round(final_counts["train"]["NORMAL"] / final_counts["train"]["PNEUMONIA"], 6),
    }

    audit_path = RESULTS_DIR / "data_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("\n=== DATA AUDIT SUMMARY ===")
    print(json.dumps(audit, indent=2))

    # Generate Figure 1: 2x4 panel of representative NORMAL and PNEUMONIA images
    norm_samples = final_df[(final_df["final_split"] == "train") & (final_df["label"] == 0)].sample(4, random_state=SEED)
    pneu_samples = final_df[(final_df["final_split"] == "train") & (final_df["label"] == 1)].sample(4, random_state=SEED)

    fig, axes = plt.subplots(2, 4, figsize=(13.5, 7.2), dpi=220)
    fig.patch.set_facecolor("white")

    for col, (_, row) in enumerate(norm_samples.iterrows()):
        im = Image.open(row["filepath"]).convert("L")
        ax = axes[0, col]
        ax.imshow(im, cmap="gray")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#2E7D32")
            sp.set_linewidth(1.8)
        subtype = "Normal"
        ax.set_title(
            f"NORMAL (y = 0)\n{row['filename']}\nOrig: {row['width']}×{row['height']} ({row['mode']})",
            fontsize=8.2, fontweight="bold", color="#1B5E20", pad=5
        )

    for col, (_, row) in enumerate(pneu_samples.iterrows()):
        im = Image.open(row["filepath"]).convert("L")
        ax = axes[1, col]
        ax.imshow(im, cmap="gray")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#C62828")
            sp.set_linewidth(1.8)
        sub = "Bacterial" if "bacteria" in row["filename"].lower() else ("Viral" if "virus" in row["filename"].lower() else "Pneumonia")
        ax.set_title(
            f"PNEUMONIA (y = 1, {sub})\n{row['filename']}\nOrig: {row['width']}×{row['height']} ({row['mode']})",
            fontsize=8.2, fontweight="bold", color="#8E0000", pad=5
        )

    fig.suptitle(
        "Representative Chest X-Ray Examples from the Training Split (Pre-Resize, Grayscale Display)",
        fontsize=12.5, fontweight="bold", y=0.975
    )
    plt.subplots_adjust(left=0.02, right=0.98, top=0.84, bottom=0.03, wspace=0.12, hspace=0.38)
    fig_path = FIGURES_DIR / "fig1_class_examples.png"
    fig.savefig(fig_path, dpi=220, facecolor="white")
    plt.close(fig)
    print(f"Saved {fig_path}")


if __name__ == "__main__":
    main()
