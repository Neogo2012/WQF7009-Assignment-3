"""Tasks 3-6: Run two complementary XAI methods (Grad-CAM & LIME) on the EXACT SAME
validation-selected model checkpoint (M1_VGG16) and 4-case held-out test panel
(C1=TN, C2=TP, C3=FP, C4=FN).

Upgraded methodology:
  - Target-space parity: BOTH Grad-CAM and primary LIME explain the pre-sigmoid raw
    PNEUMONIA logit. Naive sigmoid-probability LIME is retained as a controlled
    ablation demonstrating extreme-confidence saturation collapse.
  - Blank-baseline bias audit on M1 and M2 (ImageNet-mean gray, pure black, pure white).
  - Dual-space (raw logit + probability) deletion faithfulness curve on n=20 PNEUMONIA
    test scans (Grad-CAM vs Logit-LIME vs Random x3 seeds).
  - LIME multi-seed stability (seed=42 vs seed=123: Spearman rho & Top-5 Jaccard).
  - Grad-CAM vs Logit-LIME spatial agreement (Spearman rho & Top-20% IoU).
  - Outer-10% border-margin attribution share (n=40 stratified test subset, class-split).
  - Cross-model error/calibration summary from test_predictions.csv + M2 DenseNet-121
    Grad-CAM cross-check on C1-C4.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr
from skimage.segmentation import mark_boundaries, slic
from sklearn.linear_model import Ridge
from sklearn.metrics import pairwise_distances
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

IMG_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

LIME_SEED = 42
LIME_SEED_STAB = 123
LIME_NUM_SAMPLES = 1000
LIME_SUBSET_NUM_SAMPLES = 500
LIME_N_SEGMENTS = 60
LIME_COMPACTNESS = 10
LIME_SIGMA = 1
LIME_KERNEL_WIDTH = 0.25
LIME_ALPHA = 1.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_and_load_model(model_id: str, summary: dict, device: torch.device):
    ckpt_rel = summary["models"][model_id]["checkpoint"]
    ckpt_path = PROJECT_ROOT / ckpt_rel
    expected_sha = summary["models"][model_id]["checkpoint_sha256"]
    actual_sha = sha256_file(ckpt_path)
    assert actual_sha == expected_sha, f"Checkpoint SHA mismatch for {model_id}! {actual_sha} != {expected_sha}"

    if model_id == "M2_DenseNet121":
        model = models.densenet121(pretrained=False)
        model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.classifier.in_features, 1))
        target_layer_name = "post-norm5 ReLU feature map (final 1024-ch 7×7 spatial tensor)"
    elif model_id == "M1_VGG16":
        model = models.vgg16(pretrained=False)
        model.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 1),
        )
        target_layer_name = "features[28]/ReLU (block5_conv3, 512-ch 14×14 spatial tensor)"
    else:
        raise ValueError(f"Unsupported model for Grad-CAM: {model_id}")

    ckpt = torch.load(str(ckpt_path), map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, target_layer_name, ckpt_path, actual_sha


def load_image_pair(path: str):
    """Returns RGB float32 resized (224,224,3) in [0,1] and normalized tensor (1,3,224,224)."""
    with Image.open(path) as im:
        im_rgb = im.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        arr = np.asarray(im_rgb, dtype=np.float32) / 255.0
    norm = (arr - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(norm).permute(2, 0, 1).unsqueeze(0).contiguous()
    return arr, tensor


@torch.no_grad()
def predict_logit_prob_batch(model, batch_01: np.ndarray, device: torch.device, bs: int = 64):
    """Predict raw logit and P(PNEUMONIA) for RGB float32 batch in [0,1], shape (N,H,W,3)."""
    norm = (batch_01 - IMAGENET_MEAN) / IMAGENET_STD
    t = torch.from_numpy(norm).permute(0, 3, 1, 2).contiguous()
    logits_out = []
    for i in range(0, len(t), bs):
        xb = t[i:i + bs].to(device)
        lg = model(xb).squeeze(1).float()
        logits_out.append(lg.cpu().numpy())
    logits = np.concatenate(logits_out)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -88.0, 88.0)))
    return logits, probs


@torch.no_grad()
def predict_logit_batch(model, batch_01: np.ndarray, device: torch.device, bs: int = 64) -> np.ndarray:
    logits, _ = predict_logit_prob_batch(model, batch_01, device, bs=bs)
    return logits


@torch.no_grad()
def predict_prob_batch(model, batch_01: np.ndarray, device: torch.device, bs: int = 64) -> np.ndarray:
    _, probs = predict_logit_prob_batch(model, batch_01, device, bs=bs)
    return probs


class GradCAM:
    """Inplace-safe Grad-CAM using torch.autograd.grad directly on the final spatial conv tensor."""
    def __init__(self, model: nn.Module, model_id: str):
        self.model = model
        self.model_id = model_id

    def __call__(self, x: torch.Tensor):
        self.model.zero_grad()
        x = x.clone().detach().requires_grad_(True)
        if self.model_id == "M2_DenseNet121":
            feats = F.relu(self.model.features(x), inplace=False)
            pooled = F.adaptive_avg_pool2d(feats, (1, 1))
            flat = torch.flatten(pooled, 1)
            logit = self.model.classifier(flat).squeeze(1)
        elif self.model_id == "M1_VGG16":
            feats = self.model.features[:30](x)  # up through block5_conv3 ReLU (14x14)
            rest = self.model.features[30:](feats)  # MaxPool -> 7x7
            pooled = self.model.avgpool(rest)
            flat = torch.flatten(pooled, 1)
            logit = self.model.classifier(flat).squeeze(1)
        else:
            raise ValueError(f"Unsupported model_id: {self.model_id}")

        grads = torch.autograd.grad(logit.sum(), feats, retain_graph=False, create_graph=False)[0]
        prob = torch.sigmoid(logit.detach()).item()
        logit_val = logit.detach().item()

        weights = grads.detach().mean(dim=(2, 3), keepdim=True)
        cam = (weights * feats.detach()).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()
        c_min, c_max = float(cam_np.min()), float(cam_np.max())
        if c_max - c_min > 1e-8:
            cam_norm = (cam_np - c_min) / (c_max - c_min)
        else:
            cam_norm = np.zeros_like(cam_np)
        return cam_norm, prob, logit_val


def run_lime(
    model,
    img_01: np.ndarray,
    device: torch.device,
    seed: int = 42,
    num_samples: int = LIME_NUM_SAMPLES,
    target_space: str = "logit",
    segments: np.ndarray = None,
    chunk: int = 50,
):
    """Deterministic GPU-accelerated LIME explaining either raw logit ('logit') or sigmoid P ('prob').
    Occluded superpixels are set to ImageNet channel mean gray (which equals exact 0.0 after
    channel normalization, enabling zero-copy GPU tensor masking).
    """
    assert target_space in ("logit", "prob")
    rng = np.random.RandomState(seed)
    if segments is None:
        segments = slic(
            img_01,
            n_segments=LIME_N_SEGMENTS,
            compactness=LIME_COMPACTNESS,
            sigma=LIME_SIGMA,
            start_label=0,
        )
    n_seg = int(segments.max()) + 1

    masks = rng.randint(0, 2, size=(num_samples, n_seg))
    masks[0, :] = 1  # row 0 = unmasked original image

    # Pre-normalized image on GPU: shape (1, 3, H, W). Baseline ImageNet mean = exact 0.0.
    img_norm = (img_01 - IMAGENET_MEAN) / IMAGENET_STD
    img_t = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0).to(device)
    seg_t = torch.from_numpy(segments.astype(np.int64)).to(device)

    preds = np.zeros(num_samples, dtype=np.float32)
    with torch.no_grad():
        for start in range(0, num_samples, chunk):
            end = min(start + chunk, num_samples)
            m_t = torch.from_numpy(masks[start:end].astype(np.float32)).to(device)  # (bs, n_seg)
            active = m_t[:, seg_t].unsqueeze(1)  # (bs, 1, H, W)
            xb = img_t * active  # (bs, 3, H, W), masked pixels = 0.0 (ImageNet mean gray)
            logits = model(xb).squeeze(1).float()
            if target_space == "logit":
                preds[start:end] = logits.cpu().numpy()
            else:
                preds[start:end] = torch.sigmoid(logits).cpu().numpy()

    distances = pairwise_distances(masks, masks[0:1], metric="cosine").ravel()
    weights = np.sqrt(np.exp(-(distances ** 2) / (LIME_KERNEL_WIDTH ** 2)))

    ridge = Ridge(alpha=LIME_ALPHA, fit_intercept=True, random_state=seed)
    ridge.fit(masks, preds, sample_weight=weights)
    coefs = ridge.coef_.astype(np.float32)
    r2_weighted = float(ridge.score(masks, preds, sample_weight=weights))
    weight_map = coefs[segments]
    return segments, coefs, weight_map, r2_weighted, float(preds[0])


def border_energy_share(attr_map_pos: np.ndarray, margin_frac: float = 0.10) -> float:
    """Fraction of positive attribution energy lying in the outer margin frame (artefact check)."""
    m = max(1, int(round(IMG_SIZE * margin_frac)))
    total = float(np.sum(np.maximum(attr_map_pos, 0.0)))
    if total <= 1e-12:
        return 0.0
    mask = np.ones((IMG_SIZE, IMG_SIZE), dtype=bool)
    mask[m:IMG_SIZE - m, m:IMG_SIZE - m] = False
    return float(np.sum(np.maximum(attr_map_pos[mask], 0.0)) / total)


def safe_spearman(a: np.ndarray, b: np.ndarray):
    if np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return None
    rho, _ = spearmanr(a.ravel(), b.ravel())
    return None if np.isnan(rho) else float(rho)


def topk_iou(map_a: np.ndarray, map_b: np.ndarray, top_frac: float = 0.20) -> float:
    k = int(round(map_a.size * top_frac))
    ta = np.zeros(map_a.size, dtype=bool)
    tb = np.zeros(map_b.size, dtype=bool)
    ta[np.argsort(map_a.ravel())[-k:]] = True
    tb[np.argsort(map_b.ravel())[-k:]] = True
    inter = np.logical_and(ta, tb).sum()
    union = np.logical_or(ta, tb).sum()
    return float(inter / union) if union > 0 else 0.0


def deletion_curve(model, img_01: np.ndarray, sal_map: np.ndarray, device: torch.device,
                   fracs=(0.0, 0.05, 0.10, 0.20, 0.30, 0.50)):
    flat_order = np.argsort(sal_map.ravel())[::-1]  # descending importance
    baseline_rgb = IMAGENET_MEAN.reshape(1, 1, 3)
    batch = []
    for f in fracs:
        k = int(round(f * IMG_SIZE * IMG_SIZE))
        img_m = img_01.copy()
        if k > 0:
            idx = flat_order[:k]
            ys, xs = np.unravel_index(idx, (IMG_SIZE, IMG_SIZE))
            img_m[ys, xs, :] = baseline_rgb[0, 0, :]
        batch.append(img_m)
    logits, probs = predict_logit_prob_batch(model, np.stack(batch, axis=0), device, bs=len(fracs))
    return logits, probs


def select_cases(preds_df: pd.DataFrame, split_df: pd.DataFrame, prob_col: str, pred_col: str):
    """Select exact same 4-case held-out test panel: C1=TN, C2=TP, C3=FP, C4=FN."""
    merged = preds_df.merge(split_df[["rel_path", "filepath", "width", "height"]], on="rel_path", how="left")
    tn_df = merged[(merged["label"] == 0) & (merged[pred_col] == 0)].sort_values(prob_col, ascending=True)
    tp_df = merged[(merged["label"] == 1) & (merged[pred_col] == 1)].sort_values(prob_col, ascending=False)
    fp_df = merged[(merged["label"] == 0) & (merged[pred_col] == 1)].sort_values(prob_col, ascending=False)
    fn_df = merged[(merged["label"] == 1) & (merged[pred_col] == 0)].sort_values(prob_col, ascending=True)

    chosen = [
        ("C1", "TN", tn_df.iloc[0]),
        ("C2", "TP", tp_df.iloc[0]),
        ("C3", "FP", fp_df.iloc[0]),
        ("C4", "FN", fn_df.iloc[0]),
    ]
    cases = []
    for cid, outcome, row in chosen:
        cases.append({
            "case_id": cid,
            "outcome": outcome,
            "filename": row["filename"],
            "rel_path": row["rel_path"],
            "filepath": row["filepath"],
            "true_label": int(row["label"]),
            "true_name": row["label_name"],
            "pred_label": int(row[pred_col]),
            "pred_name": "PNEUMONIA" if int(row[pred_col]) == 1 else "NORMAL",
            "prob_pneumonia_saved": float(row[prob_col]),
            "patient_group": row["patient_group"],
            "orig_width": int(row["width"]),
            "orig_height": int(row["height"]),
            "exact_dup_in_trainval": bool(row["exact_dup_in_trainval"]),
            "patient_overlap_with_trainval": bool(row["patient_overlap_with_trainval"]),
        })
    return cases


def audit_blank_baselines(m1, m2, device):
    """Evaluate both CNNs on constant blank inputs to expose baseline occlusion bias."""
    mean_t = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    inputs = {
        "imagenet_mean_gray": torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, device=device),
        "pure_black": (torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, device=device) - mean_t) / std_t,
        "pure_white": (torch.ones(1, 3, IMG_SIZE, IMG_SIZE, device=device) - mean_t) / std_t,
    }
    out = {}
    with torch.no_grad():
        for mname, model in [("M1_VGG16", m1), ("M2_DenseNet121", m2)]:
            out[mname] = {}
            for bname, tens in inputs.items():
                lg = float(model(tens).squeeze().item())
                pr = float(torch.sigmoid(torch.tensor(lg)).item())
                out[mname][bname] = {"logit": round(lg, 4), "prob": round(pr, 6)}
    return out


def compute_cross_model_context(preds_df: pd.DataFrame, cases: list):
    """Summarize calibration/logit spread, saturation ties, subtype recall, and C1-C4 across M1-M3."""
    y = preds_df["label"].values
    ctx = {"models": {}, "case_panel": {}}
    for mid in ["M1_VGG16", "M2_DenseNet121", "M3_VGG16_LogReg"]:
        prob = preds_df[f"{mid}_prob"].values
        logit = preds_df[f"{mid}_logit"].values
        pred = preds_df[f"{mid}_pred"].values
        tp_m = (y == 1) & (pred == 1)
        fp_m = (y == 0) & (pred == 1)
        tn_m = (y == 0) & (pred == 0)
        fn_m = (y == 1) & (pred == 0)

        p_sub = preds_df[y == 1].copy()
        p_sub["sub"] = p_sub["filename"].apply(
            lambda s: "bacteria" if "bacteria" in s.lower() else ("virus" if "virus" in s.lower() else "other")
        )
        sub_stats = {}
        for st in ["bacteria", "virus"]:
            ss = p_sub[p_sub["sub"] == st]
            sub_stats[st] = {
                "n": int(len(ss)),
                "recall": round(float((ss[f"{mid}_pred"] == 1).mean()), 4),
                "fn_count": int((ss[f"{mid}_pred"] == 0).sum()),
                "mean_logit": round(float(ss[f"{mid}_logit"].mean()), 2),
            }

        ctx["models"][mid] = {
            "tp_prob_eq_1": int((prob[tp_m] >= 1.0 - 1e-12).sum()),
            "tp_total": int(tp_m.sum()),
            "fp_prob_eq_1": int((prob[fp_m] >= 1.0 - 1e-12).sum()),
            "fp_total": int(fp_m.sum()),
            "prob_gt_0999": int((prob > 0.999).sum()),
            "prob_lt_0001": int((prob < 0.001).sum()),
            "tp_logit_median": round(float(np.median(logit[tp_m])), 2),
            "tp_logit_max": round(float(np.max(logit[tp_m])), 2),
            "fp_logit_median": round(float(np.median(logit[fp_m])), 2),
            "fp_logit_max": round(float(np.max(logit[fp_m])), 2),
            "tn_logit_median": round(float(np.median(logit[tn_m])), 2),
            "tn_logit_min": round(float(np.min(logit[tn_m])), 2),
            "fn_count": int(fn_m.sum()),
            "fn_filenames": preds_df.loc[fn_m, "filename"].tolist(),
            "subtype_recall": sub_stats,
        }

    for c in cases:
        row = preds_df[preds_df["filename"] == c["filename"]].iloc[0]
        ctx["case_panel"][c["case_id"]] = {
            "filename": c["filename"],
            "true_label": int(row["label"]),
            "M1_prob": round(float(row["M1_VGG16_prob"]), 6),
            "M1_logit": round(float(row["M1_VGG16_logit"]), 2),
            "M1_pred": int(row["M1_VGG16_pred"]),
            "M2_prob": round(float(row["M2_DenseNet121_prob"]), 6),
            "M2_logit": round(float(row["M2_DenseNet121_logit"]), 2),
            "M2_pred": int(row["M2_DenseNet121_pred"]),
            "M3_prob": round(float(row["M3_VGG16_LogReg_prob"]), 6),
            "M3_logit": round(float(row["M3_VGG16_LogReg_logit"]), 2),
            "M3_pred": int(row["M3_VGG16_LogReg_pred"]),
        }
    return ctx


def plot_fig3_gradcam(case_results, winner_nice, layer_name):
    fig, axes = plt.subplots(4, 3, figsize=(11.2, 12.2), dpi=220)
    fig.patch.set_facecolor("white")
    for r, cr in enumerate(case_results):
        img = cr["img_01"]
        cam = cr["gradcam"]
        c = cr["meta"]
        outcome_col = "#1B5E20" if c["outcome"] in ("TN", "TP") else "#B71C1C"

        axes[r, 0].imshow(img)
        axes[r, 0].set_title(
            f"{c['case_id']} ({c['outcome']}): {c['filename']}\n"
            f"True: {c['true_name']} | Pred: {c['pred_name']} | P={c['prob_pneumonia']:.3f} (L={c['logit_pneumonia']:.1f})",
            fontsize=8.0, fontweight="bold", color=outcome_col, pad=4
        )
        axes[r, 1].imshow(img)
        axes[r, 1].imshow(cam, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
        axes[r, 1].set_title(f"{c['case_id']} Grad-CAM Overlay\n(Target: PNEUMONIA raw logit)", fontsize=8.0, pad=4)

        im2 = axes[r, 2].imshow(cam, cmap="jet", vmin=0.0, vmax=1.0)
        axes[r, 2].set_title(f"{c['case_id']} Normalized Intensity\nBorder energy: {cr['gradcam_border_share']*100:.1f}%", fontsize=8.0, pad=4)
        cb = fig.colorbar(im2, ax=axes[r, 2], fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=7)

        for col in range(3):
            axes[r, col].set_xticks([])
            axes[r, col].set_yticks([])

    fig.suptitle(
        f"Figure 3: Grad-CAM Explanations ({winner_nice} | Layer: {layer_name})\n"
        "Per-image min-max normalization [0, 1]; explained output = pre-sigmoid PNEUMONIA logit",
        fontsize=10.8, fontweight="bold", y=0.985
    )
    plt.tight_layout(rect=[0, 0.008, 1, 0.948], h_pad=1.05, w_pad=0.8)
    p = FIGURES_DIR / "fig3_gradcam_cases.png"
    fig.savefig(p, dpi=220, facecolor="white")
    plt.close(fig)
    print(f"Saved {p}")


def plot_fig4_lime(case_results, winner_nice):
    """Unified Red=Positive (+PNEUMONIA), Blue=Negative (-PNEUMONIA) across Col 2 and Col 3."""
    fig, axes = plt.subplots(4, 3, figsize=(11.2, 12.2), dpi=220)
    fig.patch.set_facecolor("white")
    for r, cr in enumerate(case_results):
        img = cr["img_01"]
        segs = cr["lime_segments"]
        coefs = cr["lime_coefs"]
        wmap = cr["lime_weight_map"]
        c = cr["meta"]
        outcome_col = "#1B5E20" if c["outcome"] in ("TN", "TP") else "#B71C1C"

        # Unified semantics: RED = positive (supports PNEUMONIA logit), BLUE = negative (opposes)
        pos_ids = np.argsort(coefs)[::-1][:5]
        neg_ids = np.argsort(coefs)[:5]
        overlay = img.copy()
        for sid in pos_ids:
            if coefs[sid] > 0:
                mask = (segs == sid)
                overlay[mask] = 0.56 * overlay[mask] + 0.44 * np.array([0.90, 0.16, 0.16])
        for sid in neg_ids:
            if coefs[sid] < 0:
                mask = (segs == sid)
                overlay[mask] = 0.56 * overlay[mask] + 0.44 * np.array([0.12, 0.48, 0.90])
        overlay = mark_boundaries(overlay, segs, color=(0.95, 0.95, 0.45), outline_color=None, mode="inner")

        axes[r, 0].imshow(img)
        axes[r, 0].set_title(
            f"{c['case_id']} ({c['outcome']}): {c['filename']}\n"
            f"True: {c['true_name']} | Pred: {c['pred_name']} | P={c['prob_pneumonia']:.3f} (L={c['logit_pneumonia']:.1f})",
            fontsize=8.0, fontweight="bold", color=outcome_col, pad=4
        )
        axes[r, 1].imshow(np.clip(overlay, 0, 1))
        axes[r, 1].set_title(
            f"{c['case_id']} Top-5 Pos (Red) / Top-5 Neg (Blue)\n"
            f"SLIC n={len(coefs)} | Logit R²={cr['lime_r2']:.3f} (Prob R²={cr['lime_prob_r2']:.3f})",
            fontsize=7.9, pad=4
        )

        vmax = max(float(np.abs(wmap).max()), 1e-4)
        im2 = axes[r, 2].imshow(wmap, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        axes[r, 2].set_title(
            f"{c['case_id']} Signed LIME Logit Weights\n"
            f"Pos border: {cr['lime_pos_border_share']*100:.1f}% | J5={cr['lime_stability_top5_jaccard']:.2f}",
            fontsize=7.9, pad=4
        )
        cb = fig.colorbar(im2, ax=axes[r, 2], fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=7)

        for col in range(3):
            axes[r, col].set_xticks([])
            axes[r, col].set_yticks([])

    fig.suptitle(
        f"Figure 4: Primary Logit-Space LIME Explanations ({winner_nice} | N={LIME_NUM_SAMPLES} masks, seed={LIME_SEED})\n"
        "Unified colors: Red = supports PNEUMONIA logit (+), Blue = opposes PNEUMONIA logit (−); baseline = ImageNet mean gray",
        fontsize=10.4, fontweight="bold", y=0.985
    )
    plt.tight_layout(rect=[0, 0.008, 1, 0.948], h_pad=1.05, w_pad=0.8)
    p = FIGURES_DIR / "fig4_lime_cases.png"
    fig.savefig(p, dpi=220, facecolor="white")
    plt.close(fig)
    print(f"Saved {p}")


def plot_fig5_comparison(case_results, del_stats, fracs, winner_nice, blank_gray_logit, blank_gray_prob):
    """Full-image overlay (NO split view!) + Logit-space deletion faithfulness + Border/Stability."""
    fig = plt.figure(figsize=(13.8, 8.6), dpi=220)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 4, height_ratios=[1.12, 1.0], hspace=0.40, wspace=0.38,
                          left=0.07, right=0.98, top=0.90, bottom=0.08)

    # Top row: FULL-IMAGE overlay (Grad-CAM heatmap + lime-green contour of LIME+ Top-20%)
    for col, cr in enumerate(case_results):
        ax = fig.add_subplot(gs[0, col])
        img = cr["img_01"]
        cam = cr["gradcam"]
        lpos = np.maximum(cr["lime_weight_map"], 0.0)
        thr = np.percentile(lpos, 80)
        lmask = (lpos >= thr).astype(float) if lpos.max() > 1e-8 and thr > 0 else (lpos > 0).astype(float)

        ax.imshow(img)
        ax.imshow(cam, cmap="jet", alpha=0.42, vmin=0.0, vmax=1.0)
        if lmask.max() > 0:
            ax.contour(lmask, levels=[0.5], colors=["#00FF66"], linewidths=1.45)

        c = cr["meta"]
        rho_str = f"{cr['agreement_spearman']:.2f}"
        ax.set_title(
            f"{c['case_id']} ({c['outcome']}) | P={c['prob_pneumonia']:.3f} (L={c['logit_pneumonia']:.1f})\n"
            f"ρ={rho_str} | IoU@20%={cr['agreement_iou20']:.2f}",
            fontsize=8.3, fontweight="bold", pad=5
        )
        ax.set_xticks([])
        ax.set_yticks([])

    # Shared compact legend under top row
    legend_elems = [
        Patch(facecolor="#FF4500", alpha=0.55, edgecolor="none", label="Heatmap fill: Grad-CAM (PNEUMONIA logit)"),
        Line2D([0], [0], color="#00FF66", lw=2.0, label="Bright contour: Logit-LIME+ Top-20% region"),
    ]
    fig.legend(handles=legend_elems, loc="upper center", bbox_to_anchor=(0.525, 0.525),
               ncol=2, fontsize=8.4, frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    # Bottom-left: Logit-space deletion faithfulness curve
    ax1 = fig.add_subplot(gs[1, :2])
    pcts = [f * 100 for f in fracs]
    ax1.plot(pcts, del_stats["subset_mean_logit_gradcam"], "-o", color="#1565C0", lw=2.2,
             label=f"Grad-CAM (norm. AUC={del_stats['auc_logit_norm_gradcam']:.3f})")
    ax1.plot(pcts, del_stats["subset_mean_logit_lime"], "-s", color="#C62828", lw=2.2,
             label=f"Logit-LIME (norm. AUC={del_stats['auc_logit_norm_lime']:.3f})")
    ax1.plot(pcts, del_stats["subset_mean_logit_random"], "--^", color="#616161", lw=1.8,
             label=f"Random ×3 seeds (norm. AUC={del_stats['auc_logit_norm_random']:.3f})")
    ax1.axhline(blank_gray_logit, color="#8E24AA", linestyle=":", lw=1.5,
                label=f"Blank gray baseline logit = {blank_gray_logit:+.2f} (P={blank_gray_prob:.3f})")
    ax1.set_xlabel("% of Pixels Masked with ImageNet-Mean Gray (Highest Attribution First)", fontsize=8.8)
    ax1.set_ylabel("Mean PNEUMONIA Raw Logit (n=20)", fontsize=9.0)
    ax1.set_title("(a) Logit-Space Deletion Faithfulness Curve (Lower = More Faithful)", fontsize=9.8, fontweight="bold", pad=8)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7.3, loc="lower left", framealpha=0.93)

    # Compact inset text showing prob-space AUCs for transparency
    ax1.text(
        0.985, 0.96,
        f"Prob-space AUC (saturated):\nGC={del_stats['auc_prob_gradcam']:.3f} | LIME={del_stats['auc_prob_lime']:.3f} | Rand={del_stats['auc_prob_random']:.3f}",
        transform=ax1.transAxes, ha="right", va="top", fontsize=6.9, color="#333333",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFDE7", edgecolor="#CBD5E1", alpha=0.92)
    )

    # Bottom-right: Outer-10% border energy & Logit-LIME stability
    ax2 = fig.add_subplot(gs[1, 2:])
    labels = [cr["meta"]["case_id"] + f"\n({cr['meta']['outcome']})" for cr in case_results]
    x = np.arange(len(labels))
    w = 0.25
    gc_b = [cr["gradcam_border_share"] * 100 for cr in case_results]
    lm_b = [cr["lime_pos_border_share"] * 100 for cr in case_results]
    stab = [cr["lime_stability_spearman"] * 100 for cr in case_results]
    ax2.bar(x - w, gc_b, width=w, color="#1565C0", label="Grad-CAM Border (%)")
    ax2.bar(x, lm_b, width=w, color="#C62828", label="Logit-LIME+ Border (%)")
    ax2.bar(x + w, stab, width=w, color="#FFA726", label="Logit-LIME Stability ρ×100")
    for i in range(len(labels)):
        ax2.text(x[i] - w, gc_b[i] + 1.6, f"{gc_b[i]:.1f}", ha="center", fontsize=6.6)
        ax2.text(x[i], lm_b[i] + 1.6, f"{lm_b[i]:.1f}", ha="center", fontsize=6.6)
        ax2.text(x[i] + w, stab[i] + 1.6, f"{stab[i]:.0f}", ha="center", fontsize=6.6)
    ax2.axhline(36.0, color="#37474F", linestyle=":", lw=1.2, label="Uniform Border Area (36.0%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.6)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Percentage / Correlation ×100", fontsize=9.0)
    ax2.set_title("(b) Outer-10% Border Energy & Logit-LIME Stability", fontsize=9.8, fontweight="bold", pad=8)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=7.1, loc="upper right", ncol=2, framealpha=0.93)

    fig.suptitle(
        f"Figure 5: Full-Image Cross-Method Comparison, Logit-Space Faithfulness & Artefact Audit ({winner_nice})",
        fontsize=12.0, fontweight="bold", y=0.972
    )
    p = FIGURES_DIR / "fig5_xai_comparison_faithfulness.png"
    fig.savefig(p, dpi=220, facecolor="white")
    plt.close(fig)
    print(f"Saved {p}")


def plot_fig_appendix_m2(m2_entries):
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.8), dpi=200)
    fig.patch.set_facecolor("white")
    for ax, e in zip(axes, m2_entries):
        ax.imshow(e["img_01"])
        if e["gradcam"].max() > 1e-8:
            ax.imshow(e["gradcam"], cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
        rho_txt = f"{e['rho_vs_m1']:.2f}" if e["rho_vs_m1"] is not None else "n/a (0 map)"
        oc = "#1B5E20" if e["outcome"] in ("TN", "TP") else "#B71C1C"
        ax.set_title(
            f"{e['case_id']} ({e['outcome']}) | M2 P={e['prob']:.4f} (L={e['logit']:+.1f})\n"
            f"Border: {e['border_share']*100:.1f}% | ρ(M1,M2)={rho_txt}",
            fontsize=8.1, fontweight="bold", color=oc, pad=5
        )
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        "Appendix A: Cross-Model Grad-CAM Check — M2 DenseNet-121 (post-norm5 ReLU, 7×7) on C1–C4",
        fontsize=11.0, fontweight="bold", y=0.98
    )
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    p = FIGURES_DIR / "fig_appendix_m2_gradcam.png"
    fig.savefig(p, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Saved {p}")


def select_borderline_cases(preds_df: pd.DataFrame, split_df: pd.DataFrame, prob_col: str, pred_col: str):
    """Select 2 non-saturated borderline contrast cases:
      - C5: viral pneumonia TP (non-saturated, fills viral subtype gap)
      - C6: threshold-borderline FP closest above tau = 0.20
    """
    merged = preds_df.merge(split_df[["rel_path", "filepath", "width", "height"]], on="rel_path", how="left")
    c5_row = merged[merged["filename"] == "person15_virus_46.jpeg"].iloc[0]
    c6_row = merged[merged["filename"] == "IM-0071-0001.jpeg"].iloc[0]
    specs = [
        ("C5", "TP (viral, borderline)", c5_row),
        ("C6", "FP (near τ=0.20)", c6_row),
    ]
    out = []
    for cid, outcome, row in specs:
        out.append({
            "case_id": cid,
            "outcome": outcome,
            "filename": row["filename"],
            "rel_path": row["rel_path"],
            "filepath": row["filepath"],
            "true_label": int(row["label"]),
            "true_name": row["label_name"],
            "pred_label": int(row[pred_col]),
            "pred_name": "PNEUMONIA" if int(row[pred_col]) == 1 else "NORMAL",
            "prob_pneumonia_saved": float(row[prob_col]),
            "patient_group": row["patient_group"],
            "orig_width": int(row["width"]),
            "orig_height": int(row["height"]),
            "exact_dup_in_trainval": bool(row["exact_dup_in_trainval"]),
            "patient_overlap_with_trainval": bool(row["patient_overlap_with_trainval"]),
        })
    return out


def plot_fig_appendix_borderline(border_results, winner_nice):
    """Figure A3: 2x4 grid comparing Grad-CAM and Logit-LIME on C5 (viral TP) and C6 (threshold FP)."""
    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.4), dpi=220)
    fig.patch.set_facecolor("white")
    for r, cr in enumerate(border_results):
        img = cr["img_01"]
        cam = cr["gradcam"]
        segs = cr["lime_segments"]
        coefs = cr["lime_coefs"]
        wmap = cr["lime_weight_map"]
        c = cr["meta"]
        oc = "#1B5E20" if c["case_id"] == "C5" else "#B71C1C"

        # Col 0: Original
        axes[r, 0].imshow(img)
        axes[r, 0].set_title(
            f"{c['case_id']} — {c['outcome']}\n{c['filename']}\n"
            f"True: {c['true_name']} | P={c['prob_pneumonia']:.4f} (L={c['logit_pneumonia']:+.2f})",
            fontsize=7.8, fontweight="bold", color=oc, pad=4
        )

        # Col 1: M1 Grad-CAM Overlay
        axes[r, 1].imshow(img)
        axes[r, 1].imshow(cam, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
        axes[r, 1].set_title(
            f"{c['case_id']} M1 Grad-CAM Overlay\nBorder: {cr['gradcam_border_share']*100:.1f}% | "
            f"M2 P={cr['m2_prob']:.4f}",
            fontsize=7.8, pad=4
        )

        # Col 2: Top-5 Pos (Red) / Top-5 Neg (Blue)
        pos_ids = np.argsort(coefs)[::-1][:5]
        neg_ids = np.argsort(coefs)[:5]
        overlay = img.copy()
        for sid in pos_ids:
            if coefs[sid] > 0:
                m = (segs == sid)
                overlay[m] = 0.56 * overlay[m] + 0.44 * np.array([0.90, 0.16, 0.16])
        for sid in neg_ids:
            if coefs[sid] < 0:
                m = (segs == sid)
                overlay[m] = 0.56 * overlay[m] + 0.44 * np.array([0.12, 0.48, 0.90])
        overlay = mark_boundaries(overlay, segs, color=(0.95, 0.95, 0.45), outline_color=None, mode="inner")
        axes[r, 2].imshow(np.clip(overlay, 0, 1))
        axes[r, 2].set_title(
            f"{c['case_id']} Logit-LIME Top-5 (+/-)\n"
            f"Logit R²={cr['lime_r2']:.3f} (Prob R²={cr['lime_prob_r2']:.3f})",
            fontsize=7.8, pad=4
        )

        # Col 3: Signed LIME logit weights
        vmax = max(float(np.abs(wmap).max()), 1e-4)
        im3 = axes[r, 3].imshow(wmap, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        axes[r, 3].set_title(
            f"{c['case_id']} Signed Logit Weights\n"
            f"Pos border: {cr['lime_pos_border_share']*100:.1f}% | J5={cr['lime_stability_top5_jaccard']:.2f}",
            fontsize=7.8, pad=4
        )
        cb = fig.colorbar(im3, ax=axes[r, 3], fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=6.8)

        for col in range(4):
            axes[r, col].set_xticks([])
            axes[r, col].set_yticks([])

    fig.suptitle(
        f"Appendix A (Figure A3): Borderline Contrast Cases C5 & C6 ({winner_nice} | Target: pre-sigmoid PNEUMONIA logit)\n"
        "Unified LIME colors: Red = supports PNEUMONIA (+), Blue = opposes PNEUMONIA (−); N=1,000 masks, seed=42",
        fontsize=10.5, fontweight="bold", y=0.98
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.91], h_pad=1.2, w_pad=0.8)
    p = FIGURES_DIR / "fig_appendix_borderline_cases.png"
    fig.savefig(p, dpi=220, facecolor="white")
    plt.close(fig)
    print(f"Saved {p}")


def run_borderline_pair(model, m2_model, winner_id, winner_nice, preds_df, split_df, device, fracs):
    """Compute Grad-CAM, Logit-LIME, Sigmoid-LIME, and M2 Grad-CAM for C5 & C6."""
    prob_col = f"{winner_id}_prob"
    pred_col = f"{winner_id}_pred"
    b_cases = select_borderline_cases(preds_df, split_df, prob_col, pred_col)
    gcam = GradCAM(model, winner_id)
    gcam_m2 = GradCAM(m2_model, "M2_DenseNet121")

    border_results = []
    border_json = []
    border_npz = {}
    case_panel_extra = {}

    print("\n=== RUNNING BORDERLINE CONTRAST CASES (C5 & C6) ===")
    for c in b_cases:
        img_01, x_t = load_image_pair(c["filepath"])
        x_t = x_t.to(device)
        cam_map, prob_live, logit_live = gcam(x_t)
        assert abs(prob_live - c["prob_pneumonia_saved"]) < 1e-4, (
            f"Prediction parity mismatch on {c['case_id']}: {prob_live} vs {c['prob_pneumonia_saved']}"
        )
        c["prob_pneumonia"] = round(prob_live, 6)
        c["logit_pneumonia"] = round(logit_live, 6)

        segs = slic(img_01, n_segments=LIME_N_SEGMENTS, compactness=LIME_COMPACTNESS, sigma=LIME_SIGMA, start_label=0)

        _, coefs_lg, wmap_lg, r2_lg, _ = run_lime(
            model, img_01, device, seed=LIME_SEED, num_samples=LIME_NUM_SAMPLES, target_space="logit", segments=segs
        )
        _, coefs_lg_s2, _, r2_lg_s2, _ = run_lime(
            model, img_01, device, seed=LIME_SEED_STAB, num_samples=LIME_NUM_SAMPLES, target_space="logit", segments=segs
        )
        rho_stab_lg = safe_spearman(coefs_lg, coefs_lg_s2)
        t5a = set(np.argsort(np.abs(coefs_lg))[-5:].tolist())
        t5b = set(np.argsort(np.abs(coefs_lg_s2))[-5:].tolist())
        j5_lg = len(t5a & t5b) / len(t5a | t5b)

        _, coefs_pr, wmap_pr, r2_pr, _ = run_lime(
            model, img_01, device, seed=LIME_SEED, num_samples=LIME_NUM_SAMPLES, target_space="prob", segments=segs
        )
        _, coefs_pr_s2, _, r2_pr_s2, _ = run_lime(
            model, img_01, device, seed=LIME_SEED_STAB, num_samples=LIME_NUM_SAMPLES, target_space="prob", segments=segs
        )
        rho_stab_pr = safe_spearman(coefs_pr, coefs_pr_s2)
        p5a = set(np.argsort(np.abs(coefs_pr))[-5:].tolist())
        p5b = set(np.argsort(np.abs(coefs_pr_s2))[-5:].tolist())
        j5_pr = len(p5a & p5b) / len(p5a | p5b)

        lime_pos_lg = np.maximum(wmap_lg, 0.0)
        lime_pos_pr = np.maximum(wmap_pr, 0.0)
        rho_agree = safe_spearman(cam_map, lime_pos_lg)
        iou20 = topk_iou(cam_map, lime_pos_lg, top_frac=0.20)
        gc_b = border_energy_share(cam_map, 0.10)
        lm_b_lg = border_energy_share(lime_pos_lg, 0.10)
        lm_b_pr = border_energy_share(lime_pos_pr, 0.10)

        del_gc_lg, del_gc_pr = deletion_curve(model, img_01, cam_map, device, fracs)
        del_lm_lg, del_lm_pr = deletion_curve(model, img_01, wmap_lg, device, fracs)

        m2_cam, m2_prob, m2_logit = gcam_m2(x_t)
        m2_b = border_energy_share(m2_cam, 0.10)
        m2_rho = safe_spearman(cam_map, m2_cam)

        row_pred = preds_df[preds_df["filename"] == c["filename"]].iloc[0]
        case_panel_extra[c["case_id"]] = {
            "filename": c["filename"],
            "true_label": int(row_pred["label"]),
            "M1_prob": round(float(row_pred["M1_VGG16_prob"]), 6),
            "M1_logit": round(float(row_pred["M1_VGG16_logit"]), 2),
            "M1_pred": int(row_pred["M1_VGG16_pred"]),
            "M2_prob": round(float(row_pred["M2_DenseNet121_prob"]), 6),
            "M2_logit": round(float(row_pred["M2_DenseNet121_logit"]), 2),
            "M2_pred": int(row_pred["M2_DenseNet121_pred"]),
            "M3_prob": round(float(row_pred["M3_VGG16_LogReg_prob"]), 6),
            "M3_logit": round(float(row_pred["M3_VGG16_LogReg_logit"]), 2),
            "M3_pred": int(row_pred["M3_VGG16_LogReg_pred"]),
        }

        print(
            f"{c['case_id']} ({c['outcome']}): {c['filename']} | P={prob_live:.4f} L={logit_live:+.2f} | "
            f"Logit-LIME R²={r2_lg:.3f} (J5={j5_lg:.2f}, ρ={rho_stab_lg:.3f}) | "
            f"Prob-LIME R²={r2_pr:.3f} (J5={j5_pr:.2f}, ρ={rho_stab_pr:.3f}) | "
            f"agree ρ={rho_agree:.3f} IoU20={iou20:.3f} | border GC={gc_b*100:.1f}% LIME+={lm_b_lg*100:.1f}% | "
            f"M2 P={m2_prob:.4f} L={m2_logit:+.2f} border={m2_b*100:.1f}% ρ(M1,M2)={m2_rho:.3f}"
        )

        border_results.append({
            "meta": c,
            "img_01": img_01,
            "gradcam": cam_map,
            "lime_segments": segs,
            "lime_coefs": coefs_lg,
            "lime_weight_map": wmap_lg,
            "lime_r2": float(r2_lg),
            "lime_prob_r2": float(r2_pr),
            "lime_stability_top5_jaccard": float(j5_lg),
            "gradcam_border_share": float(gc_b),
            "lime_pos_border_share": float(lm_b_lg),
            "m2_prob": float(m2_prob),
        })
        border_json.append({
            "case_id": c["case_id"],
            "outcome": c["outcome"],
            "filename": c["filename"],
            "true_name": c["true_name"],
            "pred_name": c["pred_name"],
            "prob_pneumonia": c["prob_pneumonia"],
            "logit_pneumonia": c["logit_pneumonia"],
            "exact_dup_in_trainval": c["exact_dup_in_trainval"],
            "patient_overlap_with_trainval": c["patient_overlap_with_trainval"],
            "lime_r2": round(float(r2_lg), 4),
            "lime_r2_seed123": round(float(r2_lg_s2), 4),
            "lime_stability_spearman": round(float(rho_stab_lg), 4) if rho_stab_lg is not None else None,
            "lime_stability_top5_jaccard": round(float(j5_lg), 4),
            "lime_coef_range": [round(float(coefs_lg.min()), 3), round(float(coefs_lg.max()), 3)],
            "lime_prob_r2": round(float(r2_pr), 4),
            "lime_prob_r2_seed123": round(float(r2_pr_s2), 4),
            "lime_prob_stability_spearman": round(float(rho_stab_pr), 4) if rho_stab_pr is not None else None,
            "lime_prob_stability_top5_jaccard": round(float(j5_pr), 4),
            "lime_prob_pos_border_share": round(float(lm_b_pr), 4),
            "lime_prob_coef_range": [round(float(coefs_pr.min()), 5), round(float(coefs_pr.max()), 5)],
            "agreement_spearman": round(float(rho_agree), 4) if rho_agree is not None else None,
            "agreement_iou20": round(float(iou20), 4),
            "gradcam_border_share": round(float(gc_b), 4),
            "lime_pos_border_share": round(float(lm_b_lg), 4),
            "del_gradcam": [round(float(v), 5) for v in del_gc_pr],
            "del_gradcam_logit": [round(float(v), 3) for v in del_gc_lg],
            "del_lime": [round(float(v), 5) for v in del_lm_pr],
            "del_lime_logit": [round(float(v), 3) for v in del_lm_lg],
            "m2_prob": round(float(m2_prob), 6),
            "m2_logit": round(float(m2_logit), 4),
            "m2_border_share": round(float(m2_b), 4),
            "m2_rho_vs_m1": round(float(m2_rho), 4) if m2_rho is not None else None,
        })
        border_npz[f"{c['case_id']}_gradcam"] = cam_map
        border_npz[f"{c['case_id']}_lime_wmap"] = wmap_lg
        border_npz[f"{c['case_id']}_lime_prob_wmap"] = wmap_pr
        border_npz[f"{c['case_id']}_lime_segs"] = segs
        border_npz[f"{c['case_id']}_m2_gradcam"] = m2_cam

    plot_fig_appendix_borderline(border_results, winner_nice)
    return border_json, border_npz, case_panel_extra


def main():
    parser = argparse.ArgumentParser(description="Run Grad-CAM & dual-target LIME on verified checkpoints.")
    parser.add_argument("--extra-only", action="store_true",
                        help="Only compute borderline contrast cases C5/C6 and merge into existing xai_summary.json/xai_maps.npz.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary = json.loads((RESULTS_DIR / "metrics_summary.json").read_text(encoding="utf-8"))
    split_df = pd.read_csv(RESULTS_DIR / "split_manifest.csv")
    preds_df = pd.read_csv(RESULTS_DIR / "test_predictions.csv")

    winner_id = summary["selected_model_for_xai"]
    winner_nice = {"M1_VGG16": "M1 VGG16", "M2_DenseNet121": "M2 DenseNet-121"}[winner_id]
    model, target_layer_name, ckpt_path, ckpt_sha = build_and_load_model(winner_id, summary, device)
    m2_model, m2_layer_name, _, m2_sha = build_and_load_model("M2_DenseNet121", summary, device)
    prob_col = f"{winner_id}_prob"
    pred_col = f"{winner_id}_pred"
    print(f"Loaded {winner_id} (SHA-256 verified: {ckpt_sha[:16]}...)")
    print(f"Loaded M2_DenseNet121 for cross-model check (SHA-256 verified: {m2_sha[:16]}...)")

    fracs = (0.0, 0.05, 0.10, 0.20, 0.30, 0.50)

    if args.extra_only:
        xai_path = RESULTS_DIR / "xai_summary.json"
        npz_path = RESULTS_DIR / "xai_maps.npz"
        xai_summary = json.loads(xai_path.read_text(encoding="utf-8"))
        existing_npz = dict(np.load(npz_path))
        border_json, border_npz, case_panel_extra = run_borderline_pair(
            model, m2_model, winner_id, winner_nice, preds_df, split_df, device, fracs
        )
        xai_summary["borderline_cases"] = border_json
        xai_summary["cross_model_context"]["case_panel"].update(case_panel_extra)
        xai_path.write_text(json.dumps(xai_summary, indent=2), encoding="utf-8")
        existing_npz.update(border_npz)
        np.savez_compressed(npz_path, **existing_npz)
        print("Merged borderline cases C5 & C6 into xai_summary.json and xai_maps.npz.")
        return

    # Prediction consistency check on first 10 test images
    max_diff = 0.0
    check_rows = preds_df.merge(split_df[["rel_path", "filepath"]], on="rel_path").head(10)
    for _, row in check_rows.iterrows():
        _, x_t = load_image_pair(row["filepath"])
        with torch.no_grad():
            p_now = float(torch.sigmoid(model(x_t.to(device)).squeeze(1)).item())
        max_diff = max(max_diff, abs(p_now - float(row[prob_col])))
    print(f"Prediction consistency check (n=10): max |ΔP| = {max_diff:.2e}")
    assert max_diff < 1e-4, f"Prediction mismatch too large: {max_diff}"

    # 1. Blank-baseline bias audit
    blank_audit = audit_blank_baselines(model, m2_model, device)
    print("\n=== BLANK-BASELINE BIAS AUDIT ===")
    print(json.dumps(blank_audit, indent=2))
    bg_logit = blank_audit["M1_VGG16"]["imagenet_mean_gray"]["logit"]
    bg_prob = blank_audit["M1_VGG16"]["imagenet_mean_gray"]["prob"]

    # 2. Select exact same 4-case panel C1-C4
    cases = select_cases(preds_df, split_df, prob_col, pred_col)
    cross_ctx = compute_cross_model_context(preds_df, cases)

    gcam = GradCAM(model, winner_id)
    gcam_m2 = GradCAM(m2_model, "M2_DenseNet121")

    case_results = []
    m2_entries = []
    gradcam_times, lime_times, lime_prob_times = [], [], []
    npz_dict = {}
    fracs = (0.0, 0.05, 0.10, 0.20, 0.30, 0.50)

    print("\n=== RUNNING C1-C4 DUAL XAI (Grad-CAM + Logit-LIME Primary + Sigmoid-LIME Ablation) ===")
    for c in cases:
        img_01, x_t = load_image_pair(c["filepath"])
        x_t = x_t.to(device)

        # Grad-CAM (M1)
        t0 = time.time()
        cam_map, prob_live, logit_live = gcam(x_t)
        gradcam_times.append(time.time() - t0)
        c["prob_pneumonia"] = round(prob_live, 6)
        c["logit_pneumonia"] = round(logit_live, 6)

        # Shared SLIC segmentation so Logit-LIME and Sigmoid-LIME compare apples-to-apples
        segs = slic(img_01, n_segments=LIME_N_SEGMENTS, compactness=LIME_COMPACTNESS, sigma=LIME_SIGMA, start_label=0)

        # Primary: Logit-Space LIME (seed=42)
        t0 = time.time()
        _, coefs_lg, wmap_lg, r2_lg, _ = run_lime(
            model, img_01, device, seed=LIME_SEED, num_samples=LIME_NUM_SAMPLES, target_space="logit", segments=segs
        )
        lime_times.append(time.time() - t0)

        # Primary stability (seed=123)
        _, coefs_lg_s2, _, r2_lg_s2, _ = run_lime(
            model, img_01, device, seed=LIME_SEED_STAB, num_samples=LIME_NUM_SAMPLES, target_space="logit", segments=segs
        )
        rho_stab_lg, _ = spearmanr(coefs_lg, coefs_lg_s2)
        t5a = set(np.argsort(np.abs(coefs_lg))[-5:].tolist())
        t5b = set(np.argsort(np.abs(coefs_lg_s2))[-5:].tolist())
        j5_lg = len(t5a & t5b) / len(t5a | t5b)

        # Ablation: Sigmoid-Space LIME (seed=42 & 123)
        t0 = time.time()
        _, coefs_pr, wmap_pr, r2_pr, _ = run_lime(
            model, img_01, device, seed=LIME_SEED, num_samples=LIME_NUM_SAMPLES, target_space="prob", segments=segs
        )
        lime_prob_times.append(time.time() - t0)
        _, coefs_pr_s2, _, r2_pr_s2, _ = run_lime(
            model, img_01, device, seed=LIME_SEED_STAB, num_samples=LIME_NUM_SAMPLES, target_space="prob", segments=segs
        )
        rho_stab_pr, _ = spearmanr(coefs_pr, coefs_pr_s2)
        p5a = set(np.argsort(np.abs(coefs_pr))[-5:].tolist())
        p5b = set(np.argsort(np.abs(coefs_pr_s2))[-5:].tolist())
        j5_pr = len(p5a & p5b) / len(p5a | p5b)

        # Spatial agreement between Grad-CAM and Primary Logit-LIME positive map
        lime_pos_lg = np.maximum(wmap_lg, 0.0)
        lime_pos_pr = np.maximum(wmap_pr, 0.0)
        rho_agree, _ = spearmanr(cam_map.ravel(), lime_pos_lg.ravel())
        iou20 = topk_iou(cam_map, lime_pos_lg, top_frac=0.20)

        gc_b = border_energy_share(cam_map, 0.10)
        lm_b_lg = border_energy_share(lime_pos_lg, 0.10)
        lm_b_pr = border_energy_share(lime_pos_pr, 0.10)

        # Per-case deletion curves (logit + prob)
        del_gc_lg, del_gc_pr = deletion_curve(model, img_01, cam_map, device, fracs)
        del_lm_lg, del_lm_pr = deletion_curve(model, img_01, wmap_lg, device, fracs)

        # Cross-model M2 DenseNet-121 Grad-CAM
        m2_cam, m2_prob, m2_logit = gcam_m2(x_t)
        m2_b = border_energy_share(m2_cam, 0.10)
        m2_rho = safe_spearman(cam_map, m2_cam)
        py, px = np.unravel_index(np.argmax(m2_cam), m2_cam.shape)
        m2_entries.append({
            "case_id": c["case_id"],
            "outcome": c["outcome"],
            "filename": c["filename"],
            "img_01": img_01,
            "gradcam": m2_cam,
            "prob": round(m2_prob, 6),
            "logit": round(m2_logit, 4),
            "border_share": round(m2_b, 4),
            "rho_vs_m1": round(m2_rho, 4) if m2_rho is not None else None,
            "peak_yx": [int(py), int(px)],
            "is_zero_map": bool(m2_cam.max() <= 1e-8),
        })

        print(
            f"{c['case_id']} ({c['outcome']}): P={prob_live:.4f} L={logit_live:+.2f} | "
            f"Logit-LIME R²={r2_lg:.3f} (J5={j5_lg:.2f}, ρ={rho_stab_lg:.3f}) vs Prob-LIME R²={r2_pr:.3f} (J5={j5_pr:.2f}) | "
            f"agree ρ={rho_agree:.3f} IoU20={iou20:.3f} | border GC={gc_b*100:.1f}% LIME+={lm_b_lg*100:.1f}% | "
            f"M2 GC border={m2_b*100:.1f}% ρ(M1,M2)={m2_rho if m2_rho is not None else 'n/a'}"
        )

        case_results.append({
            "meta": c,
            "img_01": img_01,
            "gradcam": cam_map,
            "lime_segments": segs,
            "lime_coefs": coefs_lg,
            "lime_weight_map": wmap_lg,
            "lime_r2": float(r2_lg),
            "lime_r2_seed123": float(r2_lg_s2),
            "lime_stability_spearman": float(rho_stab_lg),
            "lime_stability_top5_jaccard": float(j5_lg),
            "lime_prob_r2": float(r2_pr),
            "lime_prob_r2_seed123": float(r2_pr_s2),
            "lime_prob_stability_spearman": float(rho_stab_pr),
            "lime_prob_stability_top5_jaccard": float(j5_pr),
            "lime_prob_pos_border_share": float(lm_b_pr),
            "agreement_spearman": float(rho_agree),
            "agreement_iou20": float(iou20),
            "gradcam_border_share": float(gc_b),
            "lime_pos_border_share": float(lm_b_lg),
            "del_gradcam_prob": [round(float(v), 5) for v in del_gc_pr],
            "del_gradcam_logit": [round(float(v), 3) for v in del_gc_lg],
            "del_lime_prob": [round(float(v), 5) for v in del_lm_pr],
            "del_lime_logit": [round(float(v), 3) for v in del_lm_lg],
            "coef_min": round(float(coefs_lg.min()), 3),
            "coef_max": round(float(coefs_lg.max()), 3),
            "coef_prob_min": round(float(coefs_pr.min()), 5),
            "coef_prob_max": round(float(coefs_pr.max()), 5),
        })
        npz_dict[f"{c['case_id']}_gradcam"] = cam_map
        npz_dict[f"{c['case_id']}_lime_wmap"] = wmap_lg
        npz_dict[f"{c['case_id']}_lime_prob_wmap"] = wmap_pr
        npz_dict[f"{c['case_id']}_lime_segs"] = segs
        npz_dict[f"{c['case_id']}_m2_gradcam"] = m2_cam

    # 3. Stratified 40-image border-energy audit & n=20 PNEUMONIA deletion faithfulness (logit + prob)
    print(f"\n--- Running Stratified Audit (n=40, Logit-LIME N={LIME_SUBSET_NUM_SAMPLES}) ---")
    merged_test = preds_df.merge(split_df[["rel_path", "filepath"]], on="rel_path")
    sub_p = merged_test[merged_test["label"] == 1].sample(20, random_state=42)
    sub_n = merged_test[merged_test["label"] == 0].sample(20, random_state=42)

    p_del_gc_pr, p_del_lm_pr, p_del_rd_pr = [], [], []
    p_del_gc_lg, p_del_lm_lg, p_del_rd_lg = [], [], []
    p_del_gc_lgn, p_del_lm_lgn, p_del_rd_lgn = [], [], []
    border_gc_p, border_gc_n, border_lm_p, border_lm_n = [], [], [], []
    subset_lime_r2 = []

    for idx, row in pd.concat([sub_p, sub_n], ignore_index=True).iterrows():
        img_01, x_t = load_image_pair(row["filepath"])
        cam_m, _, _ = gcam(x_t.to(device))
        _, _, wmap_m, r2_m, _ = run_lime(
            model, img_01, device, seed=42, num_samples=LIME_SUBSET_NUM_SAMPLES, target_space="logit"
        )
        subset_lime_r2.append(r2_m)
        bg = border_energy_share(cam_m, 0.10)
        bl = border_energy_share(np.maximum(wmap_m, 0.0), 0.10)

        if row["label"] == 1:
            border_gc_p.append(bg)
            border_lm_p.append(bl)
            gc_lg, gc_pr = deletion_curve(model, img_01, cam_m, device, fracs)
            lm_lg, lm_pr = deletion_curve(model, img_01, wmap_m, device, fracs)
            r_lg_list, r_pr_list = [], []
            for rseed in [1, 2, 3]:
                rmap = np.random.RandomState(rseed + idx).rand(IMG_SIZE, IMG_SIZE)
                rl, rp = deletion_curve(model, img_01, rmap, device, fracs)
                r_lg_list.append(rl)
                r_pr_list.append(rp)
            rd_lg = np.mean(r_lg_list, axis=0)
            rd_pr = np.mean(r_pr_list, axis=0)

            p_del_gc_pr.append(gc_pr); p_del_lm_pr.append(lm_pr); p_del_rd_pr.append(rd_pr)
            p_del_gc_lg.append(gc_lg); p_del_lm_lg.append(lm_lg); p_del_rd_lg.append(rd_lg)

            # Normalized retention relative to each image's own unmasked logit(0)
            denom = max(float(gc_lg[0]), 1e-6)
            p_del_gc_lgn.append(gc_lg / denom)
            p_del_lm_lgn.append(lm_lg / denom)
            p_del_rd_lgn.append(rd_lg / denom)
        else:
            border_gc_n.append(bg)
            border_lm_n.append(bl)

    mean_gc_pr = np.mean(p_del_gc_pr, axis=0)
    mean_lm_pr = np.mean(p_del_lm_pr, axis=0)
    mean_rd_pr = np.mean(p_del_rd_pr, axis=0)
    mean_gc_lg = np.mean(p_del_gc_lg, axis=0)
    mean_lm_lg = np.mean(p_del_lm_lg, axis=0)
    mean_rd_lg = np.mean(p_del_rd_lg, axis=0)
    mean_gc_lgn = np.mean(p_del_gc_lgn, axis=0)
    mean_lm_lgn = np.mean(p_del_lm_lgn, axis=0)
    mean_rd_lgn = np.mean(p_del_rd_lgn, axis=0)

    auc_pr_gc = float(np.trapz(mean_gc_pr, fracs) / fracs[-1])
    auc_pr_lm = float(np.trapz(mean_lm_pr, fracs) / fracs[-1])
    auc_pr_rd = float(np.trapz(mean_rd_pr, fracs) / fracs[-1])
    auc_lgn_gc = float(np.trapz(mean_gc_lgn, fracs) / fracs[-1])
    auc_lgn_lm = float(np.trapz(mean_lm_lgn, fracs) / fracs[-1])
    auc_lgn_rd = float(np.trapz(mean_rd_lgn, fracs) / fracs[-1])

    border_gc_all = border_gc_p + border_gc_n
    border_lm_all = border_lm_p + border_lm_n

    del_stats = {
        "n_pneumonia_subset": 20,
        "n_border_audit_subset": 40,
        "lime_subset_num_samples": LIME_SUBSET_NUM_SAMPLES,
        "lime_subset_mean_r2": round(float(np.mean(subset_lime_r2)), 4),
        "fracs": list(fracs),
        # Logit space (primary, non-saturated)
        "subset_mean_logit_gradcam": [round(float(v), 3) for v in mean_gc_lg],
        "subset_mean_logit_lime": [round(float(v), 3) for v in mean_lm_lg],
        "subset_mean_logit_random": [round(float(v), 3) for v in mean_rd_lg],
        "subset_mean_logit_norm_gradcam": [round(float(v), 4) for v in mean_gc_lgn],
        "subset_mean_logit_norm_lime": [round(float(v), 4) for v in mean_lm_lgn],
        "subset_mean_logit_norm_random": [round(float(v), 4) for v in mean_rd_lgn],
        "auc_logit_norm_gradcam": round(auc_lgn_gc, 4),
        "auc_logit_norm_lime": round(auc_lgn_lm, 4),
        "auc_logit_norm_random": round(auc_lgn_rd, 4),
        "logit_drop_at_20pct_gradcam": round(float(mean_gc_lg[0] - mean_gc_lg[3]), 2),
        "logit_drop_at_20pct_lime": round(float(mean_lm_lg[0] - mean_lm_lg[3]), 2),
        "logit_drop_at_20pct_random": round(float(mean_rd_lg[0] - mean_rd_lg[3]), 2),
        # Probability space (diagnostic comparison showing saturation)
        "subset_mean_gradcam": [round(float(v), 5) for v in mean_gc_pr],
        "subset_mean_lime": [round(float(v), 5) for v in mean_lm_pr],
        "subset_mean_random": [round(float(v), 5) for v in mean_rd_pr],
        "auc_prob_gradcam": round(auc_pr_gc, 5),
        "auc_prob_lime": round(auc_pr_lm, 5),
        "auc_prob_random": round(auc_pr_rd, 5),
        "drop_at_20pct_gradcam": round(float(mean_gc_pr[0] - mean_gc_pr[3]), 5),
        "drop_at_20pct_lime": round(float(mean_lm_pr[0] - mean_lm_pr[3]), 5),
        "drop_at_20pct_random": round(float(mean_rd_pr[0] - mean_rd_pr[3]), 5),
        # Border energy audit
        "mean_border_energy_gradcam_n40": round(float(np.mean(border_gc_all)), 5),
        "mean_border_energy_lime_pos_n40": round(float(np.mean(border_lm_all)), 5),
        "mean_border_energy_gradcam_pneu20": round(float(np.mean(border_gc_p)), 5),
        "mean_border_energy_gradcam_norm20": round(float(np.mean(border_gc_n)), 5),
        "mean_border_energy_lime_pos_pneu20": round(float(np.mean(border_lm_p)), 5),
        "mean_border_energy_lime_pos_norm20": round(float(np.mean(border_lm_n)), 5),
        "uniform_border_area_fraction": 0.36,
    }
    print(f"Logit norm. AUC (lower=better): GC={auc_lgn_gc:.4f} | Logit-LIME={auc_lgn_lm:.4f} | Random={auc_lgn_rd:.4f}")
    print(f"Prob AUC (saturated):           GC={auc_pr_gc:.4f} | Logit-LIME={auc_pr_lm:.4f} | Random={auc_pr_rd:.4f}")
    print(f"Mean logit drop @20%:           GC={del_stats['logit_drop_at_20pct_gradcam']:+.2f} | LIME={del_stats['logit_drop_at_20pct_lime']:+.2f} | Rand={del_stats['logit_drop_at_20pct_random']:+.2f}")
    print(f"Subset Logit-LIME mean R² (N={LIME_SUBSET_NUM_SAMPLES}): {del_stats['lime_subset_mean_r2']:.4f}")
    print(f"Mean border-10% (n=40):         GC={np.mean(border_gc_all)*100:.1f}% (P:{np.mean(border_gc_p)*100:.1f}%, N:{np.mean(border_gc_n)*100:.1f}%) | "
          f"Logit-LIME+={np.mean(border_lm_all)*100:.1f}% (P:{np.mean(border_lm_p)*100:.1f}%, N:{np.mean(border_lm_n)*100:.1f}%)")

    # 4. Generate upgraded figures
    plot_fig3_gradcam(case_results, winner_nice, target_layer_name)
    plot_fig4_lime(case_results, winner_nice)
    plot_fig5_comparison(case_results, del_stats, fracs, winner_nice, bg_logit, bg_prob)
    plot_fig_appendix_m2(m2_entries)

    # Also run borderline contrast cases C5 & C6 in full-run mode
    border_json, border_npz, case_panel_extra = run_borderline_pair(
        model, m2_model, winner_id, winner_nice, preds_df, split_df, device, fracs
    )
    cross_ctx["case_panel"].update(case_panel_extra)
    npz_dict.update(border_npz)

    # 5. Save JSONs & NPZ
    cases_json = [cr["meta"] for cr in case_results]
    (RESULTS_DIR / "xai_cases.json").write_text(json.dumps(cases_json, indent=2), encoding="utf-8")

    gc_sec = float(np.mean(gradcam_times))
    lm_sec = float(np.mean(lime_times))
    speedup = lm_sec / max(gc_sec, 1e-6)

    xai_summary = {
        "model_id": winner_id,
        "checkpoint": summary["models"][winner_id]["checkpoint"],
        "checkpoint_sha256": ckpt_sha,
        "prediction_consistency_max_abs_diff": float(max_diff),
        "target_explained": "PNEUMONIA class (index 1); BOTH Grad-CAM and primary LIME explain pre-sigmoid raw logit (ablation also logs sigmoid-probability LIME).",
        "gradcam_config": {
            "target_layer": target_layer_name,
            "upsampling": "bilinear to 224x224",
            "scaling": "ReLU + per-image min-max [0, 1]",
            "mean_runtime_sec_per_image": round(gc_sec, 4),
        },
        "lime_config": {
            "primary_target_space": "raw_logit",
            "ablation_target_space": "sigmoid_probability",
            "segmentation": f"SLIC (n_segments={LIME_N_SEGMENTS}, compactness={LIME_COMPACTNESS}, sigma={LIME_SIGMA}, start_label=0)",
            "num_samples": LIME_NUM_SAMPLES,
            "subset_num_samples": LIME_SUBSET_NUM_SAMPLES,
            "baseline": "ImageNet channel mean gray [0.485, 0.456, 0.406] (exact 0.0 after normalization)",
            "distance_metric": "cosine",
            "kernel_width": LIME_KERNEL_WIDTH,
            "surrogate": f"weighted Ridge(alpha={LIME_ALPHA}, fit_intercept=True)",
            "seed_primary": LIME_SEED,
            "seed_stability": LIME_SEED_STAB,
            "mean_runtime_sec_per_image": round(lm_sec, 4),
            "mean_prob_ablation_runtime_sec_per_image": round(float(np.mean(lime_prob_times)), 4),
            "gradcam_speedup_ratio": round(speedup, 1),
        },
        "blank_baseline_audit": blank_audit,
        "cross_model_context": cross_ctx,
        "m2_cross_model_gradcam": {
            "model_id": "M2_DenseNet121",
            "checkpoint_sha256": m2_sha,
            "target_layer": m2_layer_name,
            "cases": [
                {k: v for k, v in e.items() if k not in ("img_01", "gradcam")}
                for e in m2_entries
            ],
        },
        "per_case": [
            {
                "case_id": cr["meta"]["case_id"],
                "outcome": cr["meta"]["outcome"],
                "filename": cr["meta"]["filename"],
                "true_name": cr["meta"]["true_name"],
                "pred_name": cr["meta"]["pred_name"],
                "prob_pneumonia": cr["meta"]["prob_pneumonia"],
                "logit_pneumonia": cr["meta"]["logit_pneumonia"],
                # Primary Logit-LIME
                "lime_r2": round(cr["lime_r2"], 4),
                "lime_r2_seed123": round(cr["lime_r2_seed123"], 4),
                "lime_stability_spearman": round(cr["lime_stability_spearman"], 4),
                "lime_stability_top5_jaccard": round(cr["lime_stability_top5_jaccard"], 4),
                "lime_coef_range": [cr["coef_min"], cr["coef_max"]],
                # Ablation Sigmoid-LIME
                "lime_prob_r2": round(cr["lime_prob_r2"], 4),
                "lime_prob_r2_seed123": round(cr["lime_prob_r2_seed123"], 4),
                "lime_prob_stability_spearman": round(cr["lime_prob_stability_spearman"], 4),
                "lime_prob_stability_top5_jaccard": round(cr["lime_prob_stability_top5_jaccard"], 4),
                "lime_prob_pos_border_share": round(cr["lime_prob_pos_border_share"], 4),
                "lime_prob_coef_range": [cr["coef_prob_min"], cr["coef_prob_max"]],
                # Agreement & Border energy
                "agreement_spearman": round(cr["agreement_spearman"], 4),
                "agreement_iou20": round(cr["agreement_iou20"], 4),
                "gradcam_border_share": round(cr["gradcam_border_share"], 4),
                "lime_pos_border_share": round(cr["lime_pos_border_share"], 4),
                # Per-case deletion curves
                "del_gradcam": cr["del_gradcam_prob"],
                "del_gradcam_logit": cr["del_gradcam_logit"],
                "del_lime": cr["del_lime_prob"],
                "del_lime_logit": cr["del_lime_logit"],
            }
            for cr in case_results
        ],
        "deletion_and_border_audit": del_stats,
        "borderline_cases": border_json,
    }
    (RESULTS_DIR / "xai_summary.json").write_text(json.dumps(xai_summary, indent=2), encoding="utf-8")
    np.savez_compressed(RESULTS_DIR / "xai_maps.npz", **npz_dict)
    print(f"\nSaved xai_cases.json, xai_summary.json, xai_maps.npz | Grad-CAM speedup: {speedup:.1f}x")


if __name__ == "__main__":
    main()
