"""Task 2: Train and compare three models on the exact same patient-grouped split:
  - M1: Pretrained VGG16 (block5 + compact FC head fine-tuned)
  - M2: Pretrained DenseNet-121 (CheXNet backbone, denseblock4 + norm5 + head fine-tuned)
  - M3: Frozen ImageNet VGG16 GAP features (512-d) + StandardScaler + L2 Logistic Regression

All hyperparameters, checkpoints, and probability thresholds are selected strictly on the
validation split. The official test set (624 images) is evaluated ONLY ONCE at the end.
"""
import hashlib
import json
import os
import random
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
import torchvision.models as models
import torchvision.transforms as T

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints"
FIGURES_DIR = PROJECT_ROOT / "figures"
CKPT_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

VGG16_PINNED_PATH = Path(
    r"D:\systemsave\Desktop\Attention is all you need\02_UM课程\原始数据\WQF7009 EXPLAINABLE ARTIFICIAL INTELLIGENCE (XAI)\w6\Assignment2_MRI_XAI\data\vgg16-397923af.pth"
)

SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 16
MAX_EPOCHS = 6
EARLY_STOP_PATIENCE = 3
USE_AMP = False  # Disabled: GTX 1650 Ti (fp16) overflows to NaN in PyTorch 1.9 VGG16 FC head; FP32 is rock-solid
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class ChestXRayDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.paths = df["filepath"].tolist()
        self.labels = df["label"].astype(np.float32).tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as im:
            im = im.convert("RGB")
            if self.transform is not None:
                im = self.transform(im)
        return im, torch.tensor(self.labels[idx], dtype=torch.float32)


def get_transforms():
    # Clinically conservative augmentation: NO horizontal/vertical flip (preserves cardiac situs)
    train_tf = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.RandomRotation(degrees=7),
        T.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    eval_tf = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_tf, eval_tf


def load_vgg16_pretrained_base():
    """Load pinned local ImageNet VGG16 weights when present; otherwise fall back to torchvision."""
    if VGG16_PINNED_PATH.exists():
        model = models.vgg16(pretrained=False)
        state = torch.load(str(VGG16_PINNED_PATH), map_location="cpu")
        model.load_state_dict(state)
        return model, sha256_file(VGG16_PINNED_PATH)
    model = models.vgg16(pretrained=True)
    return model, "torchvision_pretrained_default"


def build_vgg16_model():
    model, _ = load_vgg16_pretrained_base()
    # Freeze conv blocks 1-4; unfreeze block 5 (features[24:])
    for i, p in enumerate(model.features.parameters()):
        p.requires_grad = False
    for layer in model.features[24:]:
        for p in layer.parameters():
            p.requires_grad = True
    # Compact head reduces overfitting and fits 4 GB VRAM cleanly
    model.classifier = nn.Sequential(
        nn.Linear(512 * 7 * 7, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.5),
        nn.Linear(256, 1),
    )
    return model


def build_densenet121_model():
    model = models.densenet121(pretrained=True)
    for p in model.features.parameters():
        p.requires_grad = False
    # Unfreeze denseblock4 and norm5
    for p in model.features.denseblock4.parameters():
        p.requires_grad = True
    for p in model.features.norm5.parameters():
        p.requires_grad = True
    in_feats = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_feats, 1),
    )
    return model


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


@torch.no_grad()
def predict_dl(model, loader, device):
    model.eval()
    logits_all, probs_all, labels_all = [], [], []
    for x, y in loader:
        x = x.to(device, non_blocking=False)
        logits = model(x).squeeze(1)
        probs = torch.sigmoid(logits.float())
        logits_all.append(logits.float().cpu().numpy())
        probs_all.append(probs.cpu().numpy())
        labels_all.append(y.numpy())
    return np.concatenate(labels_all).astype(int), np.concatenate(logits_all), np.concatenate(probs_all)


def compute_metrics(y_true, y_prob, threshold=0.50):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "threshold": round(float(threshold), 3),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1_binary": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "specificity": round(float(spec), 6),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 6),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 6),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "n": int(len(y_true)),
    }


def tune_threshold_on_val(y_val, val_prob):
    best_t, best_f1 = 0.50, -1.0
    grid = np.round(np.arange(0.10, 0.901, 0.05), 2)
    for t in grid:
        score = f1_score(y_val, (val_prob >= t).astype(int), pos_label=1, zero_division=0)
        # Prefer threshold closest to 0.50 on exact ties
        if score > best_f1 + 1e-12 or (abs(score - best_f1) <= 1e-12 and abs(t - 0.50) < abs(best_t - 0.50)):
            best_f1 = score
            best_t = float(t)
    return best_t, float(best_f1)


def train_dl_model(model_id, model, train_loader, val_loader, pos_weight, device, ckpt_path):
    model = model.to(device)
    total_p, train_p = count_params(model)
    print(f"\n--- Training {model_id} | total={total_p:,} trainable={train_p:,} ---")

    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1, verbose=True)
    scaler = GradScaler(enabled=(USE_AMP and device.type == "cuda"))

    history = []
    best_key = (-1.0, -1e9)  # (val_f1_binary, -val_loss)
    best_epoch = -1
    no_improve = 0
    t0 = time.time()

    for epoch in range(1, MAX_EPOCHS + 1):
        ep_t0 = time.time()
        model.train()
        running_loss = 0.0
        n_seen = 0

        for x, y in train_loader:
            x = x.to(device, non_blocking=False)
            y = y.to(device, non_blocking=False)
            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=(USE_AMP and device.type == "cuda")):
                logits = model(x).squeeze(1)
                loss = criterion(logits, y)
            if USE_AMP and device.type == "cuda":
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            running_loss += float(loss.item()) * x.size(0)
            n_seen += x.size(0)

        train_loss = running_loss / max(n_seen, 1)

        # Validation evaluation
        model.eval()
        val_loss_sum = 0.0
        val_n = 0
        vy_all, vp_all = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device, non_blocking=False)
                y = y.to(device, non_blocking=False)
                logits = model(x).squeeze(1)
                loss = criterion(logits, y)
                val_loss_sum += float(loss.item()) * x.size(0)
                val_n += x.size(0)
                vy_all.append(y.cpu().numpy())
                vp_all.append(torch.sigmoid(logits.float()).cpu().numpy())

        val_loss = val_loss_sum / max(val_n, 1)
        vy = np.concatenate(vy_all).astype(int)
        vp = np.concatenate(vp_all)
        vm = compute_metrics(vy, vp, threshold=0.50)
        scheduler.step(val_loss)
        lr_now = optimizer.param_groups[0]["lr"]
        ep_sec = time.time() - ep_t0

        rec = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "val_f1_binary": vm["f1_binary"],
            "val_f1_macro": vm["f1_macro"],
            "val_precision": vm["precision"],
            "val_recall": vm["recall"],
            "val_roc_auc": vm["roc_auc"],
            "lr": lr_now,
            "seconds": round(ep_sec, 1),
        }
        history.append(rec)
        print(
            f"[{model_id}] Ep {epoch:02d}/{MAX_EPOCHS} | tr_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_F1={vm['f1_binary']:.4f} val_AUC={vm['roc_auc']:.4f} lr={lr_now:.1e} ({ep_sec:.1f}s)"
        )

        key = (vm["f1_binary"], -val_loss)
        if key > best_key:
            best_key = key
            best_epoch = epoch
            no_improve = 0
            torch.save({
                "model_id": model_id,
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "val_metrics_050": vm,
                "val_loss": val_loss,
                "img_size": IMG_SIZE,
                "mean": IMAGENET_MEAN,
                "std": IMAGENET_STD,
            }, str(ckpt_path))
        else:
            no_improve += 1
            if no_improve >= EARLY_STOP_PATIENCE:
                print(f"[{model_id}] Early stopping at epoch {epoch} (best={best_epoch}).")
                break

    total_sec = time.time() - t0
    # Reload best weights
    ckpt = torch.load(str(ckpt_path), map_location=device)
    model.load_state_dict(ckpt["state_dict"])
    print(f"[{model_id}] Finished in {total_sec:.1f}s | Best epoch={best_epoch} | ckpt SHA256={sha256_file(ckpt_path)[:16]}...")
    return model, history, best_epoch, total_sec, total_p, train_p


@torch.no_grad()
def extract_vgg16_gap_features(loader, device):
    base, _ = load_vgg16_pretrained_base()
    feat_net = nn.Sequential(base.features, nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten()).to(device)
    feat_net.eval()
    feats, labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=False)
        f = feat_net(x)
        feats.append(f.float().cpu().numpy())
        labels.append(y.numpy())
    del feat_net, base
    torch.cuda.empty_cache()
    return np.concatenate(feats), np.concatenate(labels).astype(int)


def plot_fig2(history_dict, summary, test_preds_df, winner_id):
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6), dpi=220)
    fig.patch.set_facecolor("white")

    # (a) Learning Curves (Loss & Val F1)
    ax = axes[0, 0]
    ax2 = ax.twinx()
    colors = {"M1_VGG16": "#1565C0", "M2_DenseNet121": "#2E7D32"}
    labels_short = {"M1_VGG16": "M1 VGG16", "M2_DenseNet121": "M2 DenseNet-121"}
    for mid, hist in history_dict.items():
        eps = [h["epoch"] for h in hist]
        ax.plot(eps, [h["train_loss"] for h in hist], linestyle="-", marker="o", ms=3.5, color=colors[mid], alpha=0.85, label=f"{labels_short[mid]} Train Loss")
        ax.plot(eps, [h["val_loss"] for h in hist], linestyle="--", marker="s", ms=3.5, color=colors[mid], label=f"{labels_short[mid]} Val Loss")
        ax2.plot(eps, [h["val_f1_binary"] for h in hist], linestyle=":", marker="^", ms=4.0, color=colors[mid], alpha=0.9, label=f"{labels_short[mid]} Val F1")
    ax.set_xlabel("Epoch", fontsize=9.5)
    ax.set_ylabel("Weighted BCE Loss", fontsize=9.5)
    ax2.set_ylabel("Validation Binary F1 (@0.50)", fontsize=9.5)
    ax.set_title("(a) Deep Learning Training & Validation Curves", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(alpha=0.25)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=6.6, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, framealpha=0.92)

    # (b) 3-Model Test Metrics Bar Chart (using val-selected threshold tau)
    ax = axes[0, 1]
    model_order = ["M1_VGG16", "M2_DenseNet121", "M3_VGG16_LogReg"]
    display_names = ["M1: VGG16\n(Fine-tuned)", "M2: DenseNet-121\n(Fine-tuned)", "M3: VGG16-GAP\n+ LogReg"]
    metrics_keys = ["precision", "recall", "f1_binary", "f1_macro"]
    metric_labels = ["Precision", "Recall", "Binary F1 (Primary)", "Macro F1"]
    bar_colors = ["#42A5F5", "#66BB6A", "#EF5350", "#FFA726"]
    x = np.arange(len(model_order))
    w = 0.19
    for i, (mk, ml, bc) in enumerate(zip(metrics_keys, metric_labels, bar_colors)):
        vals = [summary["models"][m]["test_metrics_val_thresh"][mk] for m in model_order]
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w, color=bc, edgecolor="#333333", linewidth=0.5, label=ml)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=6.6, rotation=0)
    ax.set_ylim(0.5, 1.04)
    ax.set_xticks(x)
    ax.set_xticklabels(display_names, fontsize=8.8)
    ax.set_ylabel("Score on Held-Out Test Set (n = 624)", fontsize=9.5)
    ax.set_title("(b) Three-Model Comparison (Validation-Selected Threshold)", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4, framealpha=0.92)

    # (c) Confusion Matrix for Winning Model
    ax = axes[1, 0]
    wm = summary["models"][winner_id]["test_metrics_val_thresh"]
    cm = np.array([[wm["tn"], wm["fp"]], [wm["fn"], wm["tp"]]])
    im = ax.imshow(cm, cmap="Blues", vmin=0)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: NORMAL (0)", "Pred: PNEUMONIA (1)"], fontsize=9)
    ax.set_yticklabels(["True: NORMAL (0)", "True: PNEUMONIA (1)"], fontsize=9)
    cell_labels = [["TN", "FP"], ["FN", "TP"]]
    thresh_col = cm.max() * 0.55
    for r in range(2):
        for c in range(2):
            row_pct = cm[r, c] / cm[r].sum() * 100
            txt_col = "white" if cm[r, c] > thresh_col else "#111111"
            ax.text(c, r, f"{cell_labels[r][c]}\n{cm[r, c]}\n({row_pct:.1f}%)",
                    ha="center", va="center", fontsize=11, fontweight="bold", color=txt_col)
    win_nice = {"M1_VGG16": "M1 VGG16", "M2_DenseNet121": "M2 DenseNet-121"}[winner_id]
    ax.set_title(
        f"(c) Confusion Matrix — {win_nice} (Selected for XAI)\n"
        f"τ = {wm['threshold']:.2f} | Binary F1 = {wm['f1_binary']:.3f} | Acc = {wm['accuracy']:.3f}",
        fontsize=10.0, fontweight="bold", pad=8
    )

    # (d) ROC Curves for all 3 models
    ax = axes[1, 1]
    y_true = test_preds_df["label"].values
    roc_colors = {"M1_VGG16": "#1565C0", "M2_DenseNet121": "#2E7D32", "M3_VGG16_LogReg": "#E65100"}
    roc_names = {"M1_VGG16": "M1 VGG16", "M2_DenseNet121": "M2 DenseNet-121", "M3_VGG16_LogReg": "M3 VGG16-GAP + LogReg"}
    for mid in model_order:
        prob = test_preds_df[f"{mid}_prob"].values
        fpr, tpr, _ = roc_curve(y_true, prob)
        auc_v = roc_auc_score(y_true, prob)
        ax.plot(fpr, tpr, lw=2.0, color=roc_colors[mid], label=f"{roc_names[mid]} (AUC = {auc_v:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.5, label="Random Chance (0.500)")
    ax.set_xlabel("False Positive Rate (1 − Specificity)", fontsize=9.5)
    ax.set_ylabel("True Positive Rate (Recall)", fontsize=9.5)
    ax.set_title("(d) ROC Curves on Held-Out Test Set (n = 624)", fontsize=10.5, fontweight="bold", pad=8)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.2, loc="lower right", framealpha=0.92)

    fig.suptitle("Task 2: Model Training, Comparison & Held-Out Test Evaluation", fontsize=13, fontweight="bold", y=0.985)
    plt.tight_layout(rect=[0, 0.01, 1, 0.955], h_pad=2.0, w_pad=1.6)
    p = FIGURES_DIR / "fig2_training_and_evaluation.png"
    fig.savefig(p, dpi=220, facecolor="white")
    plt.close(fig)
    print(f"Saved {p}")


def plot_appendix_cms(summary):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), dpi=200)
    fig.patch.set_facecolor("white")
    specs = [
        ("M1_VGG16", "M1: VGG16 (Fine-tuned)"),
        ("M2_DenseNet121", "M2: DenseNet-121 (Fine-tuned)"),
        ("M3_VGG16_LogReg", "M3: VGG16-GAP + LogReg"),
    ]
    for ax, (mid, title) in zip(axes, specs):
        m = summary["models"][mid]["test_metrics_val_thresh"]
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow(cm, cmap="Blues", vmin=0)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred NORMAL", "Pred PNEUM."], fontsize=8.5)
        ax.set_yticklabels(["True NORMAL", "True PNEUM."], fontsize=8.5)
        cl = [["TN", "FP"], ["FN", "TP"]]
        for r in range(2):
            for c in range(2):
                col = "white" if cm[r, c] > cm.max() * 0.55 else "#111111"
                ax.text(c, r, f"{cl[r][c]}: {cm[r, c]}", ha="center", va="center", fontsize=11, fontweight="bold", color=col)
        ax.set_title(f"{title}\nτ={m['threshold']:.2f} | F1={m['f1_binary']:.3f} | PR-AUC={m['pr_auc']:.3f}", fontsize=9.5, fontweight="bold")
    fig.suptitle("Appendix A: Held-Out Test Confusion Matrices Across All Three Models (n = 624)", fontsize=11.5, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    p = FIGURES_DIR / "fig_appendix_cm_all.png"
    fig.savefig(p, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"Saved {p}")


def main():
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | CUDA available: {torch.cuda.is_available()}")
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    df = pd.read_csv(RESULTS_DIR / "split_manifest.csv")
    train_df = df[df["final_split"] == "train"].reset_index(drop=True)
    val_df = df[df["final_split"] == "val"].reset_index(drop=True)
    test_df = df[df["final_split"] == "test"].reset_index(drop=True)

    n_neg = int((train_df["label"] == 0).sum())
    n_pos = int((train_df["label"] == 1).sum())
    pos_weight = n_neg / n_pos
    print(f"Split sizes -> train: {len(train_df)} (N={n_neg}, P={n_pos}, pos_weight={pos_weight:.4f}), val: {len(val_df)}, test: {len(test_df)}")

    train_tf, eval_tf = get_transforms()
    train_loader = DataLoader(ChestXRayDataset(train_df, train_tf), batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    train_eval_loader = DataLoader(ChestXRayDataset(train_df, eval_tf), batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(ChestXRayDataset(val_df, eval_tf), batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(ChestXRayDataset(test_df, eval_tf), batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    _, vgg16_sha = load_vgg16_pretrained_base()
    summary = {
        "seed": SEED,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "img_size": IMG_SIZE,
        "batch_size": BATCH_SIZE,
        "pos_weight_train": round(pos_weight, 6),
        "vgg16_pretrained_sha256": vgg16_sha,
        "models": {},
    }
    histories = {}

    preds_df = test_df[["filename", "rel_path", "label", "label_name", "patient_group", "exact_dup_in_trainval", "patient_overlap_with_trainval"]].copy()

    # ----- M1: VGG16 Fine-tuned -----
    seed_everything(SEED)
    m1_ckpt = CKPT_DIR / "m1_vgg16_best.pt"
    m1 = build_vgg16_model()
    m1, h1, best_ep1, sec1, tot1, trn1 = train_dl_model("M1_VGG16", m1, train_loader, val_loader, pos_weight, device, m1_ckpt)
    histories["M1_VGG16"] = h1

    vy1, vl1, vp1 = predict_dl(m1, val_loader, device)
    ty1, tl1, tp1 = predict_dl(m1, test_loader, device)
    tau1, vf1_best1 = tune_threshold_on_val(vy1, vp1)
    summary["models"]["M1_VGG16"] = {
        "checkpoint": "results/checkpoints/m1_vgg16_best.pt",
        "checkpoint_sha256": sha256_file(m1_ckpt),
        "best_epoch": best_ep1,
        "epochs_run": len(h1),
        "train_seconds": round(sec1, 1),
        "total_params": tot1,
        "trainable_params": trn1,
        "val_metrics_050": compute_metrics(vy1, vp1, 0.50),
        "val_metrics_tuned": compute_metrics(vy1, vp1, tau1),
        "test_metrics_050": compute_metrics(ty1, tp1, 0.50),
        "test_metrics_val_thresh": compute_metrics(ty1, tp1, tau1),
    }
    preds_df["M1_VGG16_logit"] = tl1
    preds_df["M1_VGG16_prob"] = tp1
    preds_df["M1_VGG16_pred"] = (tp1 >= tau1).astype(int)
    del m1
    torch.cuda.empty_cache()

    # ----- M2: DenseNet-121 Fine-tuned -----
    seed_everything(SEED)
    m2_ckpt = CKPT_DIR / "m2_densenet121_best.pt"
    m2 = build_densenet121_model()
    m2, h2, best_ep2, sec2, tot2, trn2 = train_dl_model("M2_DenseNet121", m2, train_loader, val_loader, pos_weight, device, m2_ckpt)
    histories["M2_DenseNet121"] = h2

    vy2, vl2, vp2 = predict_dl(m2, val_loader, device)
    ty2, tl2, tp2 = predict_dl(m2, test_loader, device)
    tau2, vf1_best2 = tune_threshold_on_val(vy2, vp2)
    summary["models"]["M2_DenseNet121"] = {
        "checkpoint": "results/checkpoints/m2_densenet121_best.pt",
        "checkpoint_sha256": sha256_file(m2_ckpt),
        "best_epoch": best_ep2,
        "epochs_run": len(h2),
        "train_seconds": round(sec2, 1),
        "total_params": tot2,
        "trainable_params": trn2,
        "val_metrics_050": compute_metrics(vy2, vp2, 0.50),
        "val_metrics_tuned": compute_metrics(vy2, vp2, tau2),
        "test_metrics_050": compute_metrics(ty2, tp2, 0.50),
        "test_metrics_val_thresh": compute_metrics(ty2, tp2, tau2),
    }
    preds_df["M2_DenseNet121_logit"] = tl2
    preds_df["M2_DenseNet121_prob"] = tp2
    preds_df["M2_DenseNet121_pred"] = (tp2 >= tau2).astype(int)
    del m2
    torch.cuda.empty_cache()

    # ----- M3: Classical ML (Frozen VGG16 GAP features + StandardScaler + LogReg) -----
    print("\n--- Training M3_VGG16_LogReg ---")
    t0_m3 = time.time()
    X_tr, y_tr = extract_vgg16_gap_features(train_eval_loader, device)
    X_va, y_va = extract_vgg16_gap_features(val_loader, device)
    X_te, y_te = extract_vgg16_gap_features(test_loader, device)

    scaler_sk = StandardScaler()
    X_tr_s = scaler_sk.fit_transform(X_tr)
    X_va_s = scaler_sk.transform(X_va)
    X_te_s = scaler_sk.transform(X_te)

    c_grid = [0.01, 0.1, 1.0, 10.0]
    best_c, best_clf, best_cf1 = None, None, -1.0
    c_results = {}
    for c_val in c_grid:
        clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=1000, random_state=SEED)
        clf.fit(X_tr_s, y_tr)
        vp = clf.predict_proba(X_va_s)[:, 1]
        f1_v = f1_score(y_va, (vp >= 0.50).astype(int), pos_label=1)
        c_results[str(c_val)] = round(float(f1_v), 6)
        print(f"[M3] C={c_val} -> val_F1@0.50={f1_v:.4f}")
        if f1_v > best_cf1:
            best_cf1 = f1_v
            best_c = c_val
            best_clf = clf

    m3_ckpt = CKPT_DIR / "m3_vgg16_logreg.joblib"
    joblib.dump({"scaler": scaler_sk, "clf": best_clf, "best_C": best_c, "c_grid_val_f1": c_results}, str(m3_ckpt))
    sec3 = time.time() - t0_m3

    vp3 = best_clf.predict_proba(X_va_s)[:, 1]
    tp3 = best_clf.predict_proba(X_te_s)[:, 1]
    tl3 = best_clf.decision_function(X_te_s)
    tau3, _ = tune_threshold_on_val(y_va, vp3)
    summary["models"]["M3_VGG16_LogReg"] = {
        "checkpoint": "results/checkpoints/m3_vgg16_logreg.joblib",
        "checkpoint_sha256": sha256_file(m3_ckpt),
        "best_C": best_c,
        "c_grid_val_f1": c_results,
        "train_seconds": round(sec3, 1),
        "feature_dim": int(X_tr.shape[1]),
        "val_metrics_050": compute_metrics(y_va, vp3, 0.50),
        "val_metrics_tuned": compute_metrics(y_va, vp3, tau3),
        "test_metrics_050": compute_metrics(y_te, tp3, 0.50),
        "test_metrics_val_thresh": compute_metrics(y_te, tp3, tau3),
    }
    preds_df["M3_VGG16_LogReg_logit"] = tl3
    preds_df["M3_VGG16_LogReg_prob"] = tp3
    preds_df["M3_VGG16_LogReg_pred"] = (tp3 >= tau3).astype(int)

    # Select winning DL model strictly by validation binary F1 (tie-break validation PR-AUC)
    dl_candidates = ["M1_VGG16", "M2_DenseNet121"]
    winner_id = max(
        dl_candidates,
        key=lambda m: (
            summary["models"][m]["val_metrics_tuned"]["f1_binary"],
            summary["models"][m]["val_metrics_tuned"]["pr_auc"],
            summary["models"][m]["val_metrics_050"]["f1_binary"],
        )
    )
    summary["selected_model_for_xai"] = winner_id
    summary["selection_criterion"] = "Highest validation binary F1 (tie-break validation PR-AUC) among fine-tuned CNNs; test set NOT used for selection."

    (RESULTS_DIR / "training_history.json").write_text(json.dumps(histories, indent=2), encoding="utf-8")
    (RESULTS_DIR / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    preds_df.to_csv(RESULTS_DIR / "test_predictions.csv", index=False, encoding="utf-8")

    plot_fig2(histories, summary, preds_df, winner_id)
    plot_appendix_cms(summary)

    print("\n=== FINAL HELD-OUT TEST COMPARISON (val-selected threshold) ===")
    for mid in ["M1_VGG16", "M2_DenseNet121", "M3_VGG16_LogReg"]:
        m = summary["models"][mid]["test_metrics_val_thresh"]
        print(f"{mid:18s} | tau={m['threshold']:.2f} | P={m['precision']:.4f} R={m['recall']:.4f} "
              f"F1_bin={m['f1_binary']:.4f} F1_mac={m['f1_macro']:.4f} Acc={m['accuracy']:.4f} "
              f"AUC={m['roc_auc']:.4f} PR-AUC={m['pr_auc']:.4f} | TN={m['tn']} FP={m['fp']} FN={m['fn']} TP={m['tp']}")
    print(f"\nSelected model for XAI (by validation): {winner_id}")


if __name__ == "__main__":
    main()
