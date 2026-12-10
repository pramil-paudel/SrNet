"""This module is used to test the Srnet model.

Tests the SRNet trained by train.py on DATA_ROOT/test (and any other
folders listed in TEST_SETS). RGB PNGs are converted to gray by the channel
mean, the same conversion train.py uses.

Each test set gets its own ROC plot, ROC csv and score csv, plus one
combined summary (srnet_test_summary.csv) in the run folder.

Fixes kept from the previous revision: model.eval(), /255 input scaling,
grouped (not interleaved) batches, sorted file lists, correct final batch.
"""

import csv
import os
import sys
from glob import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_curve, auc
from skimage import io

from model.model import Srnet


# ──────────────────────────────────────────────────────────
#  Config
# ──────────────────────────────────────────────────────────
# One entry per model: name -> data folder with {train,validation,test}/{cover,stego}.
# Choose the model per job:  MODEL=TRPSteg-L python3 train.py
DATA_FOLDERS = {
    "DiffHide-Global": "/home/p522p287/scratch/CODE/Li-GAN/results/coco_steganalysis_207807/DiffHide-Global",
    "DiffHide-Swin":   "/path/to/DiffHide-Swin",     # set this
    "TRPSteg-L":       "/path/to/TRPSteg-L",         # set this
}
# Results: RESULTS_ROOT/<MODEL>/  (one folder per model, never overwritten)
RESULTS_ROOT = "/home/p522p287/scratch/CODE/Li-GAN/results/srnet_results"

MODEL = os.environ.get("MODEL", "DiffHide-Global")
if MODEL not in DATA_FOLDERS:
    sys.exit(f"Unknown MODEL '{MODEL}'. Choose one of: {list(DATA_FOLDERS)}")
DATA_ROOT = DATA_FOLDERS[MODEL]

# name -> folder containing cover/ and stego/
TEST_SETS = {
    "test": os.path.join(DATA_ROOT, "test"),
    # Optional cross-dataset test, e.g. the DIV2K containers:
    # "div2k": "/home/p522p287/scratch/CODE/Li-GAN/training/new_hiding_and_revealing_network_global_imagenet_lensless__v3_global/evaluation/srnet_png/div2k",
}

OUTPUT_ROOT = RESULTS_ROOT
RUN_NAME    = MODEL
RUN_DIR     = os.path.join(OUTPUT_ROOT, RUN_NAME)

# "best" = lowest validation loss (RUN_DIR/best.pt); an integer = that epoch
CHECKPOINT = "best"

IMAGE_EXT       = "png"
TEST_BATCH_SIZE = 40        # total images per batch (half cover, half stego)
SCALE_TO_UNIT   = True      # match transforms.ToTensor() used in training
RGB_TO_GRAY     = "mean"    # must match what dataset.py does: "mean" or "luma"
BOOTSTRAP       = 2000      # resamples for the AUC 95% interval
# ──────────────────────────────────────────────────────────


def find_checkpoint():
    if CHECKPOINT == "best":
        p = os.path.join(RUN_DIR, "best.pt")
        if os.path.isfile(p):
            return p
        sys.exit(f"Checkpoint not found: {p}")
    # saver() may write either checkpoints/net_N.pt or checkpointsnet_N.pt
    name = f"net_{int(CHECKPOINT)}.pt"
    hits = [p for p in glob(os.path.join(RUN_DIR, "**", f"*{name}"), recursive=True)]
    hits += glob(os.path.join(RUN_DIR, f"*{name}"))
    if not hits:
        sys.exit(f"No checkpoint ending in {name} under {RUN_DIR}")
    return sorted(set(hits))[0]


def load_gray(path):
    """Load an image as a 2-D float array, matching the training scale."""
    img = io.imread(path)
    if img.ndim == 3:
        img = img[:, :, :3]
        if RGB_TO_GRAY == "luma":
            img = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
        else:
            img = np.mean(img, axis=2)
    img = img.astype(np.float32)
    if SCALE_TO_UNIT:
        img = img / 255.0
    return img


def bootstrap_auc(pc, ps, n_boot, seed=0):
    """95% interval for AUC, resampling pairs."""
    rng = np.random.default_rng(seed)
    n = len(pc)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        y = np.r_[np.zeros(n), np.ones(n)]
        p = np.r_[pc[idx], ps[idx]]
        if p.std() == 0:
            continue
        f, t, _ = roc_curve(y, p)
        vals.append(auc(f, t))
    if not vals:
        return float("nan"), float("nan")
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def test_one(model, name, root):
    cover_dir, stego_dir = os.path.join(root, "cover"), os.path.join(root, "stego")
    cover_names = sorted(glob(f"{cover_dir}/*.{IMAGE_EXT}"))
    stego_names = sorted(glob(f"{stego_dir}/*.{IMAGE_EXT}"))
    if not cover_names or not stego_names:
        print(f"[SKIP] {name}: no .{IMAGE_EXT} images under {root}")
        return None

    # pair by file name, not by position
    cmap = {os.path.basename(p): p for p in cover_names}
    smap = {os.path.basename(p): p for p in stego_names}
    common = sorted(set(cmap) & set(smap))
    if len(common) != len(cover_names) or len(common) != len(stego_names):
        print(f"[WARN] {name}: {len(cover_names)} covers, {len(stego_names)} stegos, "
              f"{len(common)} matched by name.")
    cover_names = [cmap[k] for k in common]
    stego_names = [smap[k] for k in common]
    n_pairs = len(common)

    print("-" * 66)
    print(f"{name}: {root}  ({n_pairs} pairs)")

    half = TEST_BATCH_SIZE // 2
    all_labels, all_probs = [], []
    correct = total = 0

    with torch.no_grad():
        for start in range(0, n_pairs, half):
            cov_b = cover_names[start:start + half]
            stg_b = stego_names[start:start + half]
            m = len(cov_b)
            paths = cov_b + stg_b
            labels = [0] * m + [1] * m

            first = load_gray(paths[0])
            h, w = first.shape
            images = torch.zeros((len(paths), 1, h, w), dtype=torch.float32)
            images[0, 0] = torch.from_numpy(first)
            for i, p in enumerate(paths[1:], start=1):
                images[i, 0] = torch.from_numpy(load_gray(p))

            images = images.cuda()
            labels_t = torch.tensor(labels, dtype=torch.long).cuda()

            outputs = model(images)
            pred = outputs.data.max(1)[1]
            correct += pred.eq(labels_t.data).sum().item()
            total += labels_t.size(0)

            probs = torch.softmax(outputs, dim=1)
            all_labels.append(labels_t.cpu().numpy())
            all_probs.append(probs[:, 1].cpu().numpy())

    y = np.concatenate(all_labels)
    p = np.concatenate(all_probs)
    pc, ps = p[y == 0], p[y == 1]

    fpr, tpr, _ = roc_curve(y, p)
    roc_auc = auc(fpr, tpr)
    pe = float(np.min(0.5 * (fpr + 1 - tpr)))
    accuracy = 100.0 * correct / total
    lo, hi = bootstrap_auc(pc, ps, BOOTSTRAP)
    score_std = float(np.std(p))

    print(f"  accuracy  : {accuracy:.2f}%")
    print(f"  AUC       : {roc_auc:.4f}   95% CI [{lo:.3f}, {hi:.3f}]")
    print(f"  P_E       : {pe:.4f}   (0.5 = chance, 0 = perfect detection)")
    print(f"  score std : {score_std:.6f}")
    if score_std < 1e-4:
        print("  [ERROR] Output scores are constant; do not read this AUC.")

    prefix = os.path.join(RUN_DIR, f"srnet_test_{name}")
    plt.figure(figsize=(6, 5.5))
    plt.plot(fpr, tpr, lw=2, label=f"SRNet (AUC = {roc_auc:.3f}, P_E = {pe:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random guess")
    plt.xlim([0.0, 1.0]); plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title(f"SRNet ROC: {name}")
    plt.legend(loc="lower right"); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(f"{prefix}_roc.png", dpi=150); plt.close()
    np.savetxt(f"{prefix}_roc.csv", np.column_stack([fpr, tpr]),
               delimiter=",", header="FPR,TPR", comments="")
    np.savetxt(f"{prefix}_scores.csv", np.column_stack([y, p]),
               delimiter=",", header="label,prob_stego", comments="")

    return {"test_set": name, "pairs": n_pairs, "accuracy": accuracy / 100.0,
            "auc": roc_auc, "auc_ci_low": lo, "auc_ci_high": hi, "pe": pe,
            "score_std": score_std, "fpr": fpr, "tpr": tpr}


def main():
    if not os.path.isdir(RUN_DIR):
        sys.exit(f"Run folder not found: {RUN_DIR} (train first)")
    chkpt = find_checkpoint()

    model = Srnet().cuda()
    ckpt = torch.load(chkpt)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    print("=" * 66)
    print(f"run        : {RUN_NAME}")
    print(f"checkpoint : {chkpt}")
    if "epoch" in ckpt:
        print(f"epoch      : {ckpt['epoch']}"
              + (f", valid acc {ckpt['valid_accuracy']:.2f}" if "valid_accuracy" in ckpt else ""))
    print("=" * 66)

    results = []
    for name, root in TEST_SETS.items():
        r = test_one(model, name, root)
        if r is not None:
            results.append(r)
    if not results:
        sys.exit("No test set processed.")

    # combined ROC
    plt.figure(figsize=(6, 5.5))
    for r in results:
        plt.plot(r["fpr"], r["tpr"], lw=2,
                 label=f"{r['test_set']} (AUC {r['auc']:.3f}, P_E {r['pe']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1.5)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title(f"SRNet: {os.path.basename(DATA_ROOT.rstrip('/'))}")
    plt.legend(loc="lower right"); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(RUN_DIR, "srnet_test_roc_all.png"), dpi=150); plt.close()

    summary = os.path.join(RUN_DIR, "srnet_test_summary.csv")
    with open(summary, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test_set", "pairs", "auc", "auc_ci_low", "auc_ci_high",
                    "pe", "accuracy", "score_std", "checkpoint"])
        for r in results:
            w.writerow([r["test_set"], r["pairs"], f"{r['auc']:.4f}",
                        f"{r['auc_ci_low']:.4f}", f"{r['auc_ci_high']:.4f}",
                        f"{r['pe']:.4f}", f"{r['accuracy']:.4f}",
                        f"{r['score_std']:.6f}", os.path.basename(chkpt)])

    print("\n" + "=" * 66)
    print(f"{'test set':15s} {'pairs':>6s} {'AUC':>7s} {'95% CI':>16s} {'P_E':>7s} {'acc':>7s}")
    for r in results:
        print(f"{r['test_set']:15s} {r['pairs']:6d} {r['auc']:7.4f} "
              f"[{r['auc_ci_low']:.3f},{r['auc_ci_high']:.3f}] {r['pe']:7.4f} {r['accuracy']:7.4f}")
    print(f"\nsummary : {summary}")
    print("=" * 66)


if __name__ == "__main__":
    main()