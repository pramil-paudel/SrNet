"""Test the trained SRNet detectors for all three hiding models.

For each model:
  data       : DATA_FOLDERS[model]/test/{cover,stego}
  checkpoint : the highest-numbered net_<epoch>.pt under RESULTS_ROOT/<model>
               (set CHECKPOINT = "best" to use best.pt instead)
  outputs    : RESULTS_ROOT/<model>/srnet_test_summary.csv, ROC plot/csv, scores

Then writes, in RESULTS_ROOT:
  table7_results.csv   all models in one table
  table7_rows.tex      LaTeX rows for Table 7
  srnet_test_roc_all_models.png

Run:  python3 -u test_all.py            (all three models)
      MODEL=TRPSteg-L python3 test_all.py  (one model)
Grayscale conversion and /255 scaling match train.py.
"""

import csv
import os
import re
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
#  Settings
# ──────────────────────────────────────────────────────────
DATA_FOLDERS = {
    "TRPSteg-L":       "/home/p522p287/scratch/CODE/Li-GAN/results/coco_steganalysis_207807/TRPSteg-L",
    "DiffHide-Swin":   "/home/p522p287/scratch/CODE/Li-GAN/results/coco_steganalysis_207807/DiffHide-Swin",
    "DiffHide-Global": "/home/p522p287/scratch/CODE/Li-GAN/results/coco_steganalysis_207807/DiffHide-Global",
}
RESULTS_ROOT = "/home/p522p287/scratch/CODE/Li-GAN/results/srnet_results"

CHECKPOINT = "last"         # "last" = highest net_<epoch>.pt, "best" = best.pt
TEST_SPLIT = "test"
IMAGE_EXT = "png"
TEST_BATCH_SIZE = 40        # images per batch (half cover, half stego)
RGB_TO_GRAY = "mean"        # same as train.py
BOOTSTRAP = 2000            # resamples for the AUC 95% interval
# ──────────────────────────────────────────────────────────


def find_checkpoint(run_dir):
    if CHECKPOINT == "best":
        p = os.path.join(run_dir, "best.pt")
        if not os.path.isfile(p):
            sys.exit(f"Not found: {p}")
        return p, None
    hits = []
    for p in glob(os.path.join(run_dir, "**", "*.pt"), recursive=True):
        m = re.search(r"net_(\d+)\.pt$", os.path.basename(p))
        if m:
            hits.append((int(m.group(1)), p))
    if not hits:
        sys.exit(f"No net_<epoch>.pt checkpoints under {run_dir}")
    epoch, path = max(hits)
    return path, epoch


def load_gray(path):
    img = io.imread(path)
    if img.ndim == 3:
        img = img[:, :, :3].astype(np.float32)
        if RGB_TO_GRAY == "luma":
            img = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
        else:
            img = img.mean(axis=2)
    return img.astype(np.float32) / 255.0


def bootstrap_auc(pc, ps, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    n = len(pc)
    y = np.r_[np.zeros(n), np.ones(n)]
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        p = np.r_[pc[idx], ps[idx]]
        if p.std() > 0:
            f, t, _ = roc_curve(y, p)
            vals.append(auc(f, t))
    if not vals:
        return float("nan"), float("nan")
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def test_model(name, device):
    data_root = DATA_FOLDERS[name]
    run_dir = os.path.join(RESULTS_ROOT, name)
    if not os.path.isdir(run_dir):
        sys.exit(f"Run folder not found: {run_dir}")
    ckpt_path, epoch = find_checkpoint(run_dir)

    model = Srnet().to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    cdir = os.path.join(data_root, TEST_SPLIT, "cover")
    sdir = os.path.join(data_root, TEST_SPLIT, "stego")
    cmap = {os.path.basename(p): p for p in glob(f"{cdir}/*.{IMAGE_EXT}")}
    smap = {os.path.basename(p): p for p in glob(f"{sdir}/*.{IMAGE_EXT}")}
    names = sorted(set(cmap) & set(smap))
    if not names:
        sys.exit(f"No matching test pairs in {cdir} / {sdir}")
    if len(names) != len(cmap) or len(names) != len(smap):
        print(f"[WARN] {name}: {len(cmap)} covers, {len(smap)} stegos, {len(names)} matched")

    print("=" * 66)
    print(f"model      : {name}")
    print(f"checkpoint : {ckpt_path}" + (f"  (epoch {epoch})" if epoch else ""))
    print(f"test pairs : {len(names)}  ({cdir})")

    half = TEST_BATCH_SIZE // 2
    labels, probs = [], []
    with torch.no_grad():
        for s in range(0, len(names), half):
            b = names[s:s + half]
            paths = [cmap[n] for n in b] + [smap[n] for n in b]
            x = torch.from_numpy(np.stack([load_gray(p) for p in paths])).unsqueeze(1).to(device)
            out = model(x)
            probs.append(torch.softmax(out, 1)[:, 1].cpu().numpy())
            labels.append(np.r_[np.zeros(len(b)), np.ones(len(b))])
    y, p = np.concatenate(labels), np.concatenate(probs)
    pc, ps = p[y == 0], p[y == 1]

    fpr, tpr, _ = roc_curve(y, p)
    r = {
        "model": name, "pairs": len(names), "epoch": epoch,
        "accuracy": float(((p >= 0.5) == (y == 1)).mean()),
        "auc": float(auc(fpr, tpr)),
        "pe": float(np.min(0.5 * (fpr + 1 - tpr))),
        "score_std": float(p.std()),
        "checkpoint": os.path.basename(ckpt_path),
        "fpr": fpr, "tpr": tpr,
    }
    r["auc_ci_low"], r["auc_ci_high"] = bootstrap_auc(pc, ps, BOOTSTRAP)

    print(f"accuracy   : {100 * r['accuracy']:.2f}%")
    print(f"AUC        : {r['auc']:.4f}  95% CI [{r['auc_ci_low']:.3f}, {r['auc_ci_high']:.3f}]")
    print(f"P_E        : {r['pe']:.4f}  (0.5 = chance)")
    if r["score_std"] < 1e-4:
        print("[ERROR] constant output scores; this result is not valid")

    # per-model outputs
    prefix = os.path.join(run_dir, f"srnet_test_{TEST_SPLIT}")
    np.savetxt(f"{prefix}_scores.csv", np.c_[y, p], delimiter=",", header="label,prob_stego", comments="")
    np.savetxt(f"{prefix}_roc.csv", np.c_[fpr, tpr], delimiter=",", header="FPR,TPR", comments="")
    with open(os.path.join(run_dir, "srnet_test_summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["test_set", "pairs", "auc", "auc_ci_low", "auc_ci_high", "pe", "accuracy", "score_std", "checkpoint"])
        w.writerow([TEST_SPLIT, r["pairs"], f"{r['auc']:.4f}", f"{r['auc_ci_low']:.4f}", f"{r['auc_ci_high']:.4f}",
                    f"{r['pe']:.4f}", f"{r['accuracy']:.4f}", f"{r['score_std']:.6f}", r["checkpoint"]])
    return r


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    one = os.environ.get("MODEL")
    models = [one] if one else list(DATA_FOLDERS)
    for m in models:
        if m not in DATA_FOLDERS:
            sys.exit(f"Unknown MODEL '{m}'. Choose one of: {list(DATA_FOLDERS)}")

    results = [test_model(m, device) for m in models]

    # combined outputs
    with open(os.path.join(RESULTS_ROOT, "table7_results.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "pairs", "checkpoint", "accuracy_pct", "auc", "auc_ci_low", "auc_ci_high", "pe"])
        for r in results:
            w.writerow([r["model"], r["pairs"], r["checkpoint"], f"{100 * r['accuracy']:.2f}",
                        f"{r['auc']:.4f}", f"{r['auc_ci_low']:.4f}", f"{r['auc_ci_high']:.4f}", f"{r['pe']:.4f}"])

    short = {"TRPSteg-L": "TRPSteg-L", "DiffHide-Swin": "DH-Swin", "DiffHide-Global": "DH-Global"}
    rows = [f"{short[r['model']]:10s} & {100 * r['accuracy']:.2f} & {r['auc']:.3f} "
            f"[{r['auc_ci_low']:.3f}, {r['auc_ci_high']:.3f}] & {r['pe']:.3f} \\\\" for r in results]
    with open(os.path.join(RESULTS_ROOT, "table7_rows.tex"), "w") as f:
        f.write("\n".join(rows) + "\n")

    plt.figure(figsize=(5.5, 5))
    for r in results:
        plt.plot(r["fpr"], r["tpr"], lw=2, label=f"{r['model']} (AUC {r['auc']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("SRNet, held-out COCO test pairs"); plt.legend(loc="lower right")
    plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_ROOT, "srnet_test_roc_all_models.png"), dpi=150); plt.close()

    print("\n" + "=" * 66)
    print(f"{'model':16s} {'ckpt':>14s} {'acc %':>7s} {'AUC':>7s} {'95% CI':>16s} {'P_E':>6s}")
    for r in results:
        print(f"{r['model']:16s} {r['checkpoint']:>14s} {100 * r['accuracy']:7.2f} {r['auc']:7.3f} "
              f"[{r['auc_ci_low']:.3f},{r['auc_ci_high']:.3f}] {r['pe']:6.3f}")
    print("\nLaTeX rows for Table 7:")
    print("\n".join(rows))
    print(f"\nSaved in {RESULTS_ROOT}")


if __name__ == "__main__":
    main()