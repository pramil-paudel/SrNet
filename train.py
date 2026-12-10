"""This module is used to train the Srnet model.

Trains SRNet on DiffHide containers already split into folders:

    DATA_ROOT/train/{cover,stego}/
    DATA_ROOT/validation/{cover,stego}/
    DATA_ROOT/test/{cover,stego}/        (used by test.py only)

Cover and stego files must have the same names in each split.

Changes from the previous version:
  - No split is built; the train/validation/test folders are used directly.
  - Learning-rate schedule set here (LR_DROP_EPOCHS) instead of
    utils.adjust_learning_rate, which divided the rate by 10 every 30 epochs.
  - One results folder per model: RESULTS_ROOT/<MODEL>.
    A folder that already has results is never overwritten.
    run_config.txt records the settings.
  - RGB PNGs are converted to one-channel gray (channel mean, kept as float)
    inside the transform, because the model takes a single channel.

Kept: single optimizer.step(), lossless augmentation option, size reporting,
per-epoch CSV, FRESH_START, overfit check, best.pt by validation loss.
The model, loss, and optimizer are unchanged.
"""

import csv
import logging
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset import dataset
from opts.options import arguments
from model.model import Srnet
from utils.utils import (
    latest_checkpoint,
    weights_init,
    saver,
)

# ──────────────────────────────────────────────────────────
#  Config — paths and hyperparameters set directly here
# ──────────────────────────────────────────────────────────
# One entry per model: name -> data folder with {train,validation,test}/{cover,stego}.
# Choose the model per job:  MODEL=TRPSteg-L python3 train.py
DATA_FOLDERS = {
    "DiffHide-Global": "/home/p522p287/scratch/CODE/Li-GAN/results/coco_steganalysis_207807/DiffHide-Global",
    "DiffHide-Swin":   "/home/p522p287/scratch/CODE/Li-GAN/results/coco_steganalysis_207807/DiffHide-Swin",
    "TRPSteg-L":       "/home/p522p287/scratch/CODE/Li-GAN/results/coco_steganalysis_207807/TRPSteg-L",
}
# Results: RESULTS_ROOT/<MODEL>/  (one folder per model, never overwritten)
RESULTS_ROOT = "/home/p522p287/scratch/CODE/Li-GAN/results/srnet_results"

MODEL = os.environ.get("MODEL", "DiffHide-Global")
if MODEL not in DATA_FOLDERS:
    sys.exit(f"Unknown MODEL '{MODEL}'. Choose one of: {list(DATA_FOLDERS)}")
DATA_ROOT = DATA_FOLDERS[MODEL]

TRAIN_DIR = os.path.join(DATA_ROOT, "train")
VALID_DIR = os.path.join(DATA_ROOT, "validation")

COVER_PATH       = os.path.join(TRAIN_DIR, "cover")
STEGO_PATH       = os.path.join(TRAIN_DIR, "stego")
VALID_COVER_PATH = os.path.join(VALID_DIR, "cover")
VALID_STEGO_PATH = os.path.join(VALID_DIR, "stego")

# Number of PAIRS in each split. None = count the files automatically.
TRAIN_SIZE = None
VAL_SIZE   = None

# ---- Run identity ----
OUTPUT_ROOT = RESULTS_ROOT
RUN_NAME    = MODEL
RUN_DIR     = os.path.join(OUTPUT_ROOT, RUN_NAME)

# Trailing slash: saver() and the checkpoint loader join with "+"
CHECKPOINTS_DIR = os.path.join(RUN_DIR, "checkpoints") + os.sep

# ---- Training ----
BATCH_SIZE = 8
LR         = 1e-3
NUM_EPOCHS = 100
LR_DROP_EPOCHS = [70, 90]   # learning rate x0.1 at each of these epochs

# ---- Diagnostics ----
FRESH_START = True
AUGMENT = False

CURVE_CSV = os.path.join(RUN_DIR, "training_curves.csv")
LOG_FILE  = os.path.join(RUN_DIR, "training.log")

OVERFIT_TARGET_ACC = 70.0
CHECK_EPOCH = 20
# ──────────────────────────────────────────────────────────

IMG_EXT = (".png", ".pgm", ".jpg", ".jpeg")


def set_learning_rate(optimizer, epoch):
    """LR for this epoch: LR, then x0.1 at each epoch in LR_DROP_EPOCHS."""
    lr = LR * (0.1 ** sum(epoch >= e for e in LR_DROP_EPOCHS))
    for g in optimizer.param_groups:
        g["lr"] = lr


def _count_pairs(d):
    """Number of images in a split directory, used when *_SIZE is None."""
    if not os.path.isdir(d):
        sys.exit(f"Dataset directory not found: {d}")
    n = len([f for f in os.listdir(d) if f.lower().endswith(IMG_EXT)])
    if n == 0:
        sys.exit(f"No images found in: {d}")
    return n


def _check_names(cdir, sdir, name):
    """Cover and stego must contain the same file names."""
    c = {f for f in os.listdir(cdir) if f.lower().endswith(IMG_EXT)}
    s = {f for f in os.listdir(sdir) if f.lower().endswith(IMG_EXT)}
    if c != s:
        sys.exit(f"{name}: cover and stego file names differ "
                 f"({len(c)} covers, {len(s)} stegos, {len(c & s)} common).")


class ToGrayTensor:
    """RGB or gray image (numpy array or PIL) -> float tensor (1, H, W) in [0, 1].

    RGB is converted by the unweighted channel mean, kept as float so that
    +/-1 changes in a single channel are not rounded away. test.py uses the
    same conversion (RGB_TO_GRAY = "mean").

    With augment=True, applies a random 90-degree rotation and horizontal
    flip (lossless: pixel positions are permuted, not resampled).
    """

    def __init__(self, augment=False):
        self.augment = augment

    def __call__(self, img):
        a = np.asarray(img)
        if a.ndim == 3:
            a = a[:, :, :3].astype(np.float32).mean(axis=2)
        a = a.astype(np.float32)
        if a.max() > 1.0:
            a = a / 255.0
        if self.augment:
            a = np.rot90(a, np.random.randint(4))
            if np.random.rand() < 0.5:
                a = a[:, ::-1]
        return torch.from_numpy(np.ascontiguousarray(a)).unsqueeze(0)


def build_train_transform(augment: bool):
    return ToGrayTensor(augment=augment)


def build_eval_transform():
    return ToGrayTensor(augment=False)


def init_curve_csv(path):
    with open(path, "w", newline="") as f:
        csv.writer(f).writerow(
            ["epoch", "train_loss", "valid_loss",
             "train_acc", "valid_acc", "lr", "epoch_seconds"]
        )


def append_curve_csv(path, row):
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow(row)


if __name__ == "__main__":

    for d in (COVER_PATH, STEGO_PATH, VALID_COVER_PATH, VALID_STEGO_PATH):
        if not os.path.isdir(d):
            sys.exit(f"Folder not found: {d}\nSet DATA_ROOT at the top of train.py.")
    _check_names(COVER_PATH, STEGO_PATH, "train")
    _check_names(VALID_COVER_PATH, VALID_STEGO_PATH, "validation")

    opt = arguments()
    opt.cover_path       = COVER_PATH
    opt.stego_path       = STEGO_PATH
    opt.valid_cover_path = VALID_COVER_PATH
    opt.valid_stego_path = VALID_STEGO_PATH
    opt.checkpoints_dir  = CHECKPOINTS_DIR
    opt.batch_size       = BATCH_SIZE
    opt.lr               = LR
    opt.num_epochs       = NUM_EPOCHS

    opt.train_size = TRAIN_SIZE if TRAIN_SIZE is not None else _count_pairs(COVER_PATH)
    opt.val_size   = VAL_SIZE   if VAL_SIZE   is not None else _count_pairs(VALID_COVER_PATH)

    if os.path.exists(CURVE_CSV):
        sys.exit(f"Run folder already has results: {RUN_DIR}\n"
                 "Rename or move it to rerun this model; nothing was overwritten.")
    os.makedirs(RUN_DIR, exist_ok=True)
    with open(os.path.join(RUN_DIR, "run_config.txt"), "w") as fh:
        fh.write(f"data_root: {DATA_ROOT}\nrun_name: {RUN_NAME}\n"
                 f"batch_size: {BATCH_SIZE}\nlr: {LR}\nlr_drop_epochs: {LR_DROP_EPOCHS}\n"
                 f"epochs: {NUM_EPOCHS}\naugment: {AUGMENT}\ninput: gray (RGB channel mean)\n"
                 f"started: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    logging.basicConfig(
        filename=LOG_FILE,
        format="%(asctime)s %(message)s",
        level=logging.DEBUG,
        force=True,
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    train_data = dataset.DatasetLoad(
        opt.cover_path,
        opt.stego_path,
        opt.train_size,
        transform=build_train_transform(AUGMENT),
    )

    val_data = dataset.DatasetLoad(
        opt.valid_cover_path,
        opt.valid_stego_path,
        opt.val_size,
        transform=build_eval_transform(),
    )

    # Check what actually reaches the network
    _s = train_data[0]
    print(f"  sample tensor : cover {tuple(_s['cover'].shape)}, "
          f"range [{float(_s['cover'].min()):.3f}, {float(_s['cover'].max()):.3f}], "
          f"mean |stego-cover| {float((_s['stego'] - _s['cover']).abs().mean()) * 255:.3f} levels",
          flush=True)
    if float((_s["stego"] - _s["cover"]).abs().max()) == 0:
        print("[WARN] first training pair is identical after loading.")

    train_loader = DataLoader(train_data, batch_size=opt.batch_size, shuffle=True)
    valid_loader = DataLoader(val_data, batch_size=opt.batch_size, shuffle=False)

    print("=" * 66)
    print("RUN")
    print(f"  run name      : {RUN_NAME}")
    print(f"  outputs       : {RUN_DIR}")
    print(f"  checkpoints   : {opt.checkpoints_dir}")
    print(f"  curves        : {CURVE_CSV}")
    print("-" * 66)
    print("DATA")
    print(f"  root          : {DATA_ROOT}")
    print(f"  train_size    : {opt.train_size}   val_size: {opt.val_size}")
    print(f"  train pairs   : {len(train_data)}   batches: {len(train_loader)}")
    print(f"  val pairs     : {len(val_data)}   batches: {len(valid_loader)}")
    print(f"  batch size    : {opt.batch_size}  (each batch yields {2*opt.batch_size} images: cover+stego)")
    print(f"  augmentation  : {'lossless 90-deg rotations + flips' if AUGMENT else 'DISABLED'}")
    print(f"  learning rate : {opt.lr}, x0.1 at epochs {LR_DROP_EPOCHS}")
    print(f"  epochs        : {opt.num_epochs}")
    print("=" * 66, flush=True)

    model = Srnet()
    model = model.apply(weights_init)
    model.to(device)

    loss_fn = nn.NLLLoss()
    optimizer = torch.optim.Adamax(
        model.parameters(),
        lr=opt.lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0,
    )

    check_point = None if FRESH_START else latest_checkpoint()
    if not check_point:
        START_EPOCH = 1
        os.makedirs(opt.checkpoints_dir, exist_ok=True)
        print("FRESH_START=True -- ignoring any existing checkpoints." if FRESH_START
              else "No checkpoints found!!, Retraining started... ")
    else:
        pth = opt.checkpoints_dir + "net_" + str(check_point) + ".pt"
        ckpt = torch.load(pth)
        START_EPOCH = ckpt["epoch"] + 1
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        print("Model Loaded from epoch " + str(START_EPOCH) + "..")

    init_curve_csv(CURVE_CSV)
    best_train_acc = 0.0
    best_valid_loss = float("inf")
    best_epoch = 0

    print(f"\nchance-level loss (ln 2) = {np.log(2):.5f}")
    print("training loss must fall clearly below this for learning to be happening\n",
          flush=True)

    for epoch in range(START_EPOCH, opt.num_epochs + 1):
        training_loss = []
        training_accuracy = []
        validation_loss = []
        validation_accuracy = []

        model.train()
        st_time = time.time()
        set_learning_rate(optimizer, epoch)

        for i, train_batch in enumerate(train_loader):
            cover = train_batch["cover"].to(device)
            stego = train_batch["stego"].to(device)
            label_0 = train_batch["label"][0].to(device)
            label_1 = train_batch["label"][1].to(device)

            images = torch.cat((cover, stego), 0).to(device, dtype=torch.float)
            labels = torch.cat((label_0, label_1), 0).to(device, dtype=torch.long)

            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimizer.step()

            training_loss.append(loss.item())
            prediction = outputs.data.max(1)[1]
            accuracy = prediction.eq(labels.data).sum() * 100.0 / labels.size()[0]
            training_accuracy.append(accuracy.item())

        end_time = time.time()

        model.eval()
        with torch.no_grad():
            for i, val_batch in enumerate(valid_loader):
                images = torch.cat((val_batch["cover"], val_batch["stego"]), 0)
                labels = torch.cat((val_batch["label"][0], val_batch["label"][1]), 0)
                images = images.to(device, dtype=torch.float)
                labels = labels.to(device, dtype=torch.long)

                outputs = model(images)
                loss = loss_fn(outputs, labels)
                validation_loss.append(loss.item())
                prediction = outputs.data.max(1)[1]
                accuracy = prediction.eq(labels.data).sum() * 100.0 / labels.size()[0]
                validation_accuracy.append(accuracy.item())

        avg_train_loss = sum(training_loss) / len(training_loss)
        avg_valid_loss = sum(validation_loss) / len(validation_loss)
        avg_train_acc = sum(training_accuracy) / len(training_accuracy)
        avg_valid_acc = sum(validation_accuracy) / len(validation_accuracy)
        epoch_seconds = end_time - st_time

        best_train_acc = max(best_train_acc, avg_train_acc)

        message = (
            f"Epoch: {epoch}. "
            f"Train Loss:{avg_train_loss:.5f}. "
            f"Valid Loss:{avg_valid_loss:.5f}. "
            f"Train Acc:{avg_train_acc:.2f} "
            f"Valid Acc:{avg_valid_acc:.2f} "
            f"LR:{optimizer.param_groups[0]['lr']:.0e} "
            f"({epoch_seconds:.1f}s)"
        )
        print(message, flush=True)
        logging.info(message)

        append_curve_csv(CURVE_CSV, [
            epoch, avg_train_loss, avg_valid_loss,
            avg_train_acc, avg_valid_acc,
            optimizer.param_groups[0]["lr"], epoch_seconds,
        ])

        if epoch == CHECK_EPOCH and best_train_acc < OVERFIT_TARGET_ACC:
            print("\n" + "!" * 66)
            print(f"[DIAGNOSTIC] After {CHECK_EPOCH} epochs, best training accuracy is "
                  f"{best_train_acc:.2f}%, below {OVERFIT_TARGET_ACC:.0f}%.")
            print("  The detector is not fitting the training data yet.")
            print("!" * 66 + "\n", flush=True)

        state = {
            "epoch": epoch,
            "opt": opt,
            "train_loss": avg_train_loss,
            "valid_loss": avg_valid_loss,
            "train_accuracy": avg_train_acc,
            "valid_accuracy": avg_valid_acc,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "lr": optimizer.param_groups[0]["lr"],
        }

        saver(state, opt.checkpoints_dir, epoch)

        if avg_valid_loss < best_valid_loss:
            best_valid_loss = avg_valid_loss
            best_epoch = epoch
            torch.save(state, os.path.join(RUN_DIR, "best.pt"))

    print("\n" + "=" * 66)
    print("SUMMARY")
    print(f"  best training accuracy : {best_train_acc:.2f}%")
    print(f"  best valid loss        : {best_valid_loss:.5f} at epoch {best_epoch}")
    print(f"  final train loss       : {avg_train_loss:.5f}  (chance = {np.log(2):.5f})")
    print(f"  final valid loss       : {avg_valid_loss:.5f}")
    print(f"  best checkpoint        : {os.path.join(RUN_DIR, 'best.pt')}")
    print(f"  curves written to      : {CURVE_CSV}")
    if best_train_acc < OVERFIT_TARGET_ACC:
        print("\n  Training accuracy never rose meaningfully above chance.")
        print("  This run does NOT support any conclusion about detectability.")
    else:
        print("\n  Detector fit the training data. Validation behaviour is meaningful.")
    print("=" * 66)