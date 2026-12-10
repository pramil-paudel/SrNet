"""This module is used to train the Srnet model.

Trains SRNet on the DiffHide ImageNet cover/stego PNGs exported by
evaluate_v3.py:

    SRC/imagenet/{cover,stego}/NNNNNN.png

Those folders have no train/val/test split, so on first run this script
builds one under SRC/imagenet_split/{train,val,test}/{cover,stego}/ using
symlinks (no copies). A cover and its stego always go to the same split.
Links are renamed 000000.png, 000001.png, ... within each split, matching
the NNNNNN.png layout DatasetLoad was used with before.

test_srnet.py then tests the trained model on SRC/imagenet_split/test
(in-distribution) and on SRC/div2k (cross-dataset).

Earlier fixes kept from the previous revision:
  1. Single optimizer.step() per iteration.
  2. Lossless augmentation only (90-degree rotations and flips).
  3. Dataset size reporting at startup.
  4. Per-epoch CSV of train/valid loss and accuracy.
  5. FRESH_START to ignore old checkpoints.
  6. Overfit check.

The model, loss, and optimizer choice are unchanged.
"""

import csv
import logging
import os
import random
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
    adjust_learning_rate,
    weights_init,
    saver,
)

# ──────────────────────────────────────────────────────────
#  Config — paths and hyperparameters set directly here
# ──────────────────────────────────────────────────────────
SRC = ("/home/p522p287/scratch/CODE/Li-GAN/training/"
       "new_hiding_and_revealing_network_global_imagenet_lensless__v3_global/"
       "evaluation/srnet_png")

# Source pairs (no split) and the split that is built from them
TRAIN_SOURCE = os.path.join(SRC, "imagenet")          # cover/ and stego/
DATA_ROOT    = os.path.join(SRC, "imagenet_split")    # train/ val/ test/

# Split fractions of the ImageNet pairs; the rest is the held-out test split
TRAIN_FRAC = 0.80
VAL_FRAC   = 0.10
SPLIT_SEED = 0

COVER_PATH       = os.path.join(DATA_ROOT, "train", "cover")
STEGO_PATH       = os.path.join(DATA_ROOT, "train", "stego")
VALID_COVER_PATH = os.path.join(DATA_ROOT, "val", "cover")
VALID_STEGO_PATH = os.path.join(DATA_ROOT, "val", "stego")

# Number of PAIRS in each split. None = count the files automatically.
TRAIN_SIZE = None
VAL_SIZE   = None

# ---- Run identity ----
# Outputs live next to the PNGs, inside the evaluation folder of the run.
OUTPUT_ROOT = os.path.join(SRC, "srnet_runs")
RUN_NAME    = "train_imagenet"
RUN_DIR     = os.path.join(OUTPUT_ROOT, RUN_NAME)

# Trailing slash: saver() and the checkpoint loader join with "+"
CHECKPOINTS_DIR = os.path.join(RUN_DIR, "checkpoints") + os.sep

# ---- Training ----
BATCH_SIZE = 8
LR         = 1e-3
NUM_EPOCHS = 100

# ---- Diagnostics ----
FRESH_START = True
AUGMENT = False

CURVE_CSV = os.path.join(RUN_DIR, "training_curves.csv")
LOG_FILE  = os.path.join(RUN_DIR, "training.log")

OVERFIT_TARGET_ACC = 70.0
CHECK_EPOCH = 20
# ──────────────────────────────────────────────────────────

IMG_EXT = (".png", ".pgm", ".jpg", ".jpeg")


def build_split():
    """Create DATA_ROOT/{train,val,test}/{cover,stego} as symlinks into
    TRAIN_SOURCE. Skipped if the split already exists."""
    done_flag = os.path.join(DATA_ROOT, "split_info.txt")
    if os.path.isfile(done_flag):
        print(f"Using existing split: {DATA_ROOT}")
        return

    src_c = os.path.join(TRAIN_SOURCE, "cover")
    src_s = os.path.join(TRAIN_SOURCE, "stego")
    for d in (src_c, src_s):
        if not os.path.isdir(d):
            sys.exit(f"Source folder not found: {d}")

    cov = {f for f in os.listdir(src_c) if f.lower().endswith(IMG_EXT)}
    stg = {f for f in os.listdir(src_s) if f.lower().endswith(IMG_EXT)}
    names = sorted(cov & stg)
    if not names:
        sys.exit(f"No matching cover/stego file names in {TRAIN_SOURCE}")
    if len(names) != len(cov) or len(names) != len(stg):
        print(f"[WARN] {len(cov)} covers, {len(stg)} stegos, {len(names)} matched. "
              "Using matched pairs only.")

    rng = random.Random(SPLIT_SEED)
    rng.shuffle(names)
    n = len(names)
    n_tr = int(round(TRAIN_FRAC * n))
    n_va = int(round(VAL_FRAC * n))
    splits = {
        "train": names[:n_tr],
        "val":   names[n_tr:n_tr + n_va],
        "test":  names[n_tr + n_va:],
    }

    lines = [f"source: {TRAIN_SOURCE}", f"seed: {SPLIT_SEED}",
             "split  new_name  original_name"]
    for split, files in splits.items():
        for sub in ("cover", "stego"):
            os.makedirs(os.path.join(DATA_ROOT, split, sub), exist_ok=True)
        for i, f in enumerate(sorted(files)):
            ext = os.path.splitext(f)[1].lower()
            new = f"{i:06d}{ext}"
            for sub, src in (("cover", src_c), ("stego", src_s)):
                dst = os.path.join(DATA_ROOT, split, sub, new)
                if os.path.lexists(dst):
                    os.remove(dst)
                os.symlink(os.path.join(src, f), dst)
            lines.append(f"{split}  {new}  {f}")

    with open(done_flag, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"Built split in {DATA_ROOT}: "
          f"train {len(splits['train'])}, val {len(splits['val'])}, "
          f"test {len(splits['test'])} pairs")


def _count_pairs(d):
    """Number of images in a split directory, used when *_SIZE is None."""
    if not os.path.isdir(d):
        sys.exit(f"Dataset directory not found: {d}")
    n = len([f for f in os.listdir(d) if f.lower().endswith(IMG_EXT)])
    if n == 0:
        sys.exit(f"No images found in: {d}")
    return n


def build_train_transform(augment: bool):
    """Lossless augmentation only: 90-degree rotations and mirror flips."""
    if not augment:
        return transforms.ToTensor()

    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomChoice([
            transforms.Lambda(lambda im: im),
            transforms.Lambda(lambda im: im.transpose(Image.ROTATE_90)),
            transforms.Lambda(lambda im: im.transpose(Image.ROTATE_180)),
            transforms.Lambda(lambda im: im.transpose(Image.ROTATE_270)),
        ]),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])


def init_curve_csv(path):
    if not os.path.exists(path):
        with open(path, "w", newline="") as f:
            csv.writer(f).writerow(
                ["epoch", "train_loss", "valid_loss",
                 "train_acc", "valid_acc", "lr", "epoch_seconds"]
            )


def append_curve_csv(path, row):
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow(row)


if __name__ == "__main__":

    build_split()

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

    for _c, _s, _name in ((COVER_PATH, STEGO_PATH, "train"),
                          (VALID_COVER_PATH, VALID_STEGO_PATH, "val")):
        _nc, _ns = _count_pairs(_c), _count_pairs(_s)
        if _nc != _ns:
            sys.exit(f"{_name}: cover has {_nc} images but stego has {_ns}.")

    os.makedirs(RUN_DIR, exist_ok=True)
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
        transform=transforms.ToTensor(),
    )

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
    print(f"  source        : {TRAIN_SOURCE}")
    print(f"  split root    : {DATA_ROOT}")
    print(f"  train_size    : {opt.train_size}   val_size: {opt.val_size}")
    print(f"  train pairs   : {len(train_data)}   batches: {len(train_loader)}")
    print(f"  val pairs     : {len(val_data)}   batches: {len(valid_loader)}")
    print(f"  batch size    : {opt.batch_size}  (each batch yields {2*opt.batch_size} images: cover+stego)")
    print(f"  augmentation  : {'lossless 90-deg rotations + flips' if AUGMENT else 'DISABLED'}")
    print(f"  learning rate : {opt.lr}")
    print(f"  epochs        : {opt.num_epochs}")
    print("=" * 66)

    if len(train_loader) <= 1:
        print("\n[WARN] Only one training batch per epoch. Check opt.train_size")
        print("       and the dataset paths.\n")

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
        if FRESH_START:
            print("FRESH_START=True -- ignoring any existing checkpoints.")
        else:
            print("No checkpoints found!!, Retraining started... ")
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
    print("training loss must fall clearly below this for learning to be happening\n")

    for epoch in range(START_EPOCH, opt.num_epochs + 1):
        training_loss = []
        training_accuracy = []
        validation_loss = []
        validation_accuracy = []

        model.train()
        st_time = time.time()
        adjust_learning_rate(optimizer, epoch)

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

            sys.stdout.write(
                f"\r Epoch:{epoch}/{opt.num_epochs}"
                f" Batch:{i+1}/{len(train_loader)}"
                f" Loss:{training_loss[-1]:.4f}"
                f" Acc:{training_accuracy[-1]:.2f}"
                f" LR:{optimizer.param_groups[0]['lr']:.6f}"
            )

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
            f"({epoch_seconds:.1f}s)"
        )
        print("\n", message)
        logging.info(message)

        append_curve_csv(CURVE_CSV, [
            epoch, avg_train_loss, avg_valid_loss,
            avg_train_acc, avg_valid_acc,
            optimizer.param_groups[0]["lr"], epoch_seconds,
        ])

        if epoch == CHECK_EPOCH and best_train_acc < OVERFIT_TARGET_ACC:
            print("\n" + "!" * 66)
            print(f"[DIAGNOSTIC] After {CHECK_EPOCH} epochs, best training accuracy is")
            print(f"  {best_train_acc:.2f}% -- below {OVERFIT_TARGET_ACC:.0f}%. The network is not")
            print("  fitting the training data. Check the learning rate, what")
            print("  dataset.py does with 128x128 RGB input, and cover/stego pairing.")
            print("!" * 66 + "\n")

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

        # Also keep the checkpoint with the lowest validation loss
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