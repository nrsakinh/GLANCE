import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from dataloader_gazecapture import GazeCaptureDataset
from models_gaze import GazeResNet18


def train_one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    total_loss = 0.0

    for imgs, targets in loader:
        imgs = imgs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        preds = model(imgs)
        loss = loss_fn(preds, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * imgs.size(0)

    return total_loss / len(loader.dataset)


def eval_one_epoch(model, loader, loss_fn, device, thresholds=(3.0, 5.0)):
    """
    Evaluate on a split:
      - avg MSE loss
      - avg L2 distance in camera space
      - accuracy per threshold (fraction of samples with L2 <= threshold)
    """
    model.eval()
    total_loss = 0.0
    total_l2 = 0.0
    total_count = 0

    # counters for each threshold
    thr_hits = [0 for _ in thresholds]

    with torch.no_grad():
        for imgs, targets in loader:
            imgs = imgs.to(device)
            targets = targets.to(device)

            preds = model(imgs)
            loss = loss_fn(preds, targets)
            total_loss += loss.item() * imgs.size(0)

            # L2 distance per sample
            l2_batch = torch.linalg.norm(preds - targets, dim=1)  # [B]
            total_l2 += l2_batch.sum().item()
            total_count += imgs.size(0)

            for i, thr in enumerate(thresholds):
                thr_hits[i] += (l2_batch <= thr).sum().item()

    avg_loss = total_loss / total_count
    avg_l2 = total_l2 / total_count
    accuracies = [hits / total_count for hits in thr_hits]  # between 0 and 1

    return avg_loss, avg_l2, accuracies


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # === Datasets & loaders ===
    train_ds = GazeCaptureDataset(split="train", image_size=224)
    val_ds = GazeCaptureDataset(split="val", image_size=224)

    train_loader = DataLoader(
        train_ds,
        batch_size=64,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=64,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    # === Model, loss, optimizer ===
    model = GazeResNet18(pretrained=True).to(device)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    num_epochs = 30
    thresholds = (3.0, 5.0)  # in XCam/YCam units (often cm)

    # where to save
    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(exist_ok=True)
    ckpt_path = ckpt_dir / "gazecapture_resnet18_xcam_ycam.pth"

    # history for plotting (only for the current run)
    history = {
        "train_loss": [],
        "val_loss": [],
        "val_l2": [],
        "val_acc_3": [],
        "val_acc_5": [],
    }

    best_val_loss = float("inf")
    start_epoch = 1  # <<< default start

    # === RESUME FROM CHECKPOINT IF EXISTS ===
    if ckpt_path.exists():
        print(f"Found existing checkpoint at {ckpt_path}, loading for resume...")
        checkpoint = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        # last finished epoch in the checkpoint
        last_epoch = checkpoint.get("epoch", 0)
        best_val_loss = checkpoint.get("val_loss", float("inf"))
        start_epoch = last_epoch + 1
        print(f"Resuming from epoch {start_epoch} (best_val_loss={best_val_loss:.4f})")
    else:
        print("No existing checkpoint found, starting from scratch.")

    # clamp start_epoch to not exceed num_epochs (just in case)
    if start_epoch > num_epochs:
        print(f"start_epoch ({start_epoch}) > num_epochs ({num_epochs}), nothing to do.")
        return

    # keep track of epoch indices actually run this time (for plotting)
    epoch_indices = []

    for epoch in range(start_epoch, num_epochs + 1):
        print(f"\nEpoch {epoch}/{num_epochs}")
        epoch_indices.append(epoch)

        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device)
        print(f"  Train loss (MSE): {train_loss:.4f}")

        val_loss, val_l2, val_accs = eval_one_epoch(
            model, val_loader, loss_fn, device, thresholds=thresholds
        )
        val_acc_3, val_acc_5 = val_accs

        print(f"  Val loss (MSE):   {val_loss:.4f}")
        print(f"  Val L2 error:     {val_l2:.4f}")
        print(f"  Val acc <= {thresholds[0]}: {val_acc_3*100:.2f}%")
        print(f"  Val acc <= {thresholds[1]}: {val_acc_5*100:.2f}%")

        # save to history (only for this run)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_l2"].append(val_l2)
        history["val_acc_3"].append(val_acc_3)
        history["val_acc_5"].append(val_acc_5)

        # save best (this will overwrite the same ckpt file)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "epoch": epoch,
                    "val_loss": val_loss,
                },
                ckpt_path,
            )
            print(f"  ✅ Saved new best model to {ckpt_path}")

    # === Plot curves (only for epochs run in THIS session) ===
    if epoch_indices:
        # 1) Loss curves
        plt.figure()
        plt.plot(epoch_indices, history["train_loss"], label="Train MSE")
        plt.plot(epoch_indices, history["val_loss"], label="Val MSE")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Train/Val Loss")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("training_loss_gazecapture.png")
        plt.close()

        # 2) Accuracy curves (within thresholds)
        plt.figure()
        plt.plot(
            epoch_indices,
            [a * 100 for a in history["val_acc_3"]],
            label=f"Val acc ≤ {thresholds[0]}",
        )
        plt.plot(
            epoch_indices,
            [a * 100 for a in history["val_acc_5"]],
            label=f"Val acc ≤ {thresholds[1]}",
        )
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy (%)")
        plt.title("Val Accuracy vs Epoch (within error thresholds)")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("training_accuracy_gazecapture.png")
        plt.close()

        print("Saved plots: training_loss_gazecapture.png, training_accuracy_gazecapture.png")
    else:
        print("No epochs were run in this session, no plots produced.")


if __name__ == "__main__":
    main()
