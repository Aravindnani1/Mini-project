"""High-accuracy training script using transfer learning and rich augmentation."""

import argparse
import json
import os
import random
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import OneCycleLR, CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass
class EpochMetrics:
    epoch: int
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune ResNet for binary patch classification.")
    parser.add_argument("--data-dir", default="my_patches_casia", help="Path to ImageFolder dataset.")
    parser.add_argument(
        "--output-dir",
        default=os.path.join("data", "output", "pre_trained_cnn"),
        help="Directory to store checkpoints and metrics.",
    )
    parser.add_argument("--epochs", type=int, default=40, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--learning-rate", type=float, default=2e-4, help="Peak learning rate for OneCycleLR.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay for AdamW.")
    parser.add_argument("--patience", type=int, default=6, help="Early stopping patience (epochs).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--train-ratio", type=float, default=0.85, help="Train split ratio (stratified).")
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader worker processes.")
    parser.add_argument("--use-mixed-precision", action="store_true", help="Enable AMP for faster training.")
    parser.add_argument("--classifier-dropout", type=float, default=0.3, help="Dropout probability before the classifier head.")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Gradient norm clipping value (<=0 disables clipping).")
    parser.add_argument(
        "--scheduler",
        choices=["onecycle", "cosine"],
        default="onecycle",
        help="Learning rate scheduler strategy.",
    )
    parser.add_argument("--cosine-t0", type=int, default=8, help="Initial period (in epochs) for cosine warm restarts.")
    parser.add_argument("--cosine-tmult", type=float, default=1.5, help="Multiplicative factor for cosine warm restarts.")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def stratified_split(targets: List[int], train_ratio: float, seed: int) -> Tuple[List[int], List[int]]:
    rng = np.random.default_rng(seed)
    grouped: Dict[int, List[int]] = {}
    for idx, label in enumerate(targets):
        grouped.setdefault(label, []).append(idx)

    train_idx: List[int] = []
    val_idx: List[int] = []

    for label, indices in grouped.items():
        indices = np.array(indices)
        rng.shuffle(indices)
        split_point = int(len(indices) * train_ratio)
        train_idx.extend(indices[:split_point].tolist())
        val_idx.extend(indices[split_point:].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def build_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    train_tfms = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.75, 1.1), ratio=(0.85, 1.15)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.05),
        transforms.RandomAutocontrast(p=0.2),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.12), ratio=(0.3, 3.3)),
    ])

    eval_tfms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_tfms, eval_tfms


def build_dataloaders(
    data_dir: str,
    batch_size: int,
    train_ratio: float,
    num_workers: int,
    seed: int,
) -> Tuple[datasets.ImageFolder, DataLoader, DataLoader, List[int], List[int]]:
    train_tfms, eval_tfms = build_transforms()
    full_dataset = datasets.ImageFolder(root=data_dir, transform=train_tfms)

    targets = full_dataset.targets
    train_idx, val_idx = stratified_split(targets, train_ratio, seed)

    # Apply evaluation transforms to validation subset by cloning dataset
    eval_dataset = datasets.ImageFolder(root=data_dir, transform=eval_tfms)

    train_subset = Subset(full_dataset, train_idx)
    val_subset = Subset(eval_dataset, val_idx)

    use_cuda = torch.cuda.is_available()
    loader_kwargs = dict(num_workers=num_workers, pin_memory=use_cuda)

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, **loader_kwargs)

    return full_dataset, train_loader, val_loader, train_idx, val_idx


def build_model(device: torch.device, classifier_dropout: float) -> nn.Module:
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    in_features = model.fc.in_features
    head: nn.Module
    if classifier_dropout > 0:
        head = nn.Sequential(
            nn.Dropout(p=classifier_dropout),
            nn.Linear(in_features, 1),
        )
    else:
        head = nn.Linear(in_features, 1)
    model.fc = head
    model = model.to(device)
    return model


def build_optimizer(model: nn.Module, args: argparse.Namespace) -> optim.Optimizer:
    """Always use Adam optimizer as requested."""
    return optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    scheduler,
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler | None,
    scheduler_step: str,
    grad_clip: float,
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    running_correct = 0
    total = 0

    for inputs, labels in train_loader:
        inputs = inputs.to(device)
        labels = labels.to(device).float()

        optimizer.zero_grad()
        if scaler is not None:
            with torch.cuda.amp.autocast():
                outputs = model(inputs).squeeze(1)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            if grad_clip and grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(inputs).squeeze(1)
            loss = criterion(outputs, labels)
            loss.backward()
            if grad_clip and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        if scheduler is not None and scheduler_step == "batch":
            scheduler.step()

    preds = (torch.sigmoid(outputs) >= 0.5).long()
    running_loss += loss.item() * inputs.size(0)
    running_correct += (preds == labels.long()).sum().item()
    total += inputs.size(0)

    epoch_loss = running_loss / total
    epoch_acc = running_correct / total
    return epoch_loss, epoch_acc


def evaluate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    running_loss = 0.0
    running_correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs = inputs.to(device)
            labels = labels.to(device).float()
            outputs = model(inputs).squeeze(1)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * inputs.size(0)
            preds = (torch.sigmoid(outputs) >= 0.5).long()
            running_correct += (preds == labels.long()).sum().item()
            total += inputs.size(0)

    epoch_loss = running_loss / total
    epoch_acc = running_correct / total
    return epoch_loss, epoch_acc


def save_checkpoint(
    output_dir: str,
    model: nn.Module,
    optimizer: optim.Optimizer,
    epoch: int,
    best_acc: float,
    args: argparse.Namespace,
    history: List[EpochMetrics],
    split_info: Dict[str, List[int]],
    classes: List[str],
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    ckpt_path = os.path.join(output_dir, "best_resnet_transfer.pt")
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_acc": best_acc,
            "args": vars(args),
            "classes": classes,
            "splits": split_info,
        },
        ckpt_path,
    )

    history_path = os.path.join(output_dir, "best_resnet_transfer_history.json")
    with open(history_path, "w", encoding="utf-8") as fp:
        json.dump([asdict(h) for h in history], fp, indent=4)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    if not os.path.isdir(args.data_dir):
        raise FileNotFoundError(f"Dataset directory not found: {args.data_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dataset, train_loader, val_loader, train_idx, val_idx = build_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        train_ratio=args.train_ratio,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    print(f"Classes: {dataset.classes}")
    print(f"Train samples: {len(train_idx)} | Val samples: {len(val_idx)}")

    split_info = {"train_idx": train_idx, "val_idx": val_idx}

    model = build_model(device, args.classifier_dropout)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = build_optimizer(model, args)

    scheduler = None
    scheduler_step = "batch"

    if args.scheduler == "onecycle":
        scheduler = OneCycleLR(
            optimizer,
            max_lr=args.learning_rate,
            epochs=args.epochs,
            steps_per_epoch=len(train_loader),
            pct_start=0.15,
            div_factor=10.0,
            final_div_factor=1e3,
        )
        scheduler_step = "batch"
    else:
        t0 = max(1, int(args.cosine_t0))
        tmult = max(1, int(round(args.cosine_tmult)))
        scheduler = CosineAnnealingWarmRestarts(
            optimizer,
            T_0=t0,
            T_mult=tmult,
        )
        scheduler_step = "epoch"

    scaler = torch.cuda.amp.GradScaler() if args.use_mixed_precision and device.type == "cuda" else None

    best_acc = 0.0
    best_epoch = -1
    patience_counter = 0
    history: List[EpochMetrics] = []

    print("Starting training...")
    start_time = time.time()

    for epoch in range(args.epochs):
        epoch_start = time.time()

        train_loss, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scheduler,
            device,
            scaler,
            scheduler_step,
            args.grad_clip,
        )

        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        history.append(
            EpochMetrics(
                epoch=epoch + 1,
                train_loss=train_loss,
                train_acc=train_acc,
                val_loss=val_loss,
                val_acc=val_acc,
            )
        )

        print(
            f"Epoch {epoch + 1:02d}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc * 100:.2f}% | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc * 100:.2f}% | "
            f"Time: {time.time() - epoch_start:.1f}s"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch + 1
            patience_counter = 0
            save_checkpoint(
                args.output_dir,
                model,
                optimizer,
                epoch + 1,
                best_acc,
                args,
                history,
                split_info,
                dataset.classes,
            )
            print(f"  -> Improved validation accuracy to {val_acc * 100:.2f}%, checkpoint saved")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print("Early stopping triggered")
                break

        if scheduler is not None and scheduler_step == "epoch":
            scheduler.step()

    wall_time = time.time() - start_time
    print(f"Training completed in {wall_time / 60:.1f} minutes")
    print(f"Best validation accuracy: {best_acc * 100:.2f}% at epoch {best_epoch}")


if __name__ == "__main__":
    main()
