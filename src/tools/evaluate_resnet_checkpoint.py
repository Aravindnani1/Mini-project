"""Evaluate a ResNet checkpoint on a chosen split and report metrics."""

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from typing import Dict, Iterable, List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

# Make sure we can import helpers from the training script if available
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TOOLS_DIR = os.path.abspath(os.path.dirname(__file__))
if TOOLS_DIR not in sys.path:
    sys.path.insert(0, TOOLS_DIR)

try:
    from train_resnet_transfer import build_transforms
except ImportError:
    build_transforms = None

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass
class Metrics:
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    support: int
    confusion_matrix: List[List[int]]


def default_eval_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned ResNet checkpoint.")
    parser.add_argument("--checkpoint", default=os.path.join("data", "output", "pre_trained_cnn", "best_resnet_transfer.pt"), help="Path to the .pt checkpoint.")
    parser.add_argument("--data-dir", default="my_patches_casia", help="Path to ImageFolder dataset.")
    parser.add_argument("--split", choices=["train", "val", "all", "custom"], default="val", help="Which split to evaluate.")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for evaluation.")
    parser.add_argument("--num-workers", type=int, default=0, help="Number of DataLoader workers.")
    parser.add_argument("--custom-indices", default=None, help="Optional path to JSON list of indices when split=custom.")
    parser.add_argument("--output-json", default=None, help="Optional path to save metrics as JSON.")
    parser.add_argument("--device", default=None, help="Force device (cpu or cuda). Default uses checkpoint args/GPU availability.")
    return parser.parse_args()


def load_checkpoint(checkpoint_path: str, device: torch.device) -> Tuple[nn.Module, Dict]:
    ckpt = torch.load(checkpoint_path, map_location=device)
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device)
    model.eval()
    return model, ckpt


def prepare_dataset(
    data_dir: str,
    split: str,
    ckpt: Dict,
    custom_indices_path: str | None,
    transform: transforms.Compose,
) -> Tuple[datasets.ImageFolder, Iterable[int]]:
    dataset = datasets.ImageFolder(root=data_dir, transform=transform)

    split_info = ckpt.get("splits") or {}

    if split == "train":
        indices = split_info.get("train_idx")
    elif split == "val":
        indices = split_info.get("val_idx")
    elif split == "all":
        indices = list(range(len(dataset)))
    else:
        if custom_indices_path is None:
            raise ValueError("custom split requires --custom-indices JSON file")
        with open(custom_indices_path, "r", encoding="utf-8") as fp:
            indices = json.load(fp)

    if indices is None:
        raise ValueError(
            "Requested split unavailable in checkpoint metadata. "
            "Re-run training with the updated trainer to capture split indices or supply --custom-indices."
        )

    return dataset, indices


def run_inference(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[List[int], List[int]]:
    predictions: List[int] = []
    labels: List[int] = []

    with torch.no_grad():
        for images, target in loader:
            images = images.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1).cpu().tolist()
            predictions.extend(preds)
            labels.extend(target.tolist())

    return labels, predictions


def compute_confusion(labels: Iterable[int], preds: Iterable[int], positive_idx: int) -> Tuple[int, int, int, int]:
    tp = fp = tn = fn = 0
    for y_true, y_pred in zip(labels, preds):
        if y_true == positive_idx and y_pred == positive_idx:
            tp += 1
        elif y_true != positive_idx and y_pred == positive_idx:
            fp += 1
        elif y_true != positive_idx and y_pred != positive_idx:
            tn += 1
        else:
            fn += 1
    return tp, fp, tn, fn


def derive_metrics(labels: List[int], preds: List[int], positive_idx: int) -> Metrics:
    tp, fp, tn, fn = compute_confusion(labels, preds, positive_idx)
    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    if precision + recall:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0.0
    confusion = [[tn, fp], [fn, tp]]
    return Metrics(
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1_score=f1,
        support=total,
        confusion_matrix=confusion,
    )


def main() -> None:
    args = parse_args()

    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    transform = default_eval_transform()
    if build_transforms is not None:
        _, eval_tfms = build_transforms()
        transform = eval_tfms

    model, ckpt = load_checkpoint(args.checkpoint, device)

    dataset, indices = prepare_dataset(
        data_dir=args.data_dir,
        split=args.split,
        ckpt=ckpt,
        custom_indices_path=args.custom_indices,
        transform=transform,
    )

    subset = Subset(dataset, indices)
    loader = DataLoader(
        subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    labels, predictions = run_inference(model, loader, device)

    classes = ckpt.get("classes", dataset.classes)
    if len(classes) != 2:
        raise ValueError("This evaluation helper currently expects exactly two classes.")
    positive_idx = dataset.class_to_idx.get(classes[1], 1)

    metrics = derive_metrics(labels, predictions, positive_idx)

    print("Evaluation complete:")
    print(f"  Split: {args.split}")
    print(f"  Samples: {metrics.support}")
    print(f"  Accuracy: {metrics.accuracy * 100:.2f}%")
    print(f"  Precision: {metrics.precision:.4f}")
    print(f"  Recall: {metrics.recall:.4f}")
    print(f"  F1-Score: {metrics.f1_score:.4f}")
    print(f"  Confusion matrix (rows=[neg,pos]): {metrics.confusion_matrix}")

    if args.output_json:
        payload = {
            "checkpoint": os.path.abspath(args.checkpoint),
            "split": args.split,
            "classes": classes,
            "metrics": asdict(metrics),
        }
        with open(args.output_json, "w", encoding="utf-8") as fp:
            json.dump(payload, fp, indent=4)
        print(f"Metrics saved to {args.output_json}")


if __name__ == "__main__":
    main()
