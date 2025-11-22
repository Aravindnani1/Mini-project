import os
import random
from collections import Counter
import torch
import pandas as pd
from torch.utils.data import Subset
from torchvision import datasets, transforms
from cnn.cnn import CNN
from cnn.train_cnn import train_net


def train_model(
    patches_dir='patches_casia_with_rot',
    epochs=2,
    lr=0.0001,
    batch_size=16,
    max_samples_per_class=None,
    subset_seed=42,
    optimizer_name='adam',
    weight_decay=5e-4,
    scheduler_step=10,
    scheduler_gamma=0.9
):
    """Train a short model on extracted patches to validate pipeline.
    Saves small checkpoint and CSVs locally.

    Args:
        patches_dir: Folder that follows ImageFolder layout (class subdirectories).
        epochs: Number of training epochs.
        lr: Optimizer learning rate.
        batch_size: Mini-batch size for the DataLoader.
        max_samples_per_class: Optional cap on samples per class to speed up quick runs.
        subset_seed: Seed to keep the subset deterministic when sampling.
    optimizer_name: Optimizer to use (adam, adamw, sgd).
    weight_decay: L2 regularization factor for the optimizer.
    scheduler_step: StepLR step size in epochs.
    scheduler_gamma: StepLR decay factor.
    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose([
        transforms.RandomResizedCrop(128, scale=(0.85, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    data = datasets.ImageFolder(root=patches_dir, transform=transform)
    classes = data.classes

    # Optionally subsample a balanced subset per class for faster experimentation.
    targets_for_weights = list(data.targets)
    if max_samples_per_class is not None:
        rng = random.Random(subset_seed)
        selected_indices = []
        for class_idx in range(len(classes)):
            class_indices = [i for i, target in enumerate(data.targets) if target == class_idx]
            rng.shuffle(class_indices)
            selected_indices.extend(class_indices[:max_samples_per_class])
        selected_indices.sort()
        targets_for_weights = [data.targets[i] for i in selected_indices]
        data = Subset(data, selected_indices)

    # compute class weights for balanced training
    class_counts = Counter(targets_for_weights)
    class_weights = []
    total = sum(class_counts.values())
    num_classes = len(classes)
    for class_idx in range(num_classes):
        count = class_counts.get(class_idx, 1)
        class_weights.append(total / (num_classes * count))

    cnn = CNN().to(device)

    epoch_loss, epoch_accuracy = train_net(
        cnn,
        data,
        n_epochs=epochs,
        learning_rate=lr,
        batch_size=batch_size,
        optimizer_name=optimizer_name,
        class_weights=class_weights,
        weight_decay=weight_decay,
        scheduler_step=scheduler_step,
        scheduler_gamma=scheduler_gamma
    )

    # save small outputs under repository data directory
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    data_root = os.path.join(repo_root, 'data')
    loss_dir = os.path.join(data_root, 'output', 'loss_function')
    acc_dir = os.path.join(data_root, 'output', 'accuracy')
    pt_dir = os.path.join(data_root, 'output', 'pre_trained_cnn')
    os.makedirs(loss_dir, exist_ok=True)
    os.makedirs(acc_dir, exist_ok=True)
    os.makedirs(pt_dir, exist_ok=True)
    pd.DataFrame(epoch_loss).to_csv(os.path.join(loss_dir, 'quick_loss.csv'))
    pd.DataFrame(epoch_accuracy).to_csv(os.path.join(acc_dir, 'quick_accuracy.csv'))
    torch.save(cnn.state_dict(), os.path.join(pt_dir, 'quick_CASIA2.pt'))

    return epoch_loss, epoch_accuracy
