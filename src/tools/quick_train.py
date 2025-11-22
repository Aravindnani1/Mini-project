import sys
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)

from model_training import train_model


def main():
    repo_root = os.path.abspath(os.path.join(ROOT, '..'))
    casia_patches = os.path.join(repo_root, 'my_patches_casia')
    default_patches = os.path.join(repo_root, 'my_patches')
    patches_dir = casia_patches if os.path.isdir(casia_patches) else default_patches
    epochs = int(os.environ.get('QUICK_TRAIN_EPOCHS', '2'))
    batch_size = int(os.environ.get('QUICK_TRAIN_BATCH', '16'))
    lr = float(os.environ.get('QUICK_TRAIN_LR', '0.0001'))
    optimizer = os.environ.get('QUICK_TRAIN_OPTIMIZER', 'adam')
    weight_decay = float(os.environ.get('QUICK_TRAIN_WEIGHT_DECAY', '0.0005'))
    sched_step = int(os.environ.get('QUICK_TRAIN_SCHED_STEP', '10'))
    sched_gamma = float(os.environ.get('QUICK_TRAIN_SCHED_GAMMA', '0.9'))
    print('Using patches dir:', patches_dir)
    print(f'Epochs={epochs} Batch={batch_size} LR={lr} Optimizer={optimizer} WeightDecay={weight_decay}')
    print(f'StepLR step={sched_step} gamma={sched_gamma}')
    max_samples = os.environ.get('QUICK_TRAIN_MAX_SAMPLES')
    subset = int(max_samples) if max_samples else None
    if subset:
        print(f'Limiting to {subset} samples per class for quick experiment')
    train_model(
        patches_dir=patches_dir,
        epochs=epochs,
        lr=lr,
        batch_size=batch_size,
        max_samples_per_class=subset,
        optimizer_name=optimizer,
        weight_decay=weight_decay,
        scheduler_step=sched_step,
        scheduler_gamma=sched_gamma
    )


if __name__ == '__main__':
    main()
