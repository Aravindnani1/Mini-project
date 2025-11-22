import argparse
import os
import random
import sys
from typing import Iterable, List

import torch
from PIL import Image
from torchvision import transforms

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from cnn.cnn import CNN

PATCH_SIZE = 128
CLASS_NAMES = ['fake', 'real']


def _extract_patches(image: Image.Image, patches_per_image: int, rotations: Iterable[int]) -> List[Image.Image]:
    """Derive fixed-size patches plus rotated variants from the source image."""
    width, height = image.size
    patches: List[Image.Image] = []

    if width < PATCH_SIZE or height < PATCH_SIZE:
        patches.append(image.resize((PATCH_SIZE, PATCH_SIZE), Image.BILINEAR))
        return patches

    for _ in range(patches_per_image):
        left = random.randint(0, width - PATCH_SIZE)
        top = random.randint(0, height - PATCH_SIZE)
        crop = image.crop((left, top, left + PATCH_SIZE, top + PATCH_SIZE))
        patches.append(crop)
        for angle in rotations:
            if angle == 0:
                continue
            patches.append(crop.rotate(angle))

    return patches


def _load_model(checkpoint_path: str, device: torch.device) -> CNN:
    model = CNN()
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def predict_image(
    image_path: str,
    checkpoint_path: str,
    patches_per_image: int = 8,
    rotations: Iterable[int] = (0, 90),
    seed: int = 42,
    device: torch.device | None = None,
) -> None:
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = _load_model(checkpoint_path, device)

    image = Image.open(image_path).convert('RGB')

    random.seed(seed)
    patches = _extract_patches(image, patches_per_image, rotations)
    if not patches:
        raise RuntimeError('No patches could be extracted from the provided image.')

    transform = transforms.Compose([
        transforms.Resize((PATCH_SIZE, PATCH_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    batch = torch.stack([transform(patch) for patch in patches]).to(device)

    with torch.no_grad():
        logits = model(batch)
        probs = torch.softmax(logits, dim=1)

    mean_probs = probs.mean(dim=0)
    n_classes = mean_probs.shape[0]
    if len(CLASS_NAMES) >= n_classes:
        class_names = CLASS_NAMES[:n_classes]
    else:
        class_names = [f'class_{i}' for i in range(n_classes)]
    best_idx = int(torch.argmax(mean_probs).item())

    print(f'Processed {len(patches)} patches from {os.path.basename(image_path)}')
    print('Average probabilities:')
    for idx, class_name in enumerate(class_names):
        print(f'  {class_name}: {mean_probs[idx].item():.4f}')
    print(f'Prediction: {class_names[best_idx]}')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Run the trained CNN on a single image.')
    parser.add_argument('image', help='Path to the source image (real or fake).')
    parser.add_argument(
        '--checkpoint',
        default=os.path.join('data', 'output', 'pre_trained_cnn', 'quick_CASIA2.pt'),
        help='Path to the trained model checkpoint to load.',
    )
    parser.add_argument('--patches-per-image', type=int, default=8, help='Random patches sampled from the image.')
    parser.add_argument(
        '--rotations',
        default='0,90',
        help='Comma-separated rotation angles to apply to each patch (0 keeps the original).',
    )
    parser.add_argument('--seed', type=int, default=42, help='Random seed to keep patch sampling deterministic.')
    parser.add_argument('--cpu', action='store_true', help='Force inference on CPU even if CUDA is available.')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device('cpu') if args.cpu else None
    rotations = tuple(int(angle.strip()) for angle in args.rotations.split(',') if angle.strip())

    predict_image(
        image_path=args.image,
        checkpoint_path=args.checkpoint,
        patches_per_image=args.patches_per_image,
        rotations=rotations,
        seed=args.seed,
        device=device,
    )


if __name__ == '__main__':
    main()
