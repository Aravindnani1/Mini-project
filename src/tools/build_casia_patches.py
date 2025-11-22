import os
import random
import uuid
from PIL import Image

PATCH_SIZE = 128


def _extract_patches(image, patches_per_image, rotations):
    width, height = image.size
    patches = []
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


def build_casia_patches(output_dir='my_patches_casia', patches_per_image=8, rotations=(0, 90)):
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    casia_dir = os.path.join(repo_root, 'data', 'CASIA2')
    real_dir = os.path.join(casia_dir, 'real')
    fake_dir = os.path.join(casia_dir, 'fake')

    out_real = os.path.join(repo_root, output_dir, 'real')
    out_fake = os.path.join(repo_root, output_dir, 'fake')
    os.makedirs(out_real, exist_ok=True)
    os.makedirs(out_fake, exist_ok=True)

    for folder in (out_real, out_fake):
        for existing in os.listdir(folder):
            existing_path = os.path.join(folder, existing)
            if os.path.isfile(existing_path):
                try:
                    os.remove(existing_path)
                except OSError:
                    pass

    def process(src_dir, dst_dir):
        if not os.path.exists(src_dir):
            print('Source dir not found:', src_dir)
            return
        for fname in os.listdir(src_dir):
            if not fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
            src_path = os.path.join(src_dir, fname)
            try:
                im = Image.open(src_path).convert('RGB')
                patches = _extract_patches(im, patches_per_image, rotations)
                stem = os.path.splitext(fname)[0]
                for idx, patch in enumerate(patches):
                    patch_name = f"{stem}_{idx}_{uuid.uuid4().hex[:6]}.png"
                    dst_path = os.path.join(dst_dir, patch_name)
                    patch.save(dst_path)
            except Exception as e:
                print('Failed to process', src_path, e)

    process(real_dir, out_real)
    process(fake_dir, out_fake)
    print('Built patches at', os.path.join(repo_root, output_dir))


if __name__ == '__main__':
    patches_per_image = int(os.environ.get('PATCHES_PER_IMAGE', '8'))
    rotations = tuple(int(x) for x in os.environ.get('PATCH_ROTATIONS', '0,90').split(','))
    build_casia_patches(patches_per_image=patches_per_image, rotations=rotations)
