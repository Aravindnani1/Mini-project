from patch_extraction.patch_extractor_casia import PatchExtractorCASIA
import os
from patch_extraction import mask_extraction


def main():
    # compute repo root and masks dir
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    masks_dir = os.path.join(repo_root, 'patch_extraction', 'masks')
    if not os.path.exists(masks_dir) or not os.listdir(masks_dir):
        print('Masks not found or empty. Attempting to extract masks...')
        try:
            mask_extraction.extract_masks()
            print('Masks extraction finished')
        except Exception as e:
            print('Mask extraction failed:', e)

    # CASIA Dataset
    casia_path = os.path.join(repo_root, 'data', 'CASIA2')
    pe = PatchExtractorCASIA(input_path=casia_path,
                             output_path=os.path.join(repo_root, 'patches_casia_with_rot'),
                             patches_per_image=2, stride=32, rotations=4, mode='rot')
    pe.extract_patches()

    # NC2016 Dataset is optional. Only run if data exists.
    nc_path = os.path.join(repo_root, 'data', 'NC2016')
    if os.path.exists(nc_path) and os.listdir(nc_path):
        try:
            from patch_extraction.patch_extractor_nc import PatchExtractorNC

            pe_nc = PatchExtractorNC(input_path=nc_path, output_path=os.path.join(repo_root, 'patches_nc_with_rot'),
                                     patches_per_image=2, stride=32, rotations=4, mode='rot')
            pe_nc.extract_patches()
        except Exception:
            print('NC2016 extractor failed or not present; continuing with CASIA2 only')
    else:
        print('NC2016 data not found or empty; skipping NC2016 extraction')


if __name__ == "__main__":
    main()
