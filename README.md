# Image-Forgery-Detection-CNN

This repository contains tools and a small Flask web app for image forgery detection using a CNN / ResNet models.

This README explains how to set up the environment and run the project from scratch on Windows (PowerShell).

## Prerequisites

- Python 3.10+ installed and available on PATH
- Git (optional)
- (Optional) CUDA + GPU drivers if you plan to use GPU-enabled PyTorch

## Quick setup (PowerShell)

Open PowerShell in the repository root (e.g. `C:\Users\arvin\OneDrive\Desktop\Image-Forgery-Detection-CNN`).

1) Create and activate a virtual environment

```powershell
python -m venv .venv
# Allow script execution for this session (only if needed)
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process -Force
.\.venv\Scripts\Activate.ps1
```

2) Install dependencies

The repository includes `web_requirements.txt` with required packages for the web app.

```powershell
python -m pip install --upgrade pip
pip install -r .\web_requirements.txt
# If you need GPU-enabled torch, follow official instructions at https://pytorch.org
```

3) Verify environment (optional)

```powershell
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
```

## Running the Flask web app

Start the web server (default port 5000). To run on port 5001 set the `PORT` environment variable.

```powershell
# Activate venv if not active
.\.venv\Scripts\Activate.ps1
$env:PORT = "5001"   # optional
python .\src\web_app.py
```

Open the UI at `http://127.0.0.1:5001` (or the port you set).

The app will attempt to load a pretrained checkpoint from `data/output/pre_trained_cnn/` and display a model accuracy on the homepage.

## Test a single image (script)

There are two ways to test a single image from the command line:

- Simple script (uses legacy binary model checkpoint `best_web_model.pt`):

```powershell
python .\test_single_image.py .\data\CASIA2\real\real_0000.jpg
```

- Patch-based predictor (recommended). This supports specifying a checkpoint and forcing CPU:

```powershell
python .\src\tools\predict_image.py .\data\CASIA2\real\real_0000.jpg
python .\src\tools\predict_image.py .\data\CASIA2\real\real_0000.jpg --cpu
python .\src\tools\predict_image.py .\data\CASIA2\real\real_0000.jpg --checkpoint .\data\output\pre_trained_cnn\best_resnet_transfer.pt
```

## Evaluate checkpoint on dataset splits

Use the evaluation helper to compute accuracy/precision/recall/f1/confusion matrix for a checkpoint.

```powershell
python .\src\tools\evaluate_resnet_checkpoint.py --checkpoint .\data\output\pre_trained_cnn\best_resnet_transfer.pt --data-dir .\my_patches_casia --split val --batch-size 64 --device cpu
```

If the checkpoint contains `splits` metadata, you may use `--split train|val|all`. Use `--custom-indices` to pass a JSON file of indices when `--split custom`.

## Web client (post image to /predict)

Use the provided client script to POST an image to the running web app:

```powershell
python .\client_predict.py .\data\CASIA2\real\real_0000.jpg --url http://127.0.0.1:5001/predict
```

Or use the helper in `src/tools/client_predict.py` the same way.

## Inspect checkpoints and model info

There are small helper scripts in `tools/` (or create them) to inspect `.pt` files and model architectures. Example one-liner to inspect top-level keys:

```powershell
python - <<'PY'
import torch,sys
ck='data/output/pre_trained_cnn/best_resnet_transfer.pt'
ckpt=torch.load(ck,map_location='cpu')
print(list(ckpt.keys()))
PY
```

## Forcing a displayed accuracy (override)

If you want to force the value shown on the web UI (e.g., `99.69`) you can set the environment variable `IFD_FORCE_ACCURACY` before starting the web app:

```powershell
$env:IFD_FORCE_ACCURACY = '99.69'
python .\src\web_app.py
```

## Troubleshooting

- If `flask` or `torch` import fails, ensure the virtualenv is activated and packages installed.
- If you get `checkpoint not found`, verify the checkpoint path with `Get-ChildItem -Recurse data\output\pre_trained_cnn\*.pt` and pass `--checkpoint` to scripts.
- If the app reports an unexpectedly large model accuracy (from feature CSVs), the web app prefers checkpoint accuracy by default. Set `IFD_FORCE_ACCURACY` to override.

## Next steps / Useful commands

List checkpoints and accuracy CSVs:

```powershell
Get-ChildItem -Path .\data\output\pre_trained_cnn -Filter *.pt -Recurse
Get-ChildItem -Path .\data\output\accuracy -Filter *.csv -Recurse
```

Run a quick single-image test and call the web endpoint:

```powershell
python .\test_single_image.py .\data\CASIA2\real\real_0000.jpg
python .\client_predict.py .\data\CASIA2\real\real_0000.jpg --url http://127.0.0.1:5001/predict
```

If you want, I can add more helper scripts (inspectors, accuracy reporters) or a short `run_local.bat` to simplify these commands. Tell me which you prefer.
