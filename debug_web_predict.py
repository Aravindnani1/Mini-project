"""
Debug script to test the web app's prediction function directly
"""
import sys
import os

# Add src to path
ROOT = os.path.abspath(os.path.dirname(__file__))
SRC = os.path.join(ROOT, 'src')
if SRC not in sys.path:
    sys.path.insert(0, SRC)

# Import from web_app
from web_app import model, device, predict_image

# Test with a known image
image_path = os.path.join(ROOT, 'my_patches_casia', 'real', 'real_0000_0_d2a33c.png')

print("Testing web app's predict_image function")
print(f"Image: {image_path}")
print("=" * 80)

# Read image
with open(image_path, 'rb') as f:
    image_bytes = f.read()

# Predict
prediction, confidence = predict_image(image_bytes)

print(f"Prediction: {prediction}")
print(f"Confidence: {confidence:.2f}%")
print("=" * 80)
