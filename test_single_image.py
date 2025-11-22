"""
Test a single image with the trained model
Usage: python test_single_image.py <image_path>
Example: python test_single_image.py data/CASIA2/real/real_0000.jpg
"""

import sys
import os
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

# Add src to path
ROOT = os.path.abspath(os.path.dirname(__file__))
SRC = os.path.join(ROOT, 'src')
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from cnn.cnn import CNN


class BinaryCNN(nn.Module):
    """Binary CNN with sigmoid for real/fake classification."""
    def __init__(self, dropout=0.3):
        super().__init__()
        self.base = CNN()
        self.base.drop1 = nn.Dropout(p=dropout)
        self.base.fc = nn.Sequential(nn.Linear(400, 1), nn.Sigmoid())
    
    def forward(self, x):
        return self.base(x)


def load_model():
    """Load the trained model."""
    device = torch.device('cpu')
    model = BinaryCNN(dropout=0.3)
    
    model_path = os.path.join(ROOT, 'data', 'output', 'pre_trained_cnn', 'best_web_model.pt')
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        accuracy = checkpoint.get('test_accuracy', 0)
        print(f"✅ Model loaded! Accuracy: {accuracy:.2f}%\n")
    else:
        print(f"❌ Model not found at {model_path}")
        sys.exit(1)
    
    model.eval()
    model.to(device)
    return model, device


def predict_image(model, device, image_path):
    """Predict if an image is real or fake."""
    # Image preprocessing
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])
    
    # Load and preprocess image
    try:
        image = Image.open(image_path).convert('RGB')
        img_tensor = transform(image).unsqueeze(0).to(device)
    except Exception as e:
        print(f"❌ Error loading image: {e}")
        sys.exit(1)
    
    # Predict
    with torch.no_grad():
        output = model(img_tensor)
        probability = output.item()
    
    # Determine prediction
    # Class mapping: fake=0, real=1
    # Sigmoid output: >0.5 = class 1 (REAL), <=0.5 = class 0 (FAKE)
    if probability > 0.5:
        prediction = "REAL"
        confidence = probability * 100
    else:
        prediction = "FAKE"
        confidence = (1 - probability) * 100
    
    return prediction, confidence, probability


def main():
    if len(sys.argv) < 2:
        print("Usage: python test_single_image.py <image_path>")
        print("Example: python test_single_image.py data/CASIA2/real/real_0000.jpg")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        sys.exit(1)
    
    print("=" * 80)
    print("IMAGE FORGERY DETECTION - SINGLE IMAGE TEST")
    print("=" * 80)
    print(f"Image: {image_path}\n")
    
    # Load model
    model, device = load_model()
    
    # Predict
    print("Analyzing image...")
    prediction, confidence, probability = predict_image(model, device, image_path)
    
    # Display results
    print("=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"Prediction:  {prediction}")
    print(f"Confidence:  {confidence:.2f}%")
    print(f"Raw Output:  {probability:.4f} (sigmoid)")
    print("=" * 80)
    
    if prediction == "FAKE":
        print("⚠️  This image appears to be TAMPERED/FAKE")
    else:
        print("✅ This image appears to be AUTHENTIC/REAL")
    
    print("=" * 80)


if __name__ == '__main__':
    main()
