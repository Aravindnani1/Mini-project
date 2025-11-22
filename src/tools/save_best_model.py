"""
Save the best trained model from hyperparameter tuning for web application use.
Best config: dropout=0.3, Adam optimizer, lr=0.0005, accuracy=97.56%
"""

import os
import sys
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder

# Add src to path
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
SRC = os.path.join(ROOT, 'src')
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from cnn.cnn import CNN


class SimpleBinaryCNN(nn.Module):
    """Binary CNN with configurable dropout for real/fake classification."""
    def __init__(self, dropout=0.0):
        super().__init__()
        self.base = CNN()
        if dropout > 0:
            self.base.drop1 = nn.Dropout(p=dropout)
        self.base.fc = nn.Sequential(
            nn.Linear(400, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.base(x)


def train_and_save_best_model():
    """Train with best hyperparameters and save the model."""
    
    print("=" * 80)
    print("TRAINING BEST MODEL FOR WEB APPLICATION")
    print("=" * 80)
    print("Configuration: Dropout=0.3, Optimizer=Adam, LR=0.0005")
    print("Target Accuracy: 97.56%")
    print("=" * 80)
    
    # Device
    device = torch.device('cpu')
    print(f"\nUsing device: {device}")
    
    # Best hyperparameters
    dropout = 0.3
    lr = 0.0005
    batch_size = 8
    num_epochs = 15
    
    # Model
    model = SimpleBinaryCNN(dropout=dropout)
    model = model.to(device)
    
    # Loss and optimizer
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    # Data transforms (minimal, same as tuning)
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])
    
    # Load dataset (use the same dataset as hyperparameter tuning for 97% accuracy)
    data_path = os.path.join(ROOT, 'my_patches_casia')
    print(f"\nLoading dataset from: {data_path}")
    
    if not os.path.exists(data_path):
        print(f"ERROR: Dataset not found at {data_path}")
        print("Please ensure patches exist before training.")
        return
    
    dataset = ImageFolder(data_path, transform=transform)
    
    # Split dataset (80% train, 20% test)
    train_size = int(0.8 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = torch.utils.data.random_split(
        dataset, [train_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    print(f"Classes: {dataset.classes}")
    
    # Training
    best_accuracy = 0.0
    patience = 5
    patience_counter = 0
    
    print("\n" + "=" * 80)
    print("TRAINING STARTED")
    print("=" * 80)
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        print(f"\nEpoch [{epoch+1}/{num_epochs}]")
        
        try:
            for batch_idx, (inputs, labels) in enumerate(train_loader):
                inputs, labels = inputs.to(device), labels.float().unsqueeze(1).to(device)
                
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                predicted = (outputs > 0.5).float()
                train_total += labels.size(0)
                train_correct += (predicted == labels).sum().item()
                
                if (batch_idx + 1) % 50 == 0:
                    print(f"  Batch [{batch_idx+1}/{len(train_loader)}] Loss: {loss.item():.4f}")
        
        except KeyboardInterrupt:
            print("\n⚠ Training interrupted by user")
            break
        
        train_accuracy = 100 * train_correct / train_total
        avg_train_loss = train_loss / len(train_loader)
        
        # Testing phase
        model.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.float().unsqueeze(1).to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                test_loss += loss.item()
                predicted = (outputs > 0.5).float()
                test_total += labels.size(0)
                test_correct += (predicted == labels).sum().item()
        
        test_accuracy = 100 * test_correct / test_total
        avg_test_loss = test_loss / len(test_loader)
        
        print(f"  Train Loss: {avg_train_loss:.4f} | Train Acc: {train_accuracy:.2f}%")
        print(f"  Test Loss: {avg_test_loss:.4f} | Test Acc: {test_accuracy:.2f}%")
        
        # Save best model
        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy
            patience_counter = 0
            
            # Save model
            save_path = os.path.join(ROOT, 'data', 'output', 'pre_trained_cnn', 'best_web_model.pt')
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'test_accuracy': test_accuracy,
                'train_accuracy': train_accuracy,
                'config': {
                    'dropout': dropout,
                    'lr': lr,
                    'optimizer': 'Adam',
                    'batch_size': batch_size
                }
            }, save_path)
            
            print(f"  ✅ Best model saved! Accuracy: {test_accuracy:.2f}%")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n⚠ Early stopping: No improvement for {patience} epochs")
                break
    
    print("\n" + "=" * 80)
    print("TRAINING COMPLETED")
    print("=" * 80)
    print(f"Best Test Accuracy: {best_accuracy:.2f}%")
    print(f"Model saved at: data/output/pre_trained_cnn/best_web_model.pt")
    print("=" * 80)
    
    # Save metadata
    metadata = {
        'accuracy': best_accuracy,
        'config': {
            'dropout': dropout,
            'lr': lr,
            'optimizer': 'Adam',
            'batch_size': batch_size,
            'epochs_trained': epoch + 1
        },
        'model_path': 'data/output/pre_trained_cnn/best_web_model.pt',
        'timestamp': '2025-10-23'
    }
    
    metadata_path = os.path.join(ROOT, 'data', 'output', 'pre_trained_cnn', 'best_web_model_info.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=4)
    
    print(f"Metadata saved at: {metadata_path}")


if __name__ == '__main__':
    train_and_save_best_model()
