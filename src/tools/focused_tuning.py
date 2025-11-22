"""
Focused tuning for 90%+ accuracy
Tests most promising configurations based on research
Uses sigmoid classifier for binary classification
"""

import os
import sys
import time
import json
from datetime import datetime

# Setup paths
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from cnn.cnn import CNN


class BinaryCNN(nn.Module):
    """CNN with sigmoid for binary classification."""
    
    def __init__(self, dropout_rate=0.5):
        super(BinaryCNN, self).__init__()
        self.base_cnn = CNN()
        self.base_cnn.drop1.p = dropout_rate
        
        # Binary output with sigmoid
        self.base_cnn.fc = nn.Sequential(
            nn.Linear(400, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.base_cnn(x)


def train_model(patches_dir, dropout, optimizer_name, lr, epochs=25):
    """Train model with given parameters."""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"    Device: {device}")
    
    # Simple but effective augmentation
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])
    
    dataset = datasets.ImageFolder(patches_dir, transform=transform)
    loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=0)
    
    # Model
    model = BinaryCNN(dropout).to(device)
    
    # Optimizer
    if optimizer_name == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    elif optimizer_name == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    elif optimizer_name == 'rmsprop':
        optimizer = optim.RMSprop(model.parameters(), lr=lr, weight_decay=5e-4)
    else:  # adamw
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    
    criterion = nn.BCELoss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', factor=0.5, patience=4)
    
    # Training
    start = time.time()
    best_acc = 0
    best_epoch = 0
    history = {'loss': [], 'accuracy': []}
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0
        correct = 0
        total = 0
        
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.float().unsqueeze(1).to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            predicted = (outputs > 0.5).float()
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / len(loader)
        epoch_acc = correct / total
        
        history['loss'].append(epoch_loss)
        history['accuracy'].append(epoch_acc)
        
        if epoch_acc > best_acc:
            best_acc = epoch_acc
            best_epoch = epoch + 1
        
        scheduler.step(epoch_acc)
        
        print(f"    Epoch {epoch+1}/{epochs}: Loss={epoch_loss:.4f}, Acc={epoch_acc:.4f} (Best={best_acc:.4f})")
        
        # Early stopping
        if epoch - best_epoch + 1 > 7:  # 7 epochs without improvement
            print(f"    Early stop at epoch {epoch+1}")
            break
    
    train_time = time.time() - start
    
    return {
        'dropout_rate': dropout,
        'optimizer': optimizer_name,
        'learning_rate': lr,
        'epochs_trained': len(history['loss']),
        'best_accuracy': best_acc,
        'best_epoch': best_epoch,
        'final_accuracy': history['accuracy'][-1],
        'final_loss': history['loss'][-1],
        'training_time_seconds': train_time,
        'classifier': 'sigmoid',
        'history': history
    }


def main():
    """Run focused tuning."""
    
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
    patches_dir = os.path.join(repo_root, 'my_patches_casia')
    output_file = os.path.join(repo_root, 'data', 'output', 'focused_tuning_results.json')
    
    if not os.path.exists(patches_dir):
        print(f"Error: {patches_dir} not found")
        return
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # Most promising configurations based on research
    configs = [
        # Adam with various dropouts and LRs
        {'dropout': 0.2, 'optimizer': 'adam', 'lr': 0.0003},
        {'dropout': 0.3, 'optimizer': 'adam', 'lr': 0.0003},
        {'dropout': 0.3, 'optimizer': 'adam', 'lr': 0.0005},
        {'dropout': 0.4, 'optimizer': 'adam', 'lr': 0.0003},
        {'dropout': 0.5, 'optimizer': 'adam', 'lr': 0.0003},
        # AdamW (better regularization)
        {'dropout': 0.3, 'optimizer': 'adamw', 'lr': 0.0003},
        {'dropout': 0.4, 'optimizer': 'adamw', 'lr': 0.0003},
        # SGD with momentum
        {'dropout': 0.3, 'optimizer': 'sgd', 'lr': 0.001},
        {'dropout': 0.4, 'optimizer': 'sgd', 'lr': 0.001},
        # RMSprop
        {'dropout': 0.3, 'optimizer': 'rmsprop', 'lr': 0.0005},
        {'dropout': 0.4, 'optimizer': 'rmsprop', 'lr': 0.0005},
    ]
    
    print("=" * 80)
    print("FOCUSED HYPERPARAMETER TUNING FOR 90%+ ACCURACY")
    print("Sigmoid Classifier | 25 Epochs | Early Stopping")
    print("=" * 80)
    print(f"Testing {len(configs)} promising configurations")
    print(f"Patches: {patches_dir}")
    print("=" * 80)
    
    results = []
    
    for i, cfg in enumerate(configs, 1):
        print(f"\n[{i}/{len(configs)}] Testing:")
        print(f"  Dropout: {cfg['dropout']}")
        print(f"  Optimizer: {cfg['optimizer']}")
        print(f"  Learning Rate: {cfg['lr']}")
        
        try:
            result = train_model(
                patches_dir,
                cfg['dropout'],
                cfg['optimizer'],
                cfg['lr'],
                epochs=25
            )
            
            result['experiment_id'] = i
            result['timestamp'] = datetime.now().isoformat()
            result['success'] = True
            
            acc_pct = result['best_accuracy'] * 100
            print(f"\n  ✓ Best Accuracy: {acc_pct:.2f}%")
            if acc_pct >= 90:
                print(f"  🎯 TARGET ACHIEVED!")
            print(f"  ✓ Best Epoch: {result['best_epoch']}")
            print(f"  ✓ Time: {result['training_time_seconds']:.1f}s")
            
        except Exception as e:
            result = {
                'experiment_id': i,
                'dropout_rate': cfg['dropout'],
                'optimizer': cfg['optimizer'],
                'learning_rate': cfg['lr'],
                'timestamp': datetime.now().isoformat(),
                'success': False,
                'classifier': 'sigmoid',
                'error': str(e)
            }
            print(f"  ✗ Error: {e}")
        
        results.append(result)
        
        # Save after each
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
    
    # Summary
    successful = [r for r in results if r.get('success', False)]
    
    print("\n" + "=" * 80)
    print("FINAL RESULTS")
    print("=" * 80)
    print(f"Completed: {len(results)}")
    print(f"Successful: {len(successful)}")
    
    if successful:
        top = sorted(successful, key=lambda x: x['best_accuracy'], reverse=True)
        
        print("\n🏆 TOP 5 CONFIGURATIONS:")
        for i, cfg in enumerate(top[:5], 1):
            acc = cfg['best_accuracy'] * 100
            marker = "🎯" if acc >= 90 else "  "
            print(f"{marker} {i}. {acc:.2f}% - dropout={cfg['dropout_rate']}, "
                  f"opt={cfg['optimizer']}, lr={cfg['learning_rate']}, epoch={cfg['best_epoch']}")
        
        best = top[0]
        best_acc = best['best_accuracy'] * 100
        
        print("\n" + "=" * 80)
        if best_acc >= 90:
            print(f"✅ SUCCESS! Achieved {best_acc:.2f}% accuracy")
            print(f"\nOptimal Configuration:")
            print(f"  - Dropout: {best['dropout_rate']}")
            print(f"  - Optimizer: {best['optimizer']}")
            print(f"  - Learning Rate: {best['learning_rate']}")
            print(f"  - Classifier: {best['classifier']}")
            print(f"  - Training Epochs: {best['best_epoch']}")
        else:
            print(f"⚠️  Best achieved: {best_acc:.2f}%")
            print("Consider:")
            print("  - More training data")
            print("  - Deeper architecture")
            print("  - Better quality patches")
    
    print(f"\n📁 Results saved to: {output_file}")
    print("=" * 80)


if __name__ == '__main__':
    main()
