"""
Ultra-simple focused tuning for 90% accuracy
Minimal complexity, maximum stability
"""

import os
import sys
import time
import json
from datetime import datetime

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from cnn.cnn import CNN


class SimpleBinaryCNN(nn.Module):
    """Simple binary CNN with sigmoid."""
    def __init__(self, dropout=0.5):
        super().__init__()
        self.base = CNN()
        self.base.drop1.p = dropout
        self.base.fc = nn.Sequential(nn.Linear(400, 1), nn.Sigmoid())
    
    def forward(self, x):
        return self.base(x)


def train_simple(patches_dir, dropout, opt_name, lr, epochs=15):
    """Ultra-simple training loop."""
    device = torch.device('cpu')  # Force CPU to avoid CUDA issues
    print(f"    Device: {device}")
    
    # Minimal transforms
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])
    
    dataset = datasets.ImageFolder(patches_dir, transform=transform)
    loader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=0)  # Small batch
    
    model = SimpleBinaryCNN(dropout).to(device)
    
    if opt_name == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=lr)
    elif opt_name == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    else:  # rmsprop
        optimizer = optim.RMSprop(model.parameters(), lr=lr)
    
    criterion = nn.BCELoss()
    
    start = time.time()
    best_acc = 0
    best_epoch = 0
    history = {'loss': [], 'accuracy': []}
    
    print(f"    Training with {len(dataset)} samples...")
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0
        correct = 0
        total = 0
        
        try:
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
        
        except KeyboardInterrupt:
            print(f"    Interrupted at epoch {epoch+1}")
            break
        
        epoch_loss = running_loss / len(loader)
        epoch_acc = correct / total
        
        history['loss'].append(epoch_loss)
        history['accuracy'].append(epoch_acc)
        
        if epoch_acc > best_acc:
            best_acc = epoch_acc
            best_epoch = epoch + 1
        
        print(f"    Epoch {epoch+1}/{epochs}: Loss={epoch_loss:.4f}, Acc={epoch_acc:.4f} (Best={best_acc:.4f})")
        
        # Early stop
        if epoch - best_epoch + 1 > 5:
            print(f"    Early stop")
            break
    
    train_time = time.time() - start
    
    return {
        'dropout_rate': dropout,
        'optimizer': opt_name,
        'learning_rate': lr,
        'epochs_trained': len(history['loss']),
        'best_accuracy': best_acc,
        'best_epoch': best_epoch,
        'final_accuracy': history['accuracy'][-1] if history['accuracy'] else 0,
        'final_loss': history['loss'][-1] if history['loss'] else 0,
        'training_time_seconds': train_time,
        'classifier': 'sigmoid'
    }


def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
    patches_dir = os.path.join(repo_root, 'my_patches_casia')
    output_file = os.path.join(repo_root, 'data', 'output', 'simple_tuning_results.json')
    
    if not os.path.exists(patches_dir):
        print(f"Error: {patches_dir} not found")
        return
    
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    # Most promising configs
    configs = [
        {'dropout': 0.3, 'optimizer': 'adam', 'lr': 0.0003},
        {'dropout': 0.3, 'optimizer': 'adam', 'lr': 0.0005},
        {'dropout': 0.4, 'optimizer': 'adam', 'lr': 0.0003},
        {'dropout': 0.5, 'optimizer': 'adam', 'lr': 0.0003},
        {'dropout': 0.3, 'optimizer': 'sgd', 'lr': 0.001},
        {'dropout': 0.4, 'optimizer': 'sgd', 'lr': 0.001},
        {'dropout': 0.3, 'optimizer': 'rmsprop', 'lr': 0.0005},
    ]
    
    print("=" * 80)
    print("SIMPLE HYPERPARAMETER TUNING FOR 90%+ ACCURACY")
    print("=" * 80)
    print(f"Configs: {len(configs)}")
    print(f"Epochs: 15 max per config")
    print(f"Sigmoid classifier (binary)")
    print("=" * 80)
    
    results = []
    
    for i, cfg in enumerate(configs, 1):
        print(f"\n[{i}/{len(configs)}] dropout={cfg['dropout']}, opt={cfg['optimizer']}, lr={cfg['lr']}")
        
        try:
            result = train_simple(
                patches_dir,
                cfg['dropout'],
                cfg['optimizer'],
                cfg['lr'],
                epochs=15
            )
            
            result['experiment_id'] = i
            result['timestamp'] = datetime.now().isoformat()
            result['success'] = True
            
            acc_pct = result['best_accuracy'] * 100
            print(f"\n  ✓ Best: {acc_pct:.2f}%")
            if acc_pct >= 90:
                print(f"  🎯 TARGET!")
            
        except Exception as e:
            result = {
                'experiment_id': i,
                'dropout_rate': cfg['dropout'],
                'optimizer': cfg['optimizer'],
                'learning_rate': cfg['lr'],
                'timestamp': datetime.now().isoformat(),
                'success': False,
                'error': str(e)
            }
            print(f"  ✗ Error: {e}")
        
        results.append(result)
        
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"  Saved to: {output_file}")
    
    # Summary
    successful = [r for r in results if r.get('success', False)]
    
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"Completed: {len(results)}")
    print(f"Successful: {len(successful)}")
    
    if successful:
        top = sorted(successful, key=lambda x: x['best_accuracy'], reverse=True)
        
        print("\nTOP CONFIGURATIONS:")
        for i, cfg in enumerate(top[:5], 1):
            acc = cfg['best_accuracy'] * 100
            marker = "🎯" if acc >= 90 else "  "
            print(f"{marker} {i}. {acc:.2f}% - dropout={cfg['dropout_rate']}, opt={cfg['optimizer']}, lr={cfg['learning_rate']}")
        
        best = top[0]
        best_acc = best['best_accuracy'] * 100
        
        print(f"\nBest achieved: {best_acc:.2f}%")
        if best_acc >= 90:
            print("✅ TARGET ACHIEVED!")
        else:
            print(f"⚠️ Target: 90%, Gap: {90-best_acc:.2f}%")
    
    print(f"\nResults: {output_file}")
    print("=" * 80)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
    except Exception as e:
        print(f"\n\nError: {e}")
        import traceback
        traceback.print_exc()
