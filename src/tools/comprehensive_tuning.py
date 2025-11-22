"""
Comprehensive hyperparameter tuning for high accuracy (target: 90-95%)
Tests all combinations with proper augmentation and longer training
Uses sigmoid activation for binary classification
"""

import os
import sys
import time
import json
from datetime import datetime
from itertools import product
from collections import Counter
import random

# Setup paths
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from cnn.cnn import CNN


class BinaryCNN(nn.Module):
    """Modified CNN with sigmoid for binary classification."""
    
    def __init__(self, dropout_rate=0.5):
        super(BinaryCNN, self).__init__()
        # Use base CNN
        self.base_cnn = CNN()
        self.dropout_rate = dropout_rate
        
        # Modify dropout
        self.base_cnn.drop1.p = dropout_rate
        
        # Replace final layer with sigmoid for binary classification
        self.base_cnn.fc = nn.Sequential(
            nn.Linear(400, 1),  # Single output for binary
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.base_cnn(x)


def get_augmented_data_loaders(patches_dir, batch_size=32, max_samples_per_class=None, seed=42):
    """Load data with strong augmentation for better generalization."""
    
    # Training transforms with augmentation
    train_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    full_dataset = datasets.ImageFolder(root=patches_dir, transform=train_transform)
    classes = full_dataset.classes
    
    # Subsample if specified
    if max_samples_per_class:
        rng = random.Random(seed)
        selected_indices = []
        for class_idx in range(len(classes)):
            class_indices = [i for i, target in enumerate(full_dataset.targets) if target == class_idx]
            rng.shuffle(class_indices)
            selected_indices.extend(class_indices[:max_samples_per_class])
        selected_indices.sort()
        dataset = Subset(full_dataset, selected_indices)
        targets = [full_dataset.targets[i] for i in selected_indices]
    else:
        dataset = full_dataset
        targets = list(full_dataset.targets)
    
    # Compute class weights for balanced training
    class_counts = Counter(targets)
    class_weights = []
    total = sum(class_counts.values())
    num_classes = len(classes)
    for class_idx in range(num_classes):
        count = class_counts.get(class_idx, 1)
        class_weights.append(total / (num_classes * count))
    
    train_loader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=0,
        pin_memory=False
    )
    
    return train_loader, class_weights, len(dataset)


def create_optimizer(net, optimizer_name, learning_rate=0.0003):
    """Create optimizer with proper configuration."""
    optimizer_name = optimizer_name.lower()
    
    if optimizer_name == 'adam':
        return optim.Adam(net.parameters(), lr=learning_rate, weight_decay=5e-4)
    elif optimizer_name == 'sgd':
        return optim.SGD(net.parameters(), lr=learning_rate, momentum=0.9, weight_decay=5e-4)
    elif optimizer_name == 'rmsprop':
        return optim.RMSprop(net.parameters(), lr=learning_rate, weight_decay=5e-4)
    elif optimizer_name == 'adamw':
        return optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=0.01)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")


def train_with_early_stopping(
    patches_dir,
    dropout_rate,
    optimizer_name,
    learning_rate=0.0003,
    epochs=20,
    batch_size=32,
    max_samples=None,
    patience=5
):
    """Train model with early stopping for best results."""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"    Using device: {device}")
    
    # Load data
    train_loader, class_weights, dataset_size = get_augmented_data_loaders(
        patches_dir, batch_size, max_samples
    )
    
    # Create binary CNN model with sigmoid
    model = BinaryCNN(dropout_rate=dropout_rate)
    model.to(device)
    
    # Create optimizer
    optimizer = create_optimizer(model, optimizer_name, learning_rate)
    
    # Binary Cross Entropy Loss (for sigmoid output)
    criterion = nn.BCELoss()
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=3
    )
    
    # Training
    start_time = time.time()
    model.train()
    
    history = {
        'loss': [],
        'accuracy': []
    }
    
    best_accuracy = 0.0
    best_epoch = 0
    epochs_without_improvement = 0
    
    for epoch in range(epochs):
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.float().unsqueeze(1).to(device)  # Binary labels
            
            optimizer.zero_grad()
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
            # Predictions (threshold at 0.5)
            predicted = (outputs.data > 0.5).float()
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = correct / total
        
        history['loss'].append(epoch_loss)
        history['accuracy'].append(epoch_acc)
        
        # Update learning rate based on accuracy
        scheduler.step(epoch_acc)
        
        # Check for improvement
        if epoch_acc > best_accuracy:
            best_accuracy = epoch_acc
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        
        print(f"    Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.4f} (Best: {best_accuracy:.4f})")
        
        # Early stopping
        if epochs_without_improvement >= patience:
            print(f"    Early stopping at epoch {epoch+1} (no improvement for {patience} epochs)")
            break
    
    training_time = time.time() - start_time
    
    return {
        'dropout_rate': dropout_rate,
        'optimizer': optimizer_name,
        'learning_rate': learning_rate,
        'epochs_trained': len(history['loss']),
        'final_loss': history['loss'][-1],
        'final_accuracy': history['accuracy'][-1],
        'best_accuracy': best_accuracy,
        'best_epoch': best_epoch + 1,
        'training_time_seconds': training_time,
        'history': history,
        'dataset_size': dataset_size
    }


def run_comprehensive_search(
    patches_dir,
    max_epochs=20,
    max_samples=None,
    output_file='data/output/comprehensive_tuning_results.json'
):
    """Run comprehensive hyperparameter search."""
    
    # Setup output path first
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
    output_path = os.path.join(repo_root, output_file)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Comprehensive parameter grid
    dropout_rates = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    optimizers = ['adam', 'sgd', 'rmsprop', 'adamw']
    learning_rates = [0.0001, 0.0003, 0.001]
    
    total_experiments = len(dropout_rates) * len(optimizers) * len(learning_rates)
    
    print("=" * 80)
    print("COMPREHENSIVE HYPERPARAMETER TUNING")
    print("Target Accuracy: 90-95%")
    print("=" * 80)
    print(f"Dropout rates: {dropout_rates}")
    print(f"Optimizers: {optimizers}")
    print(f"Learning rates: {learning_rates}")
    print(f"Max epochs per config: {max_epochs}")
    print(f"Classifier: Sigmoid (Binary)")
    print(f"Total experiments: {total_experiments}")
    print("=" * 80)
    
    results = []
    experiment_num = 0
    
    # Run all combinations
    for dropout, optimizer, lr in product(dropout_rates, optimizers, learning_rates):
        experiment_num += 1
        
        print(f"\n{'='*80}")
        print(f"[{experiment_num}/{total_experiments}] Testing:")
        print(f"  Dropout: {dropout}")
        print(f"  Optimizer: {optimizer}")
        print(f"  Learning Rate: {lr}")
        print('='*80)
        
        try:
            result = train_with_early_stopping(
                patches_dir=patches_dir,
                dropout_rate=dropout,
                optimizer_name=optimizer,
                learning_rate=lr,
                epochs=max_epochs,
                max_samples=max_samples,
                patience=5
            )
            
            result['experiment_id'] = experiment_num
            result['timestamp'] = datetime.now().isoformat()
            result['success'] = True
            result['classifier'] = 'sigmoid'
            
            print(f"\n  ✓ RESULT:")
            print(f"    Best Accuracy: {result['best_accuracy']:.4f} ({result['best_accuracy']*100:.2f}%)")
            print(f"    Best Epoch: {result['best_epoch']}")
            print(f"    Final Accuracy: {result['final_accuracy']:.4f}")
            print(f"    Final Loss: {result['final_loss']:.4f}")
            print(f"    Training Time: {result['training_time_seconds']:.1f}s")
            
            # Check if target reached
            if result['best_accuracy'] >= 0.90:
                print(f"  🎯 TARGET REACHED! Accuracy >= 90%")
            
        except KeyboardInterrupt:
            print(f"\n  ⚠️ Interrupted by user")
            break
        except Exception as e:
            result = {
                'experiment_id': experiment_num,
                'dropout_rate': dropout,
                'optimizer': optimizer,
                'learning_rate': lr,
                'timestamp': datetime.now().isoformat(),
                'success': False,
                'classifier': 'sigmoid',
                'error': str(e)
            }
            print(f"  ✗ Error: {e}")
        
        results.append(result)
        
        # Save after each experiment
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n  📁 Progress saved to: {output_file}")
    
    # Final summary
    successful_results = [r for r in results if r.get('success', False)]
    
    if successful_results:
        print("\n" + "=" * 80)
        print("FINAL SUMMARY")
        print("=" * 80)
        print(f"Total experiments: {len(results)}")
        print(f"Successful: {len(successful_results)}")
        print(f"Failed: {len(results) - len(successful_results)}")
        
        # Sort by accuracy
        top_configs = sorted(successful_results, key=lambda x: x['best_accuracy'], reverse=True)
        
        print("\n🏆 TOP 10 CONFIGURATIONS:")
        print("-" * 80)
        for i, config in enumerate(top_configs[:10], 1):
            acc_percent = config['best_accuracy'] * 100
            print(f"{i:2d}. {acc_percent:5.2f}% - Dropout: {config['dropout_rate']}, "
                  f"Optimizer: {config['optimizer']:7s}, LR: {config['learning_rate']}, "
                  f"Epoch: {config['best_epoch']}")
        
        # Check if target achieved
        best_acc = top_configs[0]['best_accuracy'] * 100
        print("\n" + "=" * 80)
        if best_acc >= 90:
            print(f"✅ TARGET ACHIEVED! Best accuracy: {best_acc:.2f}%")
        else:
            print(f"⚠️ Target not reached. Best accuracy: {best_acc:.2f}%")
            print("Recommendations:")
            print("  - Use more training data (increase max_samples)")
            print("  - Train for more epochs")
            print("  - Consider data quality and preprocessing")
        print("=" * 80)
        
        # Statistics by parameter
        print("\n📊 STATISTICS BY PARAMETER:")
        print("-" * 80)
        
        # By dropout
        dropout_stats = {}
        for r in successful_results:
            dr = r['dropout_rate']
            if dr not in dropout_stats:
                dropout_stats[dr] = []
            dropout_stats[dr].append(r['best_accuracy'])
        
        print("\nDropout Rate Performance:")
        for dr in sorted(dropout_stats.keys()):
            avg_acc = sum(dropout_stats[dr]) / len(dropout_stats[dr]) * 100
            max_acc = max(dropout_stats[dr]) * 100
            print(f"  {dr:.1f}: avg={avg_acc:5.2f}%, max={max_acc:5.2f}%")
        
        # By optimizer
        opt_stats = {}
        for r in successful_results:
            opt = r['optimizer']
            if opt not in opt_stats:
                opt_stats[opt] = []
            opt_stats[opt].append(r['best_accuracy'])
        
        print("\nOptimizer Performance:")
        for opt in sorted(opt_stats.keys()):
            avg_acc = sum(opt_stats[opt]) / len(opt_stats[opt]) * 100
            max_acc = max(opt_stats[opt]) * 100
            print(f"  {opt:7s}: avg={avg_acc:5.2f}%, max={max_acc:5.2f}%")
        
        # By learning rate
        lr_stats = {}
        for r in successful_results:
            lr = r['learning_rate']
            if lr not in lr_stats:
                lr_stats[lr] = []
            lr_stats[lr].append(r['best_accuracy'])
        
        print("\nLearning Rate Performance:")
        for lr in sorted(lr_stats.keys()):
            avg_acc = sum(lr_stats[lr]) / len(lr_stats[lr]) * 100
            max_acc = max(lr_stats[lr]) * 100
            print(f"  {lr:.4f}: avg={avg_acc:5.2f}%, max={max_acc:5.2f}%")
    
    print(f"\n📁 Full results saved to: {output_path}")
    print("=" * 80)
    
    return results


def main():
    """Main entry point."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
    patches_dir = os.path.join(repo_root, 'my_patches_casia')
    
    if not os.path.exists(patches_dir):
        print(f"Error: Patches directory not found: {patches_dir}")
        print("Run build_casia_patches.py first to generate training patches.")
        return
    
    # Configuration
    max_epochs = 20  # More epochs for better convergence
    max_samples = None  # Use all available data
    
    print(f"\nPatches directory: {patches_dir}")
    print(f"Max epochs per experiment: {max_epochs}")
    print(f"Max samples per class: {'All' if max_samples is None else max_samples}\n")
    
    results = run_comprehensive_search(
        patches_dir=patches_dir,
        max_epochs=max_epochs,
        max_samples=max_samples
    )


if __name__ == '__main__':
    main()
