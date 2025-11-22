"""
Quick hyperparameter testing - simpler version
Tests dropout rates and optimizers only (no activation changes)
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


def get_data_loaders(patches_dir, batch_size=32, max_samples_per_class=200, seed=42):
    """Load and prepare training data."""
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    full_dataset = datasets.ImageFolder(root=patches_dir, transform=transform)
    classes = full_dataset.classes
    
    # Subsample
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
    
    # Compute class weights
    class_counts = Counter(targets)
    class_weights = []
    total = sum(class_counts.values())
    num_classes = len(classes)
    for class_idx in range(num_classes):
        count = class_counts.get(class_idx, 1)
        class_weights.append(total / (num_classes * count))
    
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    
    return train_loader, class_weights, len(dataset)


def create_optimizer(net, optimizer_name, learning_rate=0.0003):
    """Create optimizer."""
    optimizer_name = optimizer_name.lower()
    
    if optimizer_name == 'adam':
        return optim.Adam(net.parameters(), lr=learning_rate, weight_decay=5e-4)
    elif optimizer_name == 'sgd':
        return optim.SGD(net.parameters(), lr=learning_rate, momentum=0.9, weight_decay=5e-4)
    elif optimizer_name == 'rmsprop':
        return optim.RMSprop(net.parameters(), lr=learning_rate, weight_decay=5e-4)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")


def train_configuration(
    patches_dir,
    dropout_rate,
    optimizer_name,
    epochs=3,
    batch_size=32,
    learning_rate=0.0003,
    max_samples=200
):
    """Train with specific hyperparameters."""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load data
    train_loader, class_weights, dataset_size = get_data_loaders(
        patches_dir, batch_size, max_samples
    )
    
    # Create model
    model = CNN()
    model.drop1.p = dropout_rate  # Set dropout rate
    model.to(device)
    
    # Create optimizer and loss
    optimizer = create_optimizer(model, optimizer_name, learning_rate)
    weights_tensor = torch.tensor(class_weights, dtype=torch.float).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights_tensor)
    
    # Training
    start_time = time.time()
    model.train()
    
    history = {
        'loss': [],
        'accuracy': []
    }
    
    best_accuracy = 0.0
    
    for epoch in range(epochs):
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = correct / total
        
        history['loss'].append(epoch_loss)
        history['accuracy'].append(epoch_acc)
        
        if epoch_acc > best_accuracy:
            best_accuracy = epoch_acc
        
        print(f"    Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.4f}")
    
    training_time = time.time() - start_time
    
    return {
        'dropout_rate': dropout_rate,
        'optimizer': optimizer_name,
        'epochs': epochs,
        'final_loss': history['loss'][-1],
        'final_accuracy': history['accuracy'][-1],
        'best_accuracy': best_accuracy,
        'training_time_seconds': training_time,
        'history': history
    }


def run_hyperparameter_search(patches_dir, epochs=3, max_samples=200):
    """Run hyperparameter search."""
    
    # Configurations to test
    dropout_rates = [0.3, 0.5, 0.7]
    optimizers = ['adam', 'sgd', 'rmsprop']
    
    total_experiments = len(dropout_rates) * len(optimizers)
    
    print("=" * 70)
    print("HYPERPARAMETER TUNING - QUICK TEST")
    print("=" * 70)
    print(f"Dropout rates: {dropout_rates}")
    print(f"Optimizers: {optimizers}")
    print(f"Epochs per config: {epochs}")
    print(f"Samples per class: {max_samples}")
    print(f"Total experiments: {total_experiments}")
    print("=" * 70)
    
    results = []
    experiment_num = 0
    
    for dropout, optimizer in product(dropout_rates, optimizers):
        experiment_num += 1
        
        print(f"\n[{experiment_num}/{total_experiments}] Testing:")
        print(f"  Dropout: {dropout}")
        print(f"  Optimizer: {optimizer}")
        
        try:
            result = train_configuration(
                patches_dir=patches_dir,
                dropout_rate=dropout,
                optimizer_name=optimizer,
                epochs=epochs,
                max_samples=max_samples
            )
            
            result['experiment_id'] = experiment_num
            result['timestamp'] = datetime.now().isoformat()
            result['success'] = True
            
            print(f"  ✓ Best Accuracy: {result['best_accuracy']:.4f} ({result['best_accuracy']*100:.2f}%)")
            print(f"  ✓ Final Loss: {result['final_loss']:.4f}")
            print(f"  ✓ Time: {result['training_time_seconds']:.1f}s")
            
        except Exception as e:
            result = {
                'experiment_id': experiment_num,
                'dropout_rate': dropout,
                'optimizer': optimizer,
                'timestamp': datetime.now().isoformat(),
                'success': False,
                'error': str(e)
            }
            print(f"  ✗ Error: {e}")
        
        results.append(result)
        
        # Save after each experiment
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
        output_path = os.path.join(repo_root, 'data', 'output', 'quick_tuning_results.json')
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
    
    # Summary
    successful_results = [r for r in results if r.get('success', False)]
    
    if successful_results:
        print("\n" + "=" * 70)
        print("SUMMARY")
        print("=" * 70)
        print(f"Successful experiments: {len(successful_results)}/{total_experiments}")
        
        best_config = max(successful_results, key=lambda x: x['best_accuracy'])
        
        print("\n🏆 BEST CONFIGURATION:")
        print(f"  Dropout: {best_config['dropout_rate']}")
        print(f"  Optimizer: {best_config['optimizer']}")
        print(f"  Best Accuracy: {best_config['best_accuracy']:.4f} ({best_config['best_accuracy']*100:.2f}%)")
        print(f"  Final Loss: {best_config['final_loss']:.4f}")
        
        print("\n📊 TOP 5 CONFIGURATIONS:")
        top_5 = sorted(successful_results, key=lambda x: x['best_accuracy'], reverse=True)[:5]
        for i, config in enumerate(top_5, 1):
            print(f"  {i}. {config['best_accuracy']*100:.2f}% - Dropout={config['dropout_rate']}, Optimizer={config['optimizer']}")
    
    print(f"\n📁 Results saved to: {output_path}")
    print("=" * 70)
    
    return results


def main():
    """Main entry point."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
    patches_dir = os.path.join(repo_root, 'my_patches_casia')
    
    if not os.path.exists(patches_dir):
        print(f"Error: Patches directory not found: {patches_dir}")
        print("Run build_casia_patches.py first.")
        return
    
    epochs = 3  # Quick test
    max_samples = 200
    
    results = run_hyperparameter_search(
        patches_dir=patches_dir,
        epochs=epochs,
        max_samples=max_samples
    )


if __name__ == '__main__':
    main()
