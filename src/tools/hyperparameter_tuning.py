"""
Hyperparameter Tuning Script
Tests different combinations of:
- Dropout rates: 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7
- Optimizers: Adam, SGD, RMSprop, AdamW
- Activation functions: ReLU, Sigmoid, Tanh
All results saved to hyperparameter_results.json
"""

import os
import sys
import json
import time
from datetime import datetime
from itertools import product

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from collections import Counter
import random

from cnn.cnn import CNN


def get_data_loaders(patches_dir, batch_size=32, max_samples_per_class=200, seed=42):
    """Load and prepare training data with balanced sampling."""
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    full_dataset = datasets.ImageFolder(root=patches_dir, transform=transform)
    classes = full_dataset.classes
    
    # Subsample for faster experimentation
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
    
    train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, pin_memory=True)
    
    return train_loader, class_weights, len(dataset)


def create_optimizer(net, optimizer_name, learning_rate=0.0003):
    """Create optimizer based on name."""
    optimizer_name = optimizer_name.lower()
    
    if optimizer_name == 'adam':
        return optim.Adam(net.parameters(), lr=learning_rate, weight_decay=5e-4)
    elif optimizer_name == 'sgd':
        return optim.SGD(net.parameters(), lr=learning_rate, momentum=0.9, weight_decay=5e-4)
    elif optimizer_name == 'rmsprop':
        return optim.RMSprop(net.parameters(), lr=learning_rate, weight_decay=5e-4)
    elif optimizer_name == 'adamw':
        return optim.AdamW(net.parameters(), lr=learning_rate, weight_decay=5e-4)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")


def train_configuration(
    patches_dir,
    dropout_rate,
    optimizer_name,
    activation_fn,
    epochs=5,
    batch_size=32,
    learning_rate=0.0003,
    max_samples=200
):
    """Train model with specific hyperparameters and return results."""
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load data
    train_loader, class_weights, dataset_size = get_data_loaders(
        patches_dir, batch_size, max_samples
    )
    
    # Create model with modified dropout
    model = CNN()
    model.drop1.p = dropout_rate  # Modify dropout rate
    model.to(device)
    
    # Modify activation function if needed
    if activation_fn == 'sigmoid':
        # Replace ReLU in final FC layer
        original_fc = model.fc
        model.fc = nn.Sequential(
            nn.Linear(original_fc.in_features, original_fc.out_features),
            nn.Sigmoid()
        )
        # Copy weights
        model.fc[0].weight.data = original_fc.weight.data
        model.fc[0].bias.data = original_fc.bias.data
    elif activation_fn == 'tanh':
        original_fc = model.fc
        model.fc = nn.Sequential(
            nn.Linear(original_fc.in_features, original_fc.out_features),
            nn.Tanh()
        )
        model.fc[0].weight.data = original_fc.weight.data
        model.fc[0].bias.data = original_fc.bias.data
    # 'relu' is default, no change needed
    
    # Create optimizer and loss
    optimizer = create_optimizer(model, optimizer_name, learning_rate)
    weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    
    # Training loop
    epoch_losses = []
    epoch_accuracies = []
    training_start = time.time()
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        epoch_loss = total_loss / len(train_loader)
        epoch_acc = correct / total
        epoch_losses.append(epoch_loss)
        epoch_accuracies.append(epoch_acc)
    
    training_time = time.time() - training_start
    
    return {
        'dropout_rate': dropout_rate,
        'optimizer': optimizer_name,
        'activation': activation_fn,
        'epochs': epochs,
        'batch_size': batch_size,
        'learning_rate': learning_rate,
        'dataset_size': dataset_size,
        'final_accuracy': epoch_accuracies[-1],
        'best_accuracy': max(epoch_accuracies),
        'final_loss': epoch_losses[-1],
        'best_loss': min(epoch_losses),
        'epoch_accuracies': epoch_accuracies,
        'epoch_losses': epoch_losses,
        'training_time_seconds': training_time,
        'device': str(device)
    }


def run_hyperparameter_search(
    patches_dir='my_patches_casia',
    output_file='hyperparameter_results.json',
    epochs=5,
    max_samples=200
):
    """Run comprehensive hyperparameter search."""
    
    # Define search space
    dropout_rates = [0.3, 0.5, 0.7]
    optimizers = ['adam', 'sgd', 'rmsprop']
    activations = ['relu', 'sigmoid']
    
    # Calculate total experiments
    total_experiments = len(dropout_rates) * len(optimizers) * len(activations)
    
    print("=" * 70)
    print("HYPERPARAMETER TUNING EXPERIMENT")
    print("=" * 70)
    print(f"Dropout rates: {dropout_rates}")
    print(f"Optimizers: {optimizers}")
    print(f"Activations: {activations}")
    print(f"Epochs per config: {epochs}")
    print(f"Samples per class: {max_samples}")
    print(f"Total experiments: {total_experiments}")
    print("=" * 70)
    
    results = []
    experiment_num = 0
    
    # Run all combinations
    for dropout, optimizer, activation in product(dropout_rates, optimizers, activations):
        experiment_num += 1
        
        print(f"\n[{experiment_num}/{total_experiments}] Testing:")
        print(f"  Dropout: {dropout}")
        print(f"  Optimizer: {optimizer}")
        print(f"  Activation: {activation}")
        
        try:
            result = train_configuration(
                patches_dir=patches_dir,
                dropout_rate=dropout,
                optimizer_name=optimizer,
                activation_fn=activation,
                epochs=epochs,
                max_samples=max_samples
            )
            
            result['experiment_id'] = experiment_num
            result['timestamp'] = datetime.now().isoformat()
            result['success'] = True
            
            print(f"  ✓ Final Accuracy: {result['final_accuracy']:.4f}")
            print(f"  ✓ Best Accuracy: {result['best_accuracy']:.4f}")
            print(f"  ✓ Final Loss: {result['final_loss']:.4f}")
            print(f"  ✓ Time: {result['training_time_seconds']:.1f}s")
            
        except Exception as e:
            result = {
                'experiment_id': experiment_num,
                'dropout_rate': dropout,
                'optimizer': optimizer,
                'activation': activation,
                'success': False,
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }
            print(f"  ✗ Error: {e}")
        
        results.append(result)
        
        # Save intermediate results
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
        output_path = os.path.join(repo_root, 'data', 'output', output_file)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
    
    # Print summary
    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETE!")
    print("=" * 70)
    
    # Find best configuration
    successful_results = [r for r in results if r.get('success', False)]
    if successful_results:
        best_config = max(successful_results, key=lambda x: x['best_accuracy'])
        
        print("\n🏆 BEST CONFIGURATION:")
        print(f"  Dropout: {best_config['dropout_rate']}")
        print(f"  Optimizer: {best_config['optimizer']}")
        print(f"  Activation: {best_config['activation']}")
        print(f"  Best Accuracy: {best_config['best_accuracy']:.4f} ({best_config['best_accuracy']*100:.2f}%)")
        print(f"  Final Loss: {best_config['final_loss']:.4f}")
        
        # Top 5 configurations
        print("\n📊 TOP 5 CONFIGURATIONS:")
        top_5 = sorted(successful_results, key=lambda x: x['best_accuracy'], reverse=True)[:5]
        for i, config in enumerate(top_5, 1):
            print(f"\n  {i}. Accuracy: {config['best_accuracy']:.4f}")
            print(f"     Dropout={config['dropout_rate']}, Optimizer={config['optimizer']}, Activation={config['activation']}")
    
    print(f"\n📁 Results saved to: {output_path}")
    print("=" * 70)
    
    return results


def main():
    """Main entry point."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
    patches_dir = os.path.join(repo_root, 'my_patches_casia')
    
    if not os.path.exists(patches_dir):
        print(f"Error: Patches directory not found: {patches_dir}")
        print("Run build_casia_patches.py first to generate training patches.")
        return
    
    # Quick test (5 epochs) or full test (10 epochs)
    epochs = int(os.environ.get('TUNE_EPOCHS', '5'))
    max_samples = int(os.environ.get('TUNE_SAMPLES', '200'))
    
    results = run_hyperparameter_search(
        patches_dir=patches_dir,
        epochs=epochs,
        max_samples=max_samples
    )


if __name__ == '__main__':
    main()
