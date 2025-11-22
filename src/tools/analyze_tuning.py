"""
Analyze hyperparameter tuning results
Reads hyperparameter_results.json and displays insights
"""

import json
import os
import sys
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def load_results(json_path='data/output/hyperparameter_results.json'):
    """Load results from JSON file."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
    full_path = os.path.join(repo_root, json_path)
    
    if not os.path.exists(full_path):
        print(f"Error: Results file not found: {full_path}")
        print("Run hyperparameter_tuning.py first.")
        return None
    
    with open(full_path, 'r') as f:
        return json.load(f)


def analyze_results(results):
    """Analyze and display hyperparameter tuning results."""
    
    successful = [r for r in results if r.get('success', False)]
    failed = [r for r in results if not r.get('success', False)]
    
    print("=" * 80)
    print("HYPERPARAMETER TUNING ANALYSIS")
    print("=" * 80)
    print(f"Total experiments: {len(results)}")
    print(f"Successful: {len(successful)}")
    print(f"Failed: {len(failed)}")
    print("=" * 80)
    
    if not successful:
        print("\nNo successful experiments to analyze.")
        return
    
    # ===== BEST OVERALL =====
    print("\n🏆 TOP 10 BEST CONFIGURATIONS (by accuracy):")
    print("-" * 80)
    top_10 = sorted(successful, key=lambda x: x['best_accuracy'], reverse=True)[:10]
    
    for i, config in enumerate(top_10, 1):
        print(f"\n{i}. Best Accuracy: {config['best_accuracy']:.4f} ({config['best_accuracy']*100:.2f}%)")
        print(f"   Final Accuracy: {config['final_accuracy']:.4f}")
        print(f"   Final Loss: {config['final_loss']:.4f}")
        print(f"   Dropout: {config['dropout_rate']}")
        print(f"   Optimizer: {config['optimizer']}")
        print(f"   Activation: {config['activation']}")
        print(f"   Training Time: {config['training_time_seconds']:.1f}s")
    
    # ===== DROPOUT ANALYSIS =====
    print("\n" + "=" * 80)
    print("📊 DROPOUT RATE ANALYSIS")
    print("=" * 80)
    
    dropout_stats = defaultdict(list)
    for r in successful:
        dropout_stats[r['dropout_rate']].append(r['best_accuracy'])
    
    dropout_summary = []
    for dropout, accuracies in sorted(dropout_stats.items()):
        avg_acc = sum(accuracies) / len(accuracies)
        max_acc = max(accuracies)
        min_acc = min(accuracies)
        dropout_summary.append((dropout, avg_acc, max_acc, min_acc, len(accuracies)))
    
    dropout_summary.sort(key=lambda x: x[1], reverse=True)
    
    print(f"\n{'Dropout':<10} {'Avg Acc':<10} {'Max Acc':<10} {'Min Acc':<10} {'Count':<10}")
    print("-" * 80)
    for dropout, avg, max_acc, min_acc, count in dropout_summary:
        print(f"{dropout:<10.1f} {avg:<10.4f} {max_acc:<10.4f} {min_acc:<10.4f} {count:<10}")
    
    best_dropout = dropout_summary[0]
    print(f"\n✓ Best dropout rate: {best_dropout[0]} (avg accuracy: {best_dropout[1]:.4f})")
    
    # ===== OPTIMIZER ANALYSIS =====
    print("\n" + "=" * 80)
    print("⚙️  OPTIMIZER ANALYSIS")
    print("=" * 80)
    
    optimizer_stats = defaultdict(list)
    for r in successful:
        optimizer_stats[r['optimizer']].append(r['best_accuracy'])
    
    optimizer_summary = []
    for opt, accuracies in optimizer_stats.items():
        avg_acc = sum(accuracies) / len(accuracies)
        max_acc = max(accuracies)
        min_acc = min(accuracies)
        optimizer_summary.append((opt, avg_acc, max_acc, min_acc, len(accuracies)))
    
    optimizer_summary.sort(key=lambda x: x[1], reverse=True)
    
    print(f"\n{'Optimizer':<15} {'Avg Acc':<10} {'Max Acc':<10} {'Min Acc':<10} {'Count':<10}")
    print("-" * 80)
    for opt, avg, max_acc, min_acc, count in optimizer_summary:
        print(f"{opt:<15} {avg:<10.4f} {max_acc:<10.4f} {min_acc:<10.4f} {count:<10}")
    
    best_optimizer = optimizer_summary[0]
    print(f"\n✓ Best optimizer: {best_optimizer[0]} (avg accuracy: {best_optimizer[1]:.4f})")
    
    # ===== ACTIVATION ANALYSIS =====
    print("\n" + "=" * 80)
    print("🔥 ACTIVATION FUNCTION ANALYSIS")
    print("=" * 80)
    
    activation_stats = defaultdict(list)
    for r in successful:
        activation_stats[r['activation']].append(r['best_accuracy'])
    
    activation_summary = []
    for act, accuracies in activation_stats.items():
        avg_acc = sum(accuracies) / len(accuracies)
        max_acc = max(accuracies)
        min_acc = min(accuracies)
        activation_summary.append((act, avg_acc, max_acc, min_acc, len(accuracies)))
    
    activation_summary.sort(key=lambda x: x[1], reverse=True)
    
    print(f"\n{'Activation':<15} {'Avg Acc':<10} {'Max Acc':<10} {'Min Acc':<10} {'Count':<10}")
    print("-" * 80)
    for act, avg, max_acc, min_acc, count in activation_summary:
        print(f"{act:<15} {avg:<10.4f} {max_acc:<10.4f} {min_acc:<10.4f} {count:<10}")
    
    best_activation = activation_summary[0]
    print(f"\n✓ Best activation: {best_activation[0]} (avg accuracy: {best_activation[1]:.4f})")
    
    # ===== COMBINED RECOMMENDATIONS =====
    print("\n" + "=" * 80)
    print("💡 RECOMMENDATIONS")
    print("=" * 80)
    
    best_overall = top_10[0]
    print(f"\n1. BEST SINGLE CONFIGURATION:")
    print(f"   Dropout: {best_overall['dropout_rate']}")
    print(f"   Optimizer: {best_overall['optimizer']}")
    print(f"   Activation: {best_overall['activation']}")
    print(f"   Accuracy: {best_overall['best_accuracy']:.4f} ({best_overall['best_accuracy']*100:.2f}%)")
    
    print(f"\n2. BEST AVERAGE PERFORMERS:")
    print(f"   Dropout: {best_dropout[0]} (avg: {best_dropout[1]:.4f})")
    print(f"   Optimizer: {best_optimizer[0]} (avg: {best_optimizer[1]:.4f})")
    print(f"   Activation: {best_activation[0]} (avg: {best_activation[1]:.4f})")
    
    # Most stable (lowest variance)
    dropout_variance = defaultdict(list)
    for r in successful:
        dropout_variance[r['dropout_rate']].append(r['best_accuracy'])
    
    stable_dropout = min(dropout_variance.items(), 
                        key=lambda x: max(x[1]) - min(x[1]) if len(x[1]) > 1 else float('inf'))
    
    print(f"\n3. MOST STABLE (lowest variance):")
    print(f"   Dropout: {stable_dropout[0]} (range: {max(stable_dropout[1]) - min(stable_dropout[1]):.4f})")
    
    print("\n" + "=" * 80)


def export_csv_summary(results, output_path='data/output/tuning_summary.csv'):
    """Export summary to CSV for easy viewing."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
    full_path = os.path.join(repo_root, output_path)
    
    successful = [r for r in results if r.get('success', False)]
    if not successful:
        return
    
    import csv
    with open(full_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Experiment', 'Dropout', 'Optimizer', 'Activation',
            'Best_Accuracy', 'Final_Accuracy', 'Final_Loss', 'Time_s'
        ])
        
        for r in successful:
            writer.writerow([
                r['experiment_id'],
                r['dropout_rate'],
                r['optimizer'],
                r['activation'],
                f"{r['best_accuracy']:.4f}",
                f"{r['final_accuracy']:.4f}",
                f"{r['final_loss']:.4f}",
                f"{r['training_time_seconds']:.1f}"
            ])
    
    print(f"\n📄 CSV summary saved to: {full_path}")


def main():
    """Main entry point."""
    results = load_results()
    
    if results is None:
        return
    
    analyze_results(results)
    export_csv_summary(results)
    
    print("\n✓ Analysis complete!")


if __name__ == '__main__':
    main()
