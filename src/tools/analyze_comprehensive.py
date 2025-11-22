"""
Analyze comprehensive tuning results
Focused on finding configurations that achieve 90-95% accuracy
"""

import json
import os
import sys
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def load_results(json_path='data/output/comprehensive_tuning_results.json'):
    """Load results from JSON file."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
    full_path = os.path.join(repo_root, json_path)
    
    if not os.path.exists(full_path):
        print(f"Error: Results file not found: {full_path}")
        print("Run comprehensive_tuning.py first.")
        return None
    
    with open(full_path, 'r') as f:
        return json.load(f)


def analyze_comprehensive_results(results):
    """Detailed analysis of comprehensive tuning results."""
    
    successful = [r for r in results if r.get('success', False)]
    failed = [r for r in results if not r.get('success', False)]
    
    print("=" * 100)
    print("COMPREHENSIVE HYPERPARAMETER TUNING ANALYSIS")
    print("Target: 90-95% Accuracy | Classifier: Sigmoid (Binary)")
    print("=" * 100)
    print(f"Total experiments: {len(results)}")
    print(f"Successful: {len(successful)}")
    print(f"Failed: {len(failed)}")
    print("=" * 100)
    
    if not successful:
        print("\nNo successful experiments to analyze.")
        return
    
    # Check target achievement
    target_90 = [r for r in successful if r['best_accuracy'] >= 0.90]
    target_95 = [r for r in successful if r['best_accuracy'] >= 0.95]
    
    print(f"\n🎯 TARGET ACHIEVEMENT:")
    print(f"  Configs with ≥90% accuracy: {len(target_90)}")
    print(f"  Configs with ≥95% accuracy: {len(target_95)}")
    
    # ===== TOP CONFIGURATIONS =====
    print("\n" + "=" * 100)
    print("🏆 TOP 15 BEST CONFIGURATIONS")
    print("=" * 100)
    
    top_15 = sorted(successful, key=lambda x: x['best_accuracy'], reverse=True)[:15]
    
    print(f"\n{'Rank':<6} {'Accuracy':<10} {'Dropout':<10} {'Optimizer':<12} {'LR':<10} {'Epoch':<8} {'Time(s)':<10}")
    print("-" * 100)
    
    for i, config in enumerate(top_15, 1):
        acc = config['best_accuracy'] * 100
        marker = "🎯" if acc >= 90 else "  "
        print(f"{marker} {i:<4} {acc:6.2f}%    {config['dropout_rate']:<10.1f} "
              f"{config['optimizer']:<12} {config['learning_rate']:<10.5f} "
              f"{config['best_epoch']:<8} {config['training_time_seconds']:<10.1f}")
    
    # ===== DETAILED TOP 5 =====
    print("\n" + "=" * 100)
    print("📋 DETAILED TOP 5 ANALYSIS")
    print("=" * 100)
    
    for i, config in enumerate(top_15[:5], 1):
        print(f"\n{i}. ACCURACY: {config['best_accuracy']*100:.2f}%")
        print(f"   Configuration:")
        print(f"     - Dropout Rate: {config['dropout_rate']}")
        print(f"     - Optimizer: {config['optimizer']}")
        print(f"     - Learning Rate: {config['learning_rate']}")
        print(f"     - Classifier: {config['classifier']}")
        print(f"   Training:")
        print(f"     - Best Epoch: {config['best_epoch']} / {config['epochs_trained']}")
        print(f"     - Final Loss: {config['final_loss']:.4f}")
        print(f"     - Training Time: {config['training_time_seconds']:.1f}s")
        print(f"   Improvement Trend:")
        if len(config.get('history', {}).get('accuracy', [])) > 0:
            accs = config['history']['accuracy']
            print(f"     - Initial: {accs[0]*100:.2f}%")
            print(f"     - Final: {accs[-1]*100:.2f}%")
            print(f"     - Improvement: +{(accs[-1] - accs[0])*100:.2f}%")
    
    # ===== PARAMETER ANALYSIS =====
    print("\n" + "=" * 100)
    print("📊 DROPOUT RATE ANALYSIS")
    print("=" * 100)
    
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
    
    print(f"\n{'Dropout':<12} {'Avg Acc':<12} {'Max Acc':<12} {'Min Acc':<12} {'Count':<10}")
    print("-" * 100)
    for dropout, avg, max_acc, min_acc, count in dropout_summary:
        print(f"{dropout:<12.1f} {avg*100:<12.2f} {max_acc*100:<12.2f} {min_acc*100:<12.2f} {count:<10}")
    
    best_dropout = dropout_summary[0]
    print(f"\n✓ Best dropout rate: {best_dropout[0]} (avg: {best_dropout[1]*100:.2f}%, max: {best_dropout[2]*100:.2f}%)")
    
    # ===== OPTIMIZER ANALYSIS =====
    print("\n" + "=" * 100)
    print("⚙️  OPTIMIZER ANALYSIS")
    print("=" * 100)
    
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
    
    print(f"\n{'Optimizer':<15} {'Avg Acc':<12} {'Max Acc':<12} {'Min Acc':<12} {'Count':<10}")
    print("-" * 100)
    for opt, avg, max_acc, min_acc, count in optimizer_summary:
        print(f"{opt:<15} {avg*100:<12.2f} {max_acc*100:<12.2f} {min_acc*100:<12.2f} {count:<10}")
    
    best_optimizer = optimizer_summary[0]
    print(f"\n✓ Best optimizer: {best_optimizer[0]} (avg: {best_optimizer[1]*100:.2f}%, max: {best_optimizer[2]*100:.2f}%)")
    
    # ===== LEARNING RATE ANALYSIS =====
    print("\n" + "=" * 100)
    print("📈 LEARNING RATE ANALYSIS")
    print("=" * 100)
    
    lr_stats = defaultdict(list)
    for r in successful:
        lr_stats[r['learning_rate']].append(r['best_accuracy'])
    
    lr_summary = []
    for lr, accuracies in lr_stats.items():
        avg_acc = sum(accuracies) / len(accuracies)
        max_acc = max(accuracies)
        min_acc = min(accuracies)
        lr_summary.append((lr, avg_acc, max_acc, min_acc, len(accuracies)))
    
    lr_summary.sort(key=lambda x: x[1], reverse=True)
    
    print(f"\n{'Learning Rate':<15} {'Avg Acc':<12} {'Max Acc':<12} {'Min Acc':<12} {'Count':<10}")
    print("-" * 100)
    for lr, avg, max_acc, min_acc, count in lr_summary:
        print(f"{lr:<15.5f} {avg*100:<12.2f} {max_acc*100:<12.2f} {min_acc*100:<12.2f} {count:<10}")
    
    best_lr = lr_summary[0]
    print(f"\n✓ Best learning rate: {best_lr[0]:.5f} (avg: {best_lr[1]*100:.2f}%, max: {best_lr[2]*100:.2f}%)")
    
    # ===== RECOMMENDATIONS =====
    print("\n" + "=" * 100)
    print("💡 RECOMMENDATIONS FOR PRESENTATION")
    print("=" * 100)
    
    best_overall = top_15[0]
    print(f"\n1. OPTIMAL CONFIGURATION (Highest Accuracy: {best_overall['best_accuracy']*100:.2f}%):")
    print(f"   - Dropout Rate: {best_overall['dropout_rate']}")
    print(f"   - Optimizer: {best_overall['optimizer']}")
    print(f"   - Learning Rate: {best_overall['learning_rate']}")
    print(f"   - Classifier: Sigmoid (Binary)")
    print(f"   - Training Epochs: {best_overall['best_epoch']}")
    
    print(f"\n2. CONSISTENT PERFORMERS (Best Average):")
    print(f"   - Dropout: {best_dropout[0]} (most consistent)")
    print(f"   - Optimizer: {best_optimizer[0]} (best overall)")
    print(f"   - Learning Rate: {best_lr[0]:.5f} (optimal convergence)")
    
    print(f"\n3. KEY FINDINGS:")
    print(f"   - Total configurations tested: {len(successful)}")
    print(f"   - Configurations achieving ≥90%: {len(target_90)}")
    print(f"   - Best accuracy achieved: {top_15[0]['best_accuracy']*100:.2f}%")
    print(f"   - Sigmoid classifier used for binary classification")
    print(f"   - Early stopping with patience=5 epochs")
    
    if len(target_90) > 0:
        print(f"\n4. TARGET ACHIEVEMENT:")
        print(f"   ✅ Successfully achieved 90%+ accuracy")
        print(f"   Best configs for 90%+:")
        for i, cfg in enumerate(target_90[:3], 1):
            print(f"      {i}. {cfg['best_accuracy']*100:.2f}% - dropout={cfg['dropout_rate']}, "
                  f"opt={cfg['optimizer']}, lr={cfg['learning_rate']}")
    else:
        print(f"\n4. IMPROVEMENT SUGGESTIONS:")
        print(f"   - Current best: {top_15[0]['best_accuracy']*100:.2f}%")
        print(f"   - Consider: More training data, deeper architecture, or ensemble methods")
        print(f"   - Data quality: Ensure authentic vs tampered images are clearly distinguishable")
    
    print("\n" + "=" * 100)


def export_results_csv(results, output_path='data/output/comprehensive_tuning_summary.csv'):
    """Export full results to CSV."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
    full_path = os.path.join(repo_root, output_path)
    
    successful = [r for r in results if r.get('success', False)]
    if not successful:
        return
    
    import csv
    with open(full_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'Rank', 'Experiment_ID', 'Accuracy_%', 'Dropout', 'Optimizer', 
            'Learning_Rate', 'Classifier', 'Best_Epoch', 'Total_Epochs',
            'Final_Loss', 'Training_Time_s', 'Timestamp'
        ])
        
        sorted_results = sorted(successful, key=lambda x: x['best_accuracy'], reverse=True)
        
        for rank, r in enumerate(sorted_results, 1):
            writer.writerow([
                rank,
                r['experiment_id'],
                f"{r['best_accuracy']*100:.2f}",
                r['dropout_rate'],
                r['optimizer'],
                r['learning_rate'],
                r['classifier'],
                r['best_epoch'],
                r['epochs_trained'],
                f"{r['final_loss']:.4f}",
                f"{r['training_time_seconds']:.1f}",
                r['timestamp']
            ])
    
    print(f"\n📄 CSV export saved to: {full_path}")


def main():
    """Main entry point."""
    results = load_results()
    
    if results is None:
        return
    
    analyze_comprehensive_results(results)
    export_results_csv(results)
    
    print("\n✓ Analysis complete!")


if __name__ == '__main__':
    main()
