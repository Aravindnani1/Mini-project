"""
Quick progress monitor for comprehensive tuning
Run this anytime to see current status
"""

import json
import os
from datetime import datetime

def check_progress():
    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    results_file = os.path.join(repo_root, 'data', 'output', 'comprehensive_tuning_results.json')
    
    if not os.path.exists(results_file):
        print("No results file yet. Training may still be starting up...")
        return
    
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    successful = [r for r in results if r.get('success', False)]
    total = 84
    
    print("=" * 80)
    print(f"PROGRESS: {len(results)}/{total} experiments ({len(results)/total*100:.1f}%)")
    print(f"Successful: {len(successful)}, Failed: {len(results)-len(successful)}")
    print("=" * 80)
    
    if successful:
        # Sort by accuracy
        top_5 = sorted(successful, key=lambda x: x['best_accuracy'], reverse=True)[:5]
        best_acc = top_5[0]['best_accuracy'] * 100
        
        print(f"\n🏆 BEST SO FAR: {best_acc:.2f}%")
        if best_acc >= 90:
            print("   🎯 TARGET ACHIEVED!")
        else:
            print(f"   ⏳ Still working toward 90% target...")
        
        print("\nTOP 5 CONFIGURATIONS:")
        for i, cfg in enumerate(top_5, 1):
            acc = cfg['best_accuracy'] * 100
            print(f"  {i}. {acc:.2f}% - dropout={cfg['dropout_rate']}, "
                  f"opt={cfg['optimizer']}, lr={cfg['learning_rate']}, "
                  f"epoch={cfg['best_epoch']}/{cfg['epochs_trained']}")
        
        # Estimate completion time
        if len(results) < total:
            # Average time per experiment
            avg_time = sum(r['training_time_seconds'] for r in successful) / len(successful)
            remaining = total - len(results)
            est_minutes = (remaining * avg_time) / 60
            print(f"\n⏱️  Estimated time remaining: ~{est_minutes:.0f} minutes")
    else:
        print("\nNo successful experiments yet...")
    
    print("=" * 80)
    print(f"Last updated: {datetime.now().strftime('%H:%M:%S')}")
    print("=" * 80)

if __name__ == '__main__':
    check_progress()
