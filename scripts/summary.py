import json
from pathlib import Path

methods = ['atom', 'atom_gcn0']
thresholds = [0.001, 0.005, 0.01, 0.05]

print(f"{'method':<12} {'threshold':<12} {'n_samples':<12} {'MAE':<12} {'RMSE':<12} {'R2':<12}")
print("-" * 72)

for method in methods:
    for thr in thresholds:
        tag = f"rmsd_lt_{thr}".replace('.', 'p')
        path = Path(method) / tag / 'fitting.json'
        with open(path) as f:
            data = json.load(f)
        n_samples = data['n_samples']
        metrics = data['metrics']
        mae = metrics['MAE']
        rmse = metrics['RMSE']
        r2 = metrics['R2']
        print(f"{method:<12} {thr:<12} {n_samples:<12} {mae:<12.6f} {rmse:<12.6f} {r2:<12.6f}")
