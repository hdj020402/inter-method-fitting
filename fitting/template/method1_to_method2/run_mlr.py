# TODO: Adjust energy column names to match those in target.parquet
from pathlib import Path
import numpy as np
import pandas as pd
from mlr import ParquetDataset, MLR, setup_logging

setup_logging('DEBUG')

gcn0_list = [
    "C40", "C30", "C31", "C20", "C21", "C22", "C10", "C11", "C12", "C13",
    "C02", "C04", "N40", "N30", "N31", "N20", "N21", "N22", "N10", "N11",
    "N12", "N13", "N01", "N03", "O20", "O10", "O11", "O02", "F10", "F01",
]
atom_list = ["H", "C", "N", "O", "F"]

target_db = pd.read_parquet('../target.parquet')

# TODO: Replace 'E_method1' and 'E_method2' with actual column names from build_features.py
def fitting(rmsd_threshold: float, feature_cols: list, method_name: str):
    index_filter = target_db.index[target_db['rmsd'] < rmsd_threshold].tolist()
    tag = f"rmsd_lt_{rmsd_threshold}".replace('.', 'p')
    out_dir = Path(method_name) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = ParquetDataset(
        '../feature.parquet',
        feature_columns=['pred'] + feature_cols,
        external_columns={
            'pred': np.array(target_db['E_method1']),
            'target': np.array(target_db['E_method2']),
        },
        target_column='target',
        index_filter=index_filter,
    )
    model = MLR(method='ols')
    metrics = model.fit(ds, metrics=['MAE', 'R2', 'RMSE'])
    model.save(str(out_dir / 'fitting.json'), extra_info=metrics)
    model.save_predictions(ds, str(out_dir / 'prediction.parquet'))

for thr in [0.001, 0.005, 0.01, 0.05]:
    fitting(thr, atom_list, 'atom')
    fitting(thr, atom_list + gcn0_list, 'atom_gcn0')
