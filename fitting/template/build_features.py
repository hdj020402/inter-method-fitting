# TODO: Modify the database paths, energy column names, and index column names below.
import re
import pandas as pd
from collections import Counter, defaultdict
from tqdm import tqdm
from mol_conversion import GCNEncoder
from mlr import ParquetWriter

rmsd_db = pd.read_parquet('rmsd.parquet')

# Keep only the row with the smallest rmsd for each inchi
rmsd_db = rmsd_db.loc[
    rmsd_db.groupby('inchi')['rmsd'].idxmin()
    ].reset_index(drop=True)
print(f'Number of unique inchis: {len(rmsd_db)}')

def count_atoms(inchi: str) -> dict[str, int]:
    formula = inchi.split('/')[1]
    pattern = r'([A-Z][a-z]*)(\d*)'
    result = {}
    for elem, count in re.findall(pattern, formula):
        result[elem] = int(count) if count else 1
    return result

def get_gcn0_counts(gcn0: list) -> defaultdict[str, int]:
    counts = defaultdict(int)
    counts.update(Counter(gcn0))
    return counts

# TODO: Replace with actual database paths and energy columns
# Note: Some databases may need energy reconstruction (e.g., U0 - zpve)
method1_db = pd.read_parquet(
    '../../data/<method1_db>/properties.parquet',
    columns=['index', 'E']
    )
method2_db = pd.read_parquet(
    '../../data/<method2_db>/properties.parquet',
    columns=['index', 'E']
    )

E_method1 = dict(zip(method1_db['index'], method1_db['E']))
E_method2 = dict(zip(method2_db['index'], method2_db['E']))

gcn0_list = [
    "C40", "C30", "C31", "C20", "C21", "C22", "C10", "C11", "C12", "C13",
    "C02", "C04", "N40", "N30", "N31", "N20", "N21", "N22", "N10", "N11",
    "N12", "N13", "N01", "N03", "O20", "O10", "O11", "O02", "F10", "F01",
]
atom_list = ["H", "C", "N", "O", "F"]

feature_columns = atom_list + gcn0_list
# TODO: Adjust index column name and energy column names
target_columns = [
    'inchi', 'method1_index', 'method2_index', 'rmsd',
    'E_method1', 'E_method2',
]

with ParquetWriter(
    "feature.parquet",
    columns=feature_columns,
    row_group_size=100_000,
    compression="snappy",
) as f_writer, ParquetWriter(
    "target.parquet",
    columns=target_columns,
    row_group_size=100_000,
    compression="snappy",
) as t_writer:
    for _, row in tqdm(rmsd_db.iterrows(), total=len(rmsd_db)):
        inchi = row['inchi']
        encoder = GCNEncoder.from_inchi(inchi)
        atom_counts = defaultdict(int)
        atom_counts.update(count_atoms(inchi))
        gcn0_counts = get_gcn0_counts(encoder.encodings['gcn0'])
        feature_row = {a: atom_counts[a] for a in atom_list}
        feature_row.update({g: gcn0_counts[g] for g in gcn0_list})
        f_writer.append(feature_row)
        t_writer.append({
            'inchi': inchi,
            'method1_index': int(row['method1_index']),
            'method2_index': int(row['method2_index']),
            'rmsd': float(row['rmsd']),
            'E_method1': E_method1[row['method1_index']],
            'E_method2': E_method2[row['method2_index']],
        })
