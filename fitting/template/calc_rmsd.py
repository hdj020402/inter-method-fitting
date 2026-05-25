# TODO: Modify the database paths, structure roots, file formats (xyz/sdf), and index column names below.
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdMolAlign
from collections import defaultdict
from mol_conversion import MemoryConverter

# TODO: Replace method1_db/method2_db, method1_struc_root/method2_struc_root, and file patterns
method1_db = pd.read_parquet(
    '../../data/<method1_db>/identifiers.parquet',
    columns=['index', 'InChI']
    )
method1_struc_root = '<method1_structure_root>/'

method2_db = pd.read_parquet(
    '../../data/<method2_db>/identifiers.parquet',
    columns=['index', 'InChI']
    )
method2_struc_root = '<method2_structure_root>/'

# TODO: Adjust the identifier column name if different
common_inchis = sorted(set(method1_db['InChI']).intersection(set(method2_db['InChI'])))
num_common_inchis = len(common_inchis)
print(f"Found {num_common_inchis} common InChI strings.")

result_dict = defaultdict(list)
for i, inchi in enumerate(common_inchis):
    method1_entries: pd.DataFrame = method1_db[method1_db['InChI'] == inchi]
    method2_entries: pd.DataFrame = method2_db[method2_db['InChI'] == inchi]

    print(f"{i+1} / {num_common_inchis} | InChI: {inchi}")

    try:
        for _, row_method1 in method1_entries.iterrows():
            method1_index = row_method1['index']
            # TODO: Adjust file path pattern and format (xyz vs sdf)
            with open(method1_struc_root + f"xyz/<method1_file_prefix>_{method1_index:012d}.xyz") as f:
                method1_xyz = f.read()
            method1_mol = MemoryConverter.xyz_to_rdkit_mol(method1_xyz, total_charge=0)
            for _, row_method2 in method2_entries.iterrows():
                method2_index = row_method2['index']
                # TODO: Adjust file path pattern and format
                with open(method2_struc_root + f"xyz/<method2_file_prefix>_{method2_index:09d}.xyz") as f:
                    method2_xyz = f.read()
                method2_mol = MemoryConverter.xyz_to_rdkit_mol(method2_xyz, total_charge=0)
                rmsd = rdMolAlign.GetBestRMS(method1_mol, method2_mol)
                result_dict['inchi'].append(inchi)
                result_dict['method1_index'].append(method1_index)
                result_dict['method2_index'].append(method2_index)
                result_dict['rmsd'].append(rmsd)
    except Exception as e:
        print(f"Error! {e}")
print(f'{len(result_dict["inchi"])} inchis are successfully processed.')
pd.DataFrame(result_dict).to_parquet('rmsd.parquet')

print(f'Done!')
