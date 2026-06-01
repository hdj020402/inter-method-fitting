# Inter-Method Fitting

Predict energy differences between quantum chemistry methods using multi-linear regression (MLR).
Uses the FDQC database (M062X/cc-pVDZ) as a structure bank and supports three scenarios:

- **Scenario A**: Both methods have pre-computed data → full 12-step pipeline (init + merged rounds)
- **Scenario B**: Only one method has pre-computed data → select structures from bank, compute, then fit (single round)
- **Scenario C**: Neither method has pre-computed data → both methods require Gaussian calculations

## Installation

```bash
# Clone the repo
git clone https://github.com/hdj020402/inter-method-fitting.git
cd inter-method-fitting

# Install with all dependencies (including mlr and mol-conversion from GitHub)
pip install .
```

`gjftools` is a local package (not yet published); install separately from its local path:

```bash
pip install /path/to/gjftools/
```

External dependency: **Gaussian 16** (or compatible) is required for the supplement pipeline (Steps 7-9). If you only use Scenario A (both methods have pre-computed data), Gaussian is not needed.

## Quick Start

```bash
# 1. Create a config from the example
cp configs/example.yaml configs/my_pair.yaml
# Edit configs/my_pair.yaml with your method pair details

# 2. Run the pipeline (copy-paste section by section)
CONFIG="../../configs/my_pair.yaml" DIR="fitting/my_pair" bash scripts/run_pipeline.sh
```

## Pipeline

```plain text
 1. calc_rmsd.py           Scenario A: match molecules by InChI, compute conformational RMSD
 2. build_features.py      Build atom counts + GCN0 features → feature/target parquet files
 3. run_mlr.py             OLS fitting at multiple RMSD thresholds (correction / prediction)
 4. summary.py             Summarize MAE, RMSE, R² per threshold
 5. analyze_coverage.py    Analyze GCN0 feature coverage (missing / low-frequency)
 6. find_candidates.py     Select candidate structures from bank, generate .gjf for methods needing computation
 7. [external]             Submit Gaussian jobs → place .log in supplement/inputs/<method>/
 8. filter_optimized.py    Compare optimized structures (RMSD), full tracking with failure status, appends to parquet
 9. merge_supplement.py    Merge only status=ok rows → feature_merged / target_merged
10. analyze_coverage.py    Post-merge coverage analysis → coverage/merged/
11. run_mlr.py             Re-fit with merged data
12. summary.py             Final summary (both correction and prediction modes)
```

All scripts accept `--config` to specify the YAML config. Run from the working directory (`fitting/<pair>/`).

## Configuration

### Main Config File

One YAML config per method pair, placed under `configs/`. Actual configs are gitignored; `configs/example.yaml` is committed as a template.

```yaml
name: method_pair_name

# Global structure bank: source for supplement structures
structure_bank:
  method: m062x_cc-pvdz              # computational method (compared with each method's "method" field)
  identifiers: ../data/fdqc/identifiers.parquet
  properties: ../data/fdqc/properties.parquet
  index_col: index
  inchi_col: InChI
  target_col: E
  structure_root: /path/to/fdqc/structures/
  structure_pattern: "xyz/fd2024_{index:012d}.xyz"
  charge: 0
  gcn0_index: ../data/fdqc/gcn0_index.json

databases:
  method1:
    name: m062x_cc-pvdz
    label: m062x                      # short label for directory naming (must be unique)
    method: m062x_cc-pvdz             # normalized (strip non-alnum + lowercase) for comparison
    identifiers: ../data/fdqc/identifiers.parquet    # null = no pre-computed data
    properties: ../data/fdqc/properties.parquet       # null = no pre-computed data
    index_col: index
    inchi_col: InChI
    target_col: E
    structure_root: /path/to/db1/structures/         # required when identifiers is not null
    structure_pattern: "xyz/fd2024_{index:012d}.xyz"
    charge: 0
    model_file: null                  # Gaussian template (null = no computation needed)

  method2:
    name: b3lyp_6-31g_d
    label: b3lyp                      # must differ from method1.label
    method: b3lyp_6-31g_d
    identifiers: ../data/pc3m/identifiers.parquet
    properties: ../data/pc3m/properties.parquet
    index_col: index
    inchi_col: InChI
    target_col: E
    structure_root: /path/to/db2/structures/
    structure_pattern: "xyz/{index:09d}.xyz"
    charge: 0
    model_file: ../fitting/<pair>/supplement/.model.gjf

fitting:
  target_columns:
    method1_target: E_m062x          # energy column name in target.parquet
    method2_target: E_b3lyp
    method1_index: fdqc_index        # molecule index column in target.parquet
    method2_index: pc3m_index
  thresholds: [0.001, 0.005, 0.01, 0.05]
  mode: both                         # correction | prediction | both

supplement:
  threshold: 0.01                    # active RMSD threshold
  min_count: 5                       # minimum molecules per GCN0 type
  gcn0_per_type: null                # int or null (null = auto 2× min well-covered)
```

**Key decision functions**:

- `has_data(method)`: `identifiers` is not null → method has pre-computed data
- `same_method_as_bank(method, bank)`: the method's `method` field equals the bank's `method` after normalization → can reuse bank properties directly
- `needs_compute(method, bank)`: `model_file` is not null AND method differs from bank → requires Gaussian computation

### GCN0 Features

`configs/gcn0_features.json` defines GCN0 features and atom types shared across all method pairs:

```json
{
  "atoms": ["H", "C", "N", "O", "F"],
  "gcn0": ["C40", "C30", "C31", "..."],
  "singletons": ["C02", "C04", "F01", "N01", "N03", "O02"]
}
```

`singletons` are GCN0 types excluded from supplement selection (rare but physically valid), so they do not trigger extra computation.

## Project Structure

```plain text
inter-method-fitting/
├── configs/
│   ├── example.yaml
│   ├── gcn0_features.json
│   └── <pair>.yaml                              # gitignored
├── data/                                         # raw data
│   ├── fdqc/
│   │   ├── identifiers.parquet                   # molecule index + InChI
│   │   ├── properties.parquet                    # M062X/cc-pVDZ properties
│   │   └── gcn0_index.json                       # {GCN0: [index]} mapping
│   ├── qm9/
│   └── pc3m/
├── scripts/
│   ├── config_loader.py
│   ├── calc_rmsd.py                              # step 1
│   ├── build_features.py                         # step 2
│   ├── run_mlr.py                                # step 3, 11
│   ├── summary.py                                # step 4, 12
│   ├── analyze_coverage.py                       # step 5, 10
│   ├── find_candidates.py                        # step 6
│   ├── filter_optimized.py                       # step 8
│   ├── merge_supplement.py                       # step 9
│   └── run_pipeline.sh
└── fitting/
    └── <method_pair>/
        ├── rmsd.parquet                          # step 1 output
        ├── feature.parquet                       # step 2 output
        ├── target.parquet
        ├── feature_merged.parquet                # step 9 output
        ├── target_merged.parquet
        ├── correction/                           # correction mode results
        │   ├── <m1>_to_<m2>/
        │   │   ├── init/                         # initial fit
        │   │   │   ├── atom/rmsd_lt_*/
        │   │   │   └── atom_gcn0/rmsd_lt_*/
        │   │   └── merged/                       # post-supplement fit
        │   └── <m2>_to_<m1>/
        ├── prediction/                           # prediction mode results (structure → energy)
        └── supplement/
            ├── coverage/
            │   ├── init/                         # pre-supplement analysis
            │   └── merged/                       # post-supplement analysis
            ├── inputs/
            │   ├── method1/                      # .gjf + .log files
            │   └── method2/
            ├── candidates.json                   # multi-round record (appends, no overwrite)
            └── filter_result.parquet             # full tracking, includes status column
```

## Iterative Supplement

`find_candidates.py` reads all historical round indices from `candidates.json` to avoid re-selecting previously attempted molecules. `filter_result.parquet` appends results (de-duplicated by round), and `merge_supplement.py` only merges rows with `status=ok`.

Status values:

- `ok`: normal completion
- `log_miss`: .log file not found
- `opt_fail`: Gaussian did not terminate normally
- `energy_fail`: could not extract energy

## License

MIT — see [LICENSE](LICENSE) for details.

---

*[中文文档](README_zh.md)*
