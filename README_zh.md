# Inter-Method Fitting

通过多元线性回归（MLR），建立不同量子化学计算方法之间目标量的预测模型。
以 FDQC 数据库（M062X/cc-pVDZ）为结构银行（structure bank），支持三种场景：

- **场景 A**：两个方法都有预计算数据 → 完整 12 步 pipeline（含 init + merged 两轮拟合）
- **场景 B**：仅一个方法有预计算数据 → 从 structure bank 选结构，计算后直接拟合（一轮）
- **场景 C**：两个方法都无预计算数据 → 同上，两个方法都需要高斯计算

## 安装

```bash
# 克隆仓库
git clone https://github.com/hdj020402/inter-method-fitting.git
cd inter-method-fitting

# 安装所有依赖（含从 GitHub 拉取的 mlr 和 mol-conversion）
pip install .
```

`gjftools` 是本地包（未发布），需单独从本地路径安装：

```bash
pip install /path/to/gjftools/
```

外部依赖：supplement pipeline（步骤 7-9）需要 **Gaussian 16**（或兼容版本）。仅使用场景 A（两个方法都有预计算数据）则不需要 Gaussian。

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
 1. calc_rmsd.py           场景 A：匹配两数据库的相同分子（InChI），计算构象 RMSD
 2. build_features.py      构建原子计数 + GCN0 特征 → feature/target parquet
 3. run_mlr.py             在不同 RMSD 阈值下进行 OLS 拟合（correction / prediction）
 4. summary.py             汇总各阈值的 MAE、RMSE、R²
 5. analyze_coverage.py    统计各 GCN0 特征的覆盖情况（缺失/低频）
 6. find_candidates.py     从 structure bank 选候选结构，为需要计算的方法生成 .gjf
 7. [external]             提交 Gaussian → .log 放入 supplement/inputs/<method>/
 8. filter_optimized.py    比较双方优化后结构 RMSD，全量追踪（含失败），追加写入
 9. merge_supplement.py    仅合并 status=ok 的，输出 feature_merged / target_merged
10. analyze_coverage.py    合并后覆盖分析 → coverage/merged/
11. run_mlr.py             用合并后数据重新拟合
12. summary.py             最终汇总（含 correction 和 prediction 两种模式）
```

所有脚本通过 `--config` 参数指定 YAML 配置。在工作目录（`fitting/<pair>/`）下运行。

## 配置

### 主配置文件

每个方法对一个 YAML 配置文件，放在 `configs/` 下。实际配置文件被 gitignore，`configs/example.yaml` 作为模板提交。

```yaml
name: method_pair_name

# 全局结构银行：补充数据的取材地，可配置以保持灵活性
structure_bank:
  method: m062x_cc-pvdz              # 计算方法（与各 method 的 method 字段比较，判断是否需要高斯计算）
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
    label: m062x
    method: m062x_cc-pvdz           # 计算方法，经归一化（去特殊符 + 小写）后比较
    identifiers: ../data/fdqc/identifiers.parquet    # null = 无预计算数据
    properties: ../data/fdqc/properties.parquet       # null = 无预计算数据
    index_col: index
    inchi_col: InChI
    target_col: E
    structure_root: /path/to/db1/structures/         # identifiers 不为 null 时必填
    structure_pattern: "xyz/fd2024_{index:012d}.xyz"
    charge: 0
    model_file: null                # 高斯计算模板（null = 不需要计算）

  method2:
    name: b3lyp_6-31g_d
    label: b3lyp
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
    method1_target: E_m062x          # target.parquet 中的能量列名
    method2_target: E_b3lyp
    method1_index: fdqc_index        # target.parquet 中的分子索引列名
    method2_index: pc3m_index
  thresholds: [0.001, 0.005, 0.01, 0.05]
  mode: both                         # correction | prediction | both

supplement:
  threshold: 0.01                    # 活跃 RMSD 阈值
  min_count: 5                       # 每个 GCN0 最少分子数
  gcn0_per_type: null                # int 或 null（null = 从 coverage 自动 2×min）
```

**关键判断逻辑**：

- `has_data(method)`：`identifiers` 不为 null → 有预计算数据
- `same_method_as_bank(method, bank)`：method 的 `method` 字段与 bank 的 `method` 字段归一化后相等 → 可直接使用 bank 的 properties
- `needs_compute(method, bank)`：`model_file` 不为 null 且 method 与 bank 不同 → 需要高斯计算

### GCN0 特征

`configs/gcn0_features.json` 定义所有方法对共享的 GCN0 特征和原子类型：

```json
{
  "atoms": ["H", "C", "N", "O", "F"],
  "gcn0": ["C40", "C30", "C31", ...],
  "singletons": ["C02", "C04", "F01", "N01", "N03", "O02"]
}
```

`singletons` 中的 GCN0 类型在补充时被排除（罕见但物理有效的），不触发额外计算。

## 项目结构

```plain text
inter-method-fitting/
├── configs/
│   ├── example.yaml
│   ├── gcn0_features.json
│   └── <pair>.yaml                              # gitignored
├── data/                                         # 原始数据
│   ├── fdqc/
│   │   ├── identifiers.parquet                   # 分子索引 + InChI
│   │   ├── properties.parquet                    # M062X/cc-pVDZ 属性
│   │   └── gcn0_index.json                       # {GCN0: [index]} 映射
│   ├── qm9/
│   └── pc3m/
├── scripts/
│   ├── config_loader.py
│   ├── calc_rmsd.py                              # 步骤 1
│   ├── build_features.py                         # 步骤 2
│   ├── run_mlr.py                                # 步骤 3, 11
│   ├── summary.py                                # 步骤 4, 12
│   ├── analyze_coverage.py                       # 步骤 5, 10
│   ├── find_candidates.py                        # 步骤 6
│   ├── filter_optimized.py                       # 步骤 8
│   ├── merge_supplement.py                       # 步骤 9
│   └── run_pipeline.sh
└── fitting/
    └── <method_pair>/
        ├── rmsd.parquet                          # 步骤 1 输出
        ├── feature.parquet                       # 步骤 2 输出
        ├── target.parquet
        ├── feature_merged.parquet                # 步骤 9 输出
        ├── target_merged.parquet
        ├── correction/                           # correction mode 结果
        │   ├── <m1>_to_<m2>/
        │   │   ├── init/                         # 初始拟合
        │   │   │   ├── atom/rmsd_lt_*/
        │   │   │   └── atom_gcn0/rmsd_lt_*/
        │   │   └── merged/                       # 补充后拟合
        │   └── <m2>_to_<m1>/
        ├── prediction/                           # prediction mode 结果（纯结构→能量）
        └── supplement/
            ├── coverage/
            │   ├── init/                         # 补充前覆盖分析
            │   └── merged/                       # 补充后覆盖分析
            ├── inputs/
            │   ├── method1/                      # .gjf + .log 文件
            │   └── method2/
            ├── candidates.json                   # 多轮记录（追加不覆盖）
            └── filter_result.parquet             # 全量追踪，含 status 列
```

## 迭代补充

`find_candidates.py` 读取 `candidates.json` 中的所有历史轮次 indices 以排除已尝试分子。
`filter_result.parquet` 追加写入（按 round 去重），`merge_supplement.py` 仅合并 `status=ok` 的行。

status 取值：

- `ok`：正常完成
- `log_miss`：找不到 .log 文件
- `opt_fail`：Gaussian 非 Normal termination
- `energy_fail`：无法提取能量

## 拟合结果

能量单位：Hartree

### M062X/cc-pVDZ → B3LYP/6-31g(2df,p)

| method    | threshold | n_samples | MAE      | RMSE     | R²  |
|-----------|-----------|-----------|----------|----------|-----|
| atom      | 0.001     | 170       | 0.003746 | 0.004669 | 1.0 |
| atom      | 0.005     | 277       | 0.003505 | 0.004507 | 1.0 |
| atom      | 0.01      | 2630      | 0.004256 | 0.005388 | 1.0 |
| atom      | 0.05      | 16139     | 0.005052 | 0.006454 | 1.0 |
| atom_gcn0 | 0.001     | 170       | 0.001479 | 0.001870 | 1.0 |
| atom_gcn0 | 0.005     | 277       | 0.001591 | 0.002113 | 1.0 |
| atom_gcn0 | 0.01      | 2630      | 0.001651 | 0.002122 | 1.0 |
| atom_gcn0 | 0.05      | 16139     | 0.001677 | 0.002141 | 1.0 |

### M062X/cc-pVDZ → B3LYP/6-31g(d)

| method    | threshold | n_samples | MAE      | RMSE     | R²  |
|-----------|-----------|-----------|----------|----------|-----|
| atom      | 0.001     | 1         | 0.000000 | 0.000000 | 0.0 |
| atom      | 0.005     | 143       | 0.004296 | 0.006735 | 1.0 |
| atom      | 0.01      | 5044      | 0.004171 | 0.005560 | 1.0 |
| atom      | 0.05      | 56579     | 0.004951 | 0.006467 | 1.0 |
| atom_gcn0 | 0.001     | 1         | 0.000000 | 0.000000 | 0.0 |
| atom_gcn0 | 0.005     | 143       | 0.001666 | 0.002562 | 1.0 |
| atom_gcn0 | 0.01      | 5044      | 0.001808 | 0.002579 | 1.0 |
| atom_gcn0 | 0.05      | 56579     | 0.002139 | 0.002885 | 1.0 |

## License

MIT — 详见 [LICENSE](LICENSE)。

---

*[English docs](README.md)*
