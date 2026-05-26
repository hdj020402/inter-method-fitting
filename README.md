# Inter-Method Fitting

通过多元线性回归（MLR），建立不同量子化学计算方法之间目标量的预测模型。以 FDQC 数据库（M062X/cc-pVDZ）为基准，拟合到其他方法的对应量。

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
 1. calc_rmsd.py           匹配两个数据库中的相同分子，计算构象 RMSD
 2. build_features.py      构建原子计数 + GCN0 特征，生成 feature/target parquet
 3. run_mlr.py             在不同 RMSD 阈值下进行 OLS 多元线性回归拟合
 4. summary.py             汇总各阈值下的 MAE、RMSE、R² 指标
 5. analyze_coverage.py    统计选定阈值下各 GCN0 特征的覆盖情况（缺失/低频）
 6. find_candidates.py     从 FDQC 中查找含缺失/低频 GCN0 的候选结构，生成 gjf
 7. [external]             提交 Gaussian 任务进行几何优化
 8. filter_optimized.py    计算优化后结构与 FDQC 结构的 RMSD，筛选符合阈值的
 9. merge_supplement.py    将补充数据合并到已有 feature/target parquet
10. run_mlr.py             用合并后的数据重新拟合
11. summary.py             重新汇总拟合指标
```

所有脚本统一放在 `scripts/` 目录下，通过 `--config` 参数指定配置文件。
在工作目录（如 `fitting/<pair>/`）下运行，输出文件写入当前目录。

## 配置

每个方法对一个 YAML 配置文件，放在 `configs/` 下。实际配置文件被 gitignore，
`configs/example.yaml` 作为模板提交。

GCN0 特征定义在 `configs/gcn0_features.json`，所有方法对共享。

## 项目结构

```plain text
inter-method-fitting/
├── configs/
│   ├── example.yaml                            # 配置模板（git 跟踪）
│   ├── gcn0_features.json                      # 共享 GCN0 特征定义
│   └── <pair>.yaml                             # 实际配置（gitignore）
├── data/                                       # 原始数据
│   ├── fdqc/
│   │   ├── identifiers.parquet                 # 分子索引和 InChI
│   │   ├── properties.parquet                  # M062X/cc-pVDZ 属性
│   │   └── gcn0_index.json                     # {GCN0: [fdqc_index]} 映射
│   ├── qm9/
│   └── pc3m/
├── scripts/                                    # 统一脚本
│   ├── config_loader.py                        # YAML 配置加载与校验
│   ├── calc_rmsd.py                            # 步骤 1
│   ├── build_features.py                       # 步骤 2
│   ├── run_mlr.py                              # 步骤 3, 10
│   ├── summary.py                              # 步骤 4, 11
│   ├── analyze_coverage.py                     # 步骤 5
│   ├── find_candidates.py                      # 步骤 6
│   ├── filter_optimized.py                     # 步骤 8
│   ├── merge_supplement.py                     # 步骤 9
│   └── run_pipeline.sh                         # 管道命令合集
└── fitting/                                    # 各方法对的工作目录
    └── <method_pair>/
        ├── rmsd.parquet                        # 步骤 1 输出
        ├── feature.parquet                     # 步骤 2 输出
        ├── target.parquet                      # 步骤 2 输出
        ├── <m1>_to_<m2>/                       # 正向拟合 (步骤 3)
        │   ├── atom/rmsd_lt_*/                 # 仅原子计数特征
        │   └── atom_gcn0/rmsd_lt_*/            # 原子计数 + GCN0 特征
        ├── <m2>_to_<m1>/                       # 反向拟合 (步骤 3)
        └── supplement/                         # 补充数据中间产物
```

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
