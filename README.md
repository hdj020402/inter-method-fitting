# Inter-Method Fitting

通过多元线性回归（MLR），建立不同量子化学计算方法之间能量差的预测模型。以 FDQC 数据库（M062X/cc-pVDZ）为基准，拟合到其他方法的能量。

## Fitting Pipeline

```plain text
1. calc_rmsd.py           匹配两个数据库中的相同分子，计算构象 RMSD
2. build_features.py      构建原子计数 + GCN0 特征，生成 feature/target parquet
3. run_mlr.py             在不同 RMSD 阈值下进行 OLS 多元线性回归拟合
4. summary.py             汇总各阈值下的 MAE、RMSE、R² 指标
5. analyze_coverage.py    统计选定阈值下各 GCN0 特征的覆盖情况（缺失/低频）
6. find_candidates.py     从 FDQC 中查找含缺失/低频 GCN0 的候选结构
7. optimization           用 FDQC 结构作为输入，在目标方法水平下进行几何优化
8. filter_optimized.py    计算优化后结构与 FDQC 结构的 RMSD，筛选符合阈值的
9. merge_supplement.py    将补充数据生成新的 parquet 或合并到已有数据中
10. run_mlr.py            用合并后的数据重新拟合
11. summary.py            重新汇总拟合指标
```

每一步都在对应的方法对目录（如 `fitting/m062x_cc-pvdz_vs_b3lyp_6-31g_d/`）下运行，输入输出文件也在该目录中。

## 脚本使用

### 方法对目录下的脚本

在对应方法对目录下直接运行：

```bash
cd fitting/m062x_cc-pvdz_vs_b3lyp_6-31g_d/
python calc_rmsd.py
python build_features.py
python run_mlr.py
```

这些脚本的数据源、列名等参数已硬编码在各自文件中，不同方法对的脚本有差异（如 QM9 用 SDF 文件 + `U0 - zpve` 计算能量，PC3M 用 XYZ 文件 + 直接读取 `E`）。

### 公共脚本（scripts/）

**summary.py** — 在方法对目录下运行，汇总拟合结果：

```bash
cd fitting/m062x_cc-pvdz_vs_b3lyp_6-31g_d/
python ../../scripts/summary.py
```

**analyze_coverage.py** — 在方法对目录下运行，统计指定 RMSD 阈值下各 GCN0 特征的覆盖情况：

```bash
cd fitting/m062x_cc-pvdz_vs_b3lyp_6-31g_d/
python ../../scripts/analyze_coverage.py --threshold 0.01 --min-count 5
```

参数说明：
- `--threshold`：RMSD 阈值，仅统计 RMSD < threshold 的样本（默认 0.01）
- `--min-count`：最低分子数阈值，低于此值的 GCN0 标记为低频（默认 5）

## 项目结构

```plain text
inter-method-fitting/
├── data/                                          # 原始数据
│   ├── fdqc/
│   │   ├── identifiers.parquet                    # 分子索引和 InChI
│   │   ├── properties.parquet                     # M062X/cc-pVDZ 能量
│   │   └── gcn0_index.json                        # {GCN0: [fdqc_index]} GCN0→分子索引映射
│   ├── qm9/
│   │   ├── identifiers.parquet                    # 分子索引和 InChI
│   │   ├── properties.parquet                     # B3LYP/6-31g(2df,p) 能量 (U0, zpve)
│   │   ├── gcn0.pkl, gcn1.pkl                     # GCN 编码原始数据
│   │   ├── gcn.parquet                            # GCN 编码 parquet 格式
│   │   ├── attr_train.csv                         # 训练集属性
│   │   └── exclude.json                           # 排除分子列表
│   └── pc3m/
│       ├── identifiers.parquet                    # 分子索引和 InChI
│       ├── properties.parquet                     # B3LYP/6-31g(d) 能量
│       ├── gcn0.pkl, gcn1.pkl                     # GCN 编码原始数据
│       ├── gcn.parquet                            # GCN 编码 parquet 格式
│       ├── attr_train.csv                         # 训练集属性
│       └── exclude.json                           # 排除分子列表
├── scripts/                                       # 公共脚本
│   ├── summary.py                                 # 汇总拟合指标 (MAE, RMSE, R²)
│   ├── analyze_coverage.py                        # 统计 GCN0 覆盖情况
│   ├── find_candidates.py                         # 从 FDQC 查找含目标 GCN0 的候选结构
│   ├── filter_optimized.py                        # 计算 RMSD 筛选优化后的结构
│   └── merge_supplement.py                        # 合并补充数据到 parquet
├── fitting/                                       # 各方法对的拟合任务
│   ├── template/                                  # 拟合任务模板，复制后修改 TODO
│   │   ├── calc_rmsd.py                           # 需修改数据库路径、文件格式
│   │   ├── build_features.py                      # 需修改能量列名、索引列名
│   │   ├── method1_to_method2/run_mlr.py          # 需修改 method1→method2 能量列名
│   │   ├── method2_to_method1/run_mlr.py          # 需修改 method2→method1 能量列名
│   │   └── supplement/inputs/, outputs/           # 补充数据空目录
│   └── <方法对>/                                  # 从 template 复制后运行生成的产物
│       ├── calc_rmsd.py                           # 修改后的脚本
│       ├── build_features.py                      # 修改后的脚本
│       ├── method1_to_method2/                    # 正向拟合
│       │   ├── run_mlr.py
│       │   ├── atom/rmsd_lt_*/                    # 仅原子计数特征
│       │   │   ├── fitting.json
│       │   │   └── prediction.parquet
│       │   └── atom_gcn0/rmsd_lt_*/               # 原子计数 + GCN0 特征
│       │       ├── fitting.json
│       │       └── prediction.parquet
│       ├── method2_to_method1/                    # 反向拟合
│       │   ├── run_mlr.py
│       │   ├── atom/rmsd_lt_*/
│       │   │   ├── fitting.json
│       │   │   └── prediction.parquet
│       │   └── atom_gcn0/rmsd_lt_*/
│       │       ├── fitting.json
│       │       └── prediction.parquet
│       ├── rmsd.parquet                           # RMSD 计算结果
│       ├── rmsd.log                               # RMSD 计算日志
│       ├── feature.parquet                        # 构建的特征矩阵
│       ├── target.parquet                         # 构建的目标值
│       └── supplement/                            # 补充数据中间产物
│           ├── coverage.json                      # GCN0 覆盖分析结果
│           ├── candidates.json                    # FDQC 候选结构索引
│           ├── inputs/                            # 送去优化的输入结构
│           ├── outputs/                           # 优化完的输出结构
│           ├── filter_result.parquet              # 筛选后符合阈值的结构
│           ├── feature_supp.parquet               # 补充的特征
│           └── target_supp.parquet                # 补充的目标值
```

## 拟合结果

能量单位：Hartree

### M062X/cc-pVDZ -> B3LYP/6-31g(2df,p)

| method    | threshold | n_samples | MAE      | RMSE     | $\text{R}^2$ |
|-----------|-----------|-----------|----------|----------|--------------|
| atom      | 0.001     | 170       | 0.003746 | 0.004669 | 1.000000     |
| atom      | 0.005     | 277       | 0.003505 | 0.004507 | 1.000000     |
| atom      | 0.01      | 2630      | 0.004256 | 0.005388 | 1.000000     |
| atom      | 0.05      | 16139     | 0.005052 | 0.006454 | 1.000000     |
| atom_gcn0 | 0.001     | 170       | 0.001479 | 0.001870 | 1.000000     |
| atom_gcn0 | 0.005     | 277       | 0.001591 | 0.002113 | 1.000000     |
| atom_gcn0 | 0.01      | 2630      | 0.001651 | 0.002122 | 1.000000     |
| atom_gcn0 | 0.05      | 16139     | 0.001677 | 0.002141 | 1.000000     |

### M062X/cc-pVDZ -> B3LYP/6-31g(d)

| method    | threshold | n_samples | MAE      | RMSE     | $\text{R}^2$ |
|-----------|-----------|-----------|----------|----------|--------------|
| atom      | 0.001     | 1         | 0.000000 | 0.000000 | 0.000000     |
| atom      | 0.005     | 143       | 0.004296 | 0.006735 | 1.000000     |
| atom      | 0.01      | 5044      | 0.004171 | 0.005560 | 1.000000     |
| atom      | 0.05      | 56579     | 0.004951 | 0.006467 | 1.000000     |
| atom_gcn0 | 0.001     | 1         | 0.000000 | 0.000000 | 0.000000     |
| atom_gcn0 | 0.005     | 143       | 0.001666 | 0.002562 | 1.000000     |
| atom_gcn0 | 0.01      | 5044      | 0.001808 | 0.002579 | 1.000000     |
| atom_gcn0 | 0.05      | 56579     | 0.002139 | 0.002885 | 1.000000     |
