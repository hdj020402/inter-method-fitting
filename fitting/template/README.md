# Template for New Fitting Tasks

复制此目录到新方法对目录后，按需修改以下文件中的 `# TODO:` 标记处：

- `calc_rmsd.py`：数据库路径、结构文件格式（xyz/sdf）、索引列名
- `build_features.py`：数据库路径、能量列名、索引列名
- `method1_to_method2/run_mlr.py`：method1 → method2 拟合的能量列名
- `method2_to_method1/run_mlr.py`：method2 → method1 拟合的能量列名

所有变量名中的 `method1`/`method2` 需替换为实际方法名（如 `m062x`、`b3lyp` 等）。

新目录结构示例：

```
fitting/m062x_cc-pvdz_vs_b3lyp_6-31g_d/
├── calc_rmsd.py
├── build_features.py
├── m062x_to_b3lyp/       # method1 → method2 拟合
│   └── run_mlr.py
├── b3lyp_to_m062x/       # method2 → method1 拟合
│   └── run_mlr.py
└── supplement/
    ├── inputs/
    └── outputs/
```
