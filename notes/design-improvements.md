# Project Design Improvement Notes

Date: 2026-05-26

## 1. Template copy pattern causes heavy code duplication

The template/ directory pattern means each method pair gets its own copy of calc_rmsd.py,
build_features.py, run_mlr.py with hardcoded parameters. Any logic change requires
propagating edits across all copies.

Suggestion: unify all scripts under scripts/ and drive them via per-method-pair YAML configs.

## 2. No config file — parameters scattered across files

gcn0_list and atom_list appear in build_features.py, run_mlr.py, and analyze_coverage.py.
Adding a new atom type or GCN0 code requires editing 3-4 files. DB paths, energy column
names, file formats, and index column names are all hardcoded.

Suggestion: use YAML/TOML config per method pair; define constants in a single module.

## 3. Implicit pipeline, no orchestration

The 10 steps are coupled through implicitly agreed file names (rmsd.parquet -> feature.parquet
+ target.parquet -> fitting.json). No DAG-based orchestration, no automatic detection of
which steps need re-running, no parallel execution of independent steps.

Suggestion: introduce Snakemake, DVC pipeline, or a simple Makefile.

## 4. No caching or incremental computation

calc_rmsd.py recomputes everything from scratch every time. No checkpointing for large
databases (FDQC has 2M molecules).

Suggestion: write per-InChI intermediate results, support resume from last checkpoint.

## 5. Confusing "pred" column design in run_mlr.py

The base method energy is passed as a feature column named "pred":
    feature_columns=['pred'] + feature_cols
    external_columns={'pred': E_method1, 'target': E_method2}

This is actually a constant offset for fitting E_method2 - E_method1, but the naming
and structure obscure the intent.

Suggestion: make the delta-energy target explicit, or at minimum document the design.

## 6. No train/validation split

All samples go directly into OLS fitting. R² is always ~1.0, which is suspicious — atom
counts likely overfit to molecule identity rather than showing real generalization.

Suggestion: add --val-split parameter, report train/val metrics separately.

## 7. Bare except swallows errors

    except Exception as e:
        print(f"Error! {e}")

Silently skips failed molecules. No record of which molecules failed or why.

Suggestion: log failures to errors.json with InChI and exception details.

## 8. No tests

No test files in the project. Core functions (count_atoms, feature building, RMSD calc)
have no unit test coverage.

Suggestion: add pytest for core utility functions.

## 9. Inefficient RMSD matching

For each InChI, does a Cartesian product of method1 × method2 indices. For 100 conformers
in each DB, that's 10,000 RMSD calculations, re-reading XYZ files and re-parsing molecules
each time.

Suggestion: group by InChI, batch-read molecules, cache parsed RDKit mol objects.

## 10. Supplement pipeline is semi-manual

Steps 5-9 require manual switching between scripts. The optimization/ step has no code
at all — seems to rely on external tools.

Suggestion: add a unified supplement.py that orchestrates the full supplement loop.
