# MM-RCPSMOP-LSS Reproducibility Repository

Computational code and processed evidence for the manuscript **“Integrated Bi-objective Optimization of Multi-mode Resource-Constrained Project Scheduling and Material Ordering under Limited Material Storage.”**

The study solves a bi-objective multi-mode resource-constrained project scheduling and material-ordering problem under limited material storage (MM-RCPSMOP-LSS), minimizing project makespan and project-related cost.

## Repository contents

```text
code/
  Mm_rcpsmop_nsga2_fairhv.py       NSGA-II implementation
  Mm_rcpsmop_mogwo_fairhv.py       MOGWO implementation
  mm_rcpsmop_metrics_fair.py       Common Pareto/metric routines

validation/
  revised_exact_validation_from_original_instance.py
  expected_exact_pareto_front.csv

scripts/
  taguchi_hv_fair_budget.py
  final_fair_comparison_runner.py
  sensitivity_experiment_runner.py

results/
  tuning/                           Parameter-tuning evidence
  final_comparison/                 19-instance paired comparison evidence
  sensitivity/                      Structural/economic/storage sensitivity evidence
  figures/                          Manuscript comparison figures

docs/
  README_final_comparison.txt
  README_sensitivity_experiments.txt
```

## Main computational protocol

Final NSGA-II and MOGWO comparisons use 19 benchmark-based configurations, 20 paired random seeds per instance, and a common budget of **15,000 objective-function evaluations per run**.

The public comparison outputs report the metrics used in the final manuscript: **HV, MID, DM, QM, NPS and runtime**. NPS is descriptive. The final inferential comparison uses paired Wilcoxon signed-rank tests with Holm adjustment and rank-biserial effect sizes.

## Reproducing the final comparison

1. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

2. Obtain the required PSPLIB/MMLIB `.mm` benchmark files from their original sources and place them under:

```text
Allprobs/
```

3. Check the instance filenames in:

```text
results/final_comparison/final_comparison_instances.csv
```

4. Run from the repository root:

```bash
PYTHONPATH=code python scripts/final_fair_comparison_runner.py \
  --manifest results/final_comparison/final_comparison_instances.csv \
  --allprobs Allprobs \
  --outdir reproduced_final_comparison
```

## Reproducing the sensitivity analysis

```bash
PYTHONPATH=code python scripts/sensitivity_experiment_runner.py --stage all
```

See `docs/README_sensitivity_experiments.txt` for the structural, economic and storage scenarios.

## Exact mathematical validation

The exact validation uses an epsilon-constraint Gurobi model:

```bash
python -m pip install gurobipy
python validation/revised_exact_validation_from_original_instance.py
```

A valid Gurobi licence is required. The manuscript reports the exact Pareto points `(30, 3590)` and `(31, 3544)` for the validation instance; these are recorded in `validation/expected_exact_pareto_front.csv`.

## Data notes

- The repository contains **processed computational outputs** sufficient to audit the reported algorithm comparison, statistics and sensitivity results.
- Original PSPLIB/MMLIB files are **not redistributed**.
- Absolute local computer paths were removed from the public copies of run logs; benchmark filenames and all numerical outputs are retained.
- The SM metric is intentionally excluded from this public manuscript-aligned package because it is not part of the final reported metric set.

## Citation

If you use this repository, cite the associated journal article. The DOI and final journal citation should be added here after publication.

## Licence

No software/data licence has been selected in this package. Before making the repository public, the corresponding author should choose an appropriate licence (for example, MIT for code and CC BY 4.0 for original data/outputs, if institutionally and contractually appropriate).
