FINAL FAIR NSGA-II vs MOGWO COMPARISON

1. Put these files in the same project folder:
   - Mm_rcpsmop_nsga2_fairhv.py
   - Mm_rcpsmop_mogwo_fairhv.py
   - mm_rcpsmop_metrics_fair.py
   - final_fair_comparison_runner.py
   - final_comparison_instances.csv
   - Allprobs/ folder

2. The supplied final_comparison_instances.csv already contains the benchmark filenames used in the study.

3. Install SciPy if needed:
   python -m pip install scipy pandas numpy

4. Run:
   python final_fair_comparison_runner.py       --manifest final_comparison_instances.csv       --allprobs Allprobs       --outdir final_fair_comparison_results

The runner:
- executes 20 paired seeds (1..20) for each of 19 instances;
- gives both algorithms exactly 15,000 objective evaluations per run;
- uses NSGA-II: pop=150, pc=0.9, pm=0.3, independent mode mutation=0.3;
- uses MOGWO: pack=150, archive=50;
- saves all Pareto points;
- computes per-instance common normalization bounds;
- computes normalized HV (reference 1.1,1.1), MID, DM, QM, NPS, runtime;
- reports mean, SD, median, IQR, 95% CI;
- performs paired Wilcoxon tests at run level and Holm correction;
- performs an overall Wilcoxon comparison across 19 instance-level means.

NPS is retained as a descriptive quantity measure and is not subjected to the
cross-algorithm significance test because population/archive structures differ.
