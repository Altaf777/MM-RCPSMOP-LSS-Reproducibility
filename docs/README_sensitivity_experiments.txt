MM-RCPSMOP-LSS SENSITIVITY EXPERIMENTS
=======================================

Required files in the same project directory
--------------------------------------------
1. sensitivity_experiment_runner.py
2. Mm_rcpsmop_nsga2_fairhv.py
3. Allprobs/ folder containing the .mm benchmark files

Algorithm settings
------------------
NSGA-II population size       = 150
Crossover probability         = 0.90
Mutation probability          = 0.30
Independent mode mutation     = 0.30
Maximum objective evaluations = 15,000 per run
Base seeds                    = 1..20

Stages
------
STRUCTURAL
  RFN, RFR, RSR in {0.50,1.00}; RSN=1.00.
  8 combinations x 3 benchmark instances x 20 seeds = 480 runs.
  Costs fixed at IC=2, OC=100, CI=20.
  Baseline storage multiplier = 1.00.

ECONOMIC
  Fixed instance: j3010_2.mm.
  15-run, 3-factor Box-Behnken design:
      IC in {1,3,5}
      OC in {50,100,150}
      CI in {0,20,40}
  20 stochastic replications per design row = 300 runs.
  The three center design rows use disjoint seed blocks so they are genuine
  independent center replications rather than exact duplicate runs.
  Baseline storage multiplier = 1.00.

STORAGE
  Instances: j3056_1.mm, j3056_3.mm, j3056_5.mm
  Structural setting: RFN=1, RSN=1, RFR=.5, RSR=1.
  Storage multiplier lambda in {1.00,1.25,1.50,2.00}:
      S_k(lambda) = ceil(lambda * max_{i,m} q_ikm)
  4 levels x 3 instances x 20 seeds = 240 runs.
  Costs fixed at IC=2, OC=100, CI=20.

TOTAL = 1,020 NSGA-II runs.

Recommended Mac commands
------------------------
Keep the Mac awake while the experiment is running:

  caffeinate -i python sensitivity_experiment_runner.py --stage structural
  caffeinate -i python sensitivity_experiment_runner.py --stage economic
  caffeinate -i python sensitivity_experiment_runner.py --stage storage

Or all stages:
  caffeinate -i python sensitivity_experiment_runner.py --stage all

The script checkpoints each completed run in runs_raw.csv. If execution is
stopped, rerun the same command and completed runs will be skipped.

Outputs
-------
sensitivity_results/runs_raw.csv
    One row per stochastic run. Front-level operational outcomes are summarized
    within each run first, so runs with more Pareto points are not overweighted.

sensitivity_results/fronts_raw.csv
    One row per non-dominated solution, including:
      F1, F2, order count, average inventory, storage utilization,
      fastest-mode share, inventory cost, ordering cost, indirect cost.

sensitivity_results/scenario_summary.csv
    Mean, SD and median across stochastic runs for every scenario.

sensitivity_results/factor_effects.csv
    Marginal summaries for RFN/RFR/RSR, IC/OC/CI and storage multiplier.

Notes
-----
- Structural group S08 uses j3064_4, j3064_7 and j3064_10. This corrects the
  older runner that accidentally mapped that group to j3062 files.
- HV/MID are intentionally not used as the main sensitivity responses across
  different scenarios because structural/economic changes alter the feasible
  objective space or rescale F2. Raw Pareto fronts are saved for any later
  within-scenario quality checks.
