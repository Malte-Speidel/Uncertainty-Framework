# Make other project modules accessible
import argparse
import sys
import os

sys.path.insert(1, os.path.join(os.path.dirname(__file__), ".."))

# Algorithm, callback and problem imports
from src.algorithms.resampling_adaptations.cbr_nsga2 import CBR_NSGA2
from src.algorithms.resampling_adaptations.cbr_nsga3 import CBR_NSGA3
from src.algorithms.resampling_adaptations.rtea import RTEA
from src.algorithms.resampling_adaptations.mocba_nsga2 import MOCBA_NSGA2
from src.algorithms.resampling_adaptations.mocba_nsga3 import MOCBA_NSGA3
from src.algorithms.resampling_adaptations.static_res_nsga2 import SR_NSGA2
from src.algorithms.resampling_adaptations.static_res_nsga3 import SR_NSGA3
from src.callbacks.cbr_callback import CBR_Callback
from src.callbacks.rtea_callback import RTEA_Callback
from src.problems.factory import make_problem

# Package imports
import numpy as np
import random
from pathlib import Path
from pymoo.optimize import minimize

# Results path as global variable, absolute so it does not depend on the working directory
RESULTS_ROOT = Path(__file__).resolve().parents[1] / "results" / "budget_main"

def _result_path(args: argparse.Namespace) -> tuple[Path, str]:
    """Builds the results path of one run and a readable label of its parameters.

    Follows the layout of `_result_dir` in cbr_main_experiments.py, with one extra level
    for the evaluation budget so runs with different budgets never share a folder.

    Args:
        args (argparse.Namespace): Parsed arguments, already validated for `args.algorithm`.

    Returns:
        tuple[Path, str]: results/budget_main/<algo>/<problem>/<noise_type>/std_X.XXX/evals_NNNNNN/<param_dir>/seed_YYYY.pkl
            and the <param_dir> string.
    """
    nsga = "nsga2" if args.problem.startswith("NZDT") else "nsga3"

    match args.algorithm:
        case "CBR-NSGA":
            algo, param_dir = f"cbr_{nsga}", f"tau_{args.resampling_threshold:.3f}_{args.aggregation_method}"
        case "MOCBA":
            algo, param_dir = f"mocba_{nsga}", f"budget_{args.mocba_resampling_budget:04d}_r{args.mocba_init_replications:02d}"
        case "STATIC":
            algo, param_dir = f"sr_{nsga}", f"k_{args.static_k:03d}"
        case "RTEA":
            algo, param_dir = "rtea", f"resamples_{args.rtea_archive_resamples:03d}_refine_{args.rtea_archive_refinement:.3f}"
        case _:
            raise ValueError(f"Unknown algorithm: {args.algorithm}")

    path = (RESULTS_ROOT / algo / args.problem / args.noise_type / f"std_{args.noise_std:.3f}"
            / f"evals_{args.budget:06d}" / param_dir / f"seed_{args.seed:04d}.pkl")
    return path, param_dir

def main():
    parser = argparse.ArgumentParser(description="Run budget experiments for CBR-NSGA-II and CBR-NSGA-III.")
    parser.add_argument("--budget", type=int, default=10000, help="Budget for the experiments.")
    parser.add_argument("--problem", type=str, required=True, help="Problem name, e.g. 'NZDT1' or 'NDTLZ1'.")
    parser.add_argument("--algorithm", type=str, choices=["CBR-NSGA", "RTEA", "MOCBA", "STATIC"], required=True, help="Algorithm to use for the experiments.")
    parser.add_argument("--noise_std", type=float, default=0.1, help="Noise standard deviation for the problem.")
    parser.add_argument("--noise_type", type=str, default="gaussian", help="Noise type for the problem.") # We only test on Gaussian but the option is nice to have
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.") 

    # Specifically for CBR-NSGA-II and CBR-NSGA-III we need to ask for the method that should be used to aggregate T
    parser.add_argument("--aggregation_method", type=str, choices=["population", "generation", "pareto"], default="pareto", help="Method to aggregate T for CBR-NSGA-II and CBR-NSGA-III.")
    parser.add_argument("--resampling_threshold", type=float, default=1.0, help="Resampling threshold for CBR-NSGA-II and CBR-NSGA-III.")

    # MOCBA
    parser.add_argument("--mocba_init_replications", type=int, default=None)
    parser.add_argument("--mocba_resampling_budget", type=int, default=None)
    
    # STATIC
    parser.add_argument("--static_k", type=int, default=None)
    
    # RTEA
    parser.add_argument("--rtea_archive_resamples", type=int, default=None)
    parser.add_argument("--rtea_archive_refinement", type=float, default=None)   
    
    args = parser.parse_args()

    # Seed the random number generators for reproducibility
    np.random.seed(args.seed)
    random.seed(args.seed)

    # Create the problem instance
    problem = make_problem(args.problem, noise_std=args.noise_std, noise_type=args.noise_type)

    # Create the algorithm instance and callback
    # The convention is that here we use the NSGA2 variants for ZDT and NSGA3 variants for DTLZ problems. 
    # This is because NSGA2 is more suited for bi-objective problems and NSGA3 is more suited for many-objective problems.
    match args.algorithm:
        case "CBR-NSGA":
            # No parameter check needed, argparse already restricts --aggregation_method via choices.
            # Algorithm construction based on problem type
            if args.problem.startswith("NZDT"):
                algorithm = CBR_NSGA2(pop_size=100, resampling_threshold=args.resampling_threshold, method=args.aggregation_method)
            elif args.problem.startswith("NDTLZ"):
                algorithm = CBR_NSGA3(pop_size=100, resampling_threshold=args.resampling_threshold, method=args.aggregation_method)
            else: raise ValueError(f"We do not know which variant of CBR to use for problem {args.problem}.")
            callback = CBR_Callback()
        case "MOCBA":
            # Safety check for parameters
            if args.mocba_init_replications is None or args.mocba_resampling_budget is None:
                parser.error("MOCBA requires --mocba_init_replications and --mocba_resampling_budget.")
            if args.mocba_init_replications <= 0 or args.mocba_resampling_budget <= 0:
                parser.error("MOCBA parameters must be positive integers.")
            if args.mocba_resampling_budget > 100:
                parser.error("--mocba_resampling_budget must be less than or equal to the population size (100).")

            # Algorithm construction based on problem type
            if args.problem.startswith("NZDT"):
                algorithm = MOCBA_NSGA2(pop_size=100, init_replications=args.mocba_init_replications, resampling_budget=args.mocba_resampling_budget)
            elif args.problem.startswith("NDTLZ"):
                algorithm = MOCBA_NSGA3(pop_size=100, init_replications=args.mocba_init_replications, resampling_budget=args.mocba_resampling_budget)
            else: raise ValueError(f"We do not know which variant of MOCBA to use for problem {args.problem}.")
            callback = CBR_Callback()
        case "STATIC":
            # Safety check for parameters
            if args.static_k is None:
                parser.error("STATIC requires --static_k.")
            if args.static_k <= 0:
                parser.error("--static_k must be a positive integer.")

            # Algorithm construction based on problem type
            if args.problem.startswith("NZDT"):
                algorithm = SR_NSGA2(pop_size=100, k=args.static_k)
            elif args.problem.startswith("NDTLZ"):
                algorithm = SR_NSGA3(pop_size=100, k=args.static_k)
            else: raise ValueError(f"We do not know which variant of STATIC to use for problem {args.problem}.")
            callback = CBR_Callback()
        case "RTEA":
            # Safety check for parameters
            if args.rtea_archive_resamples is None or args.rtea_archive_refinement is None:
                parser.error("RTEA requires --rtea_archive_resamples and --rtea_archive_refinement.")
            if args.rtea_archive_resamples <= 0:
                parser.error("--rtea_archive_resamples must be a positive integer.")
            if not 0 < args.rtea_archive_refinement < 1:
                parser.error("--rtea_archive_refinement must be in the open interval (0, 1).")

            # Algorithm construction
            algorithm = RTEA(pop_size=100, archive_resamples=args.rtea_archive_resamples, archive_refinement=args.rtea_archive_refinement)
            callback = RTEA_Callback(log_interval = 100) # We choose 100 so we get the same information as for the other algorithms (RTEA is a 1+1 EA)
        case _:
            raise ValueError(f"Unknown algorithm: {args.algorithm}")

    path, param_dir = _result_path(args)

    print(f"Running {args.algorithm} on {args.problem} with budget {args.budget}, seed {args.seed}, and parameters {param_dir}.")
    res = minimize(problem = problem,
                    algorithm = algorithm,
                    callback = callback,
                    termination=('n_eval', args.budget),
                    seed=args.seed,
                    save_history=False,
                    verbose=False)
    
    print(f"Finished {args.algorithm} on {args.problem} with budget {args.budget}, seed {args.seed}, and parameters {param_dir}.")
    print("Saving run results to file...")
    # wipe_old_data must stay False, True deletes the whole directory including the other seeds
    callback.save_data(data_path=path, wipe_old_data=False)
    print(f"Results saved to {path}")

if __name__ == "__main__":
    main()