"""This module contains the code for the resampling parameter sweeps (CBR tau,
static-resampling k, MOCBA budget, RTEA archive resamples), for both the NSGA-II
and NSGA-III variants of each algorithm."""

# Make other project modules accessible
import sys
import os

sys.path.insert(1, os.path.join(os.path.dirname(__file__), ".."))

# Logging config import
from config.logging_config import setup_logging

# Import Algorithms, Callback and problem factory
from src.algorithms.resampling_adaptations.cbr_nsga2 import CBR_NSGA2
from src.algorithms.resampling_adaptations.static_res_nsga2 import SR_NSGA2
from src.algorithms.resampling_adaptations.mocba_nsga2 import MOCBA_NSGA2
from src.algorithms.resampling_adaptations.rtea import RTEA
from src.algorithms.resampling_adaptations.cbr_nsga3 import CBR_NSGA3
from src.algorithms.resampling_adaptations.static_res_nsga3 import SR_NSGA3
from src.algorithms.resampling_adaptations.mocba_nsga3 import MOCBA_NSGA3
from src.callbacks.cbr_callback import CBR_Callback
from src.callbacks.rtea_callback import RTEA_Callback
from src.problems.factory import make_problem

# Package imports
import numpy as np

# Pymoo imports
from pymoo.optimize import minimize

# Python imports
import random
from pathlib import Path
import argparse
import multiprocessing as mp

# Results path as global variable
RESULTS_ROOT = Path(__file__).resolve().parents[1] / "results"

def tau_sweep(seed: int, threshold: float, num_neighbors: int, algo: str, problem: str, std: float, noise_type: str):
    """Method that starts the CBR tau sweep experiments.

    Args:
        seed (int): Experiment seed for RNG.
        threshold (float): Threshold that should be tested.
        num_neighbors (int): Number of neighbors used for the UCB formula.
        algo (str): "cbr" (NSGA-II) or "cbr_nsga3" (NSGA-III).
        problem (str): Problem name as a string.
        std (float): Standard deviation for noise.
        noise_type (str): Selected noise type.
    """

    # Set seeds
    random.seed(seed)
    np.random.seed(seed)

    match algo:
        case "cbr": algo_instance = CBR_NSGA2(resampling_threshold=threshold, num_neighbors=num_neighbors)
        case "cbr_nsga3": algo_instance = CBR_NSGA3(resampling_threshold=threshold, num_neighbors=num_neighbors)

    problem_instance = make_problem(problem, noise_std=std, noise_type=noise_type)
    callback_instance = CBR_Callback()

    minimize(
        problem=problem_instance,
        algorithm=algo_instance,
        callback = callback_instance,
        termination=("n_eval", 200000)
    )

    # Save data to pickle files
    path = _result_dir(
        sweep = "tau_sweep",
        algo = type(algo_instance).__name__.lower(),
        problem = problem,
        noise_type = noise_type,
        std = std,
        param_dir = f"tau_{threshold:.3f}_nn_{num_neighbors}",
        seed = seed,
    )
    callback_instance.save_data(data_path = path, wipe_old_data=False)

def resampling_sweep(seed: int, algo: str, problem: str, std: float, noise_type: str, n_samples: int):
    """Method used to launch experiments for static resampling.

    Args:
        seed (int): Seed used for RNG.
        algo (str): "sr" (NSGA-II) or "sr_nsga3" (NSGA-III).
        problem (str): Problem name as string.
        std (float): Standard deviation for noise.
        noise_type (str): Selected noise type.
        n_samples (int): Number of static samples."""

    # Set seeds
    random.seed(seed)
    np.random.seed(seed)

    match algo:
        case "sr": algo_instance = SR_NSGA2(k = n_samples)
        case "sr_nsga3": algo_instance = SR_NSGA3(k = n_samples)

    problem_instance = make_problem(problem, noise_std=std, noise_type=noise_type)
    callback_instance = CBR_Callback()

    minimize(
        problem=problem_instance,
        algorithm=algo_instance,
        callback = callback_instance,
        termination=("n_eval", 200000)
    )

    # Save data to pickle files
    path = _result_dir(
        sweep = "static_sweep",
        algo = type(algo_instance).__name__.lower(),
        problem = problem,
        noise_type = noise_type,
        std = std,
        param_dir = f"k_{n_samples:03d}",
        seed = seed,
    )
    callback_instance.save_data(data_path = path, wipe_old_data=False)

def mocba_sweep(seed: int, algo: str, problem: str, std: float, noise_type: str, budget: int, init_replications: int):
    """Method used to launch experiments for MOCBA.

    Args:
        seed (int): Seed used for RNG.
        algo (str): "mocba" (NSGA-II) or "mocba_nsga3" (NSGA-III).
        problem (str): Problem name as string.
        std (float): Standard deviation for noise.
        noise_type (str): Selected noise type.
        budget (int): Resampling budget distributed per generation.
        init_replications (int): Initial number of replications per individual."""

    # Set seeds
    random.seed(seed)
    np.random.seed(seed)

    match algo:
        case "mocba": algo_instance = MOCBA_NSGA2(init_replications = init_replications, resampling_budget = budget)
        case "mocba_nsga3": algo_instance = MOCBA_NSGA3(init_replications = init_replications, resampling_budget = budget)

    problem_instance = make_problem(problem, noise_std=std, noise_type=noise_type)
    callback_instance = CBR_Callback()

    minimize(
        problem=problem_instance,
        algorithm=algo_instance,
        callback = callback_instance,
        termination=("n_eval", 200000)
    )

    # Save data to pickle files
    path = _result_dir(
        sweep = "mocba_sweep",
        algo = type(algo_instance).__name__.lower(),
        problem = problem,
        noise_type = noise_type,
        std = std,
        param_dir = f"budget_{budget:04d}_r{init_replications:02d}",
        seed = seed,
    )
    callback_instance.save_data(data_path = path, wipe_old_data=False)

def rtea_sweep(seed: int, problem: str, std: float, noise_type: str, archive_resamples: int):
    """Method used to launch experiments for RTEA. RTEA has no NSGA-III variant.

    Args:
        seed (int): Seed used for RNG.
        problem (str): Problem name as string.
        std (float): Standard deviation for noise.
        noise_type (str): Selected noise type.
        archive_resamples (int): Number of archive resamples per iteration (k). Everything else stays at Fieldsend's reported defaults."""

    # Set seeds
    random.seed(seed)
    np.random.seed(seed)

    algo_instance = RTEA(archive_resamples = archive_resamples)
    problem_instance = make_problem(problem, noise_std=std, noise_type=noise_type)
    callback_instance = RTEA_Callback()

    minimize(
        problem=problem_instance,
        algorithm=algo_instance,
        callback = callback_instance,
        termination=("n_eval", 200000),
        seed = seed # Seeds the algorithms own random state, np.random.seed above only covers the noise
    )

    # Save data to pickle files
    path = _result_dir(
        sweep = "rtea_sweep",
        algo = type(algo_instance).__name__.lower(),
        problem = problem,
        noise_type = noise_type,
        std = std,
        param_dir = f"k_{archive_resamples:02d}",
        seed = seed,
    )
    callback_instance.save_data(data_path = path, wipe_old_data=False)

def _result_dir(sweep: str, algo: str, problem: str, noise_type: str, std: float, param_dir: str, seed: int):
    """Method that builds a path for results based on supplied arguments.

    Args:
        sweep (str): Sweep name / top-level results folder (e.g. "tau_sweep", "static_sweep").
        algo (str): Algorithm name as a string.
        problem (str): Prolem name as a string.
        noise_type (str): Selected noise type.
        std (float): Standard deviation.
        param_dir (str): Swept-parameter folder name (e.g. "tau_1.500", "k_010").
        seed (int): Chosen seed for the run.
    """
    return (
            RESULTS_ROOT
            / sweep
            / algo
            / problem
            / noise_type
            / f"std_{std:.3f}"
            / param_dir
            / f"seed_{seed:04d}.pkl"
        )

if __name__ == "__main__":
    #setup_logging()
    parser = argparse.ArgumentParser(
        prog = "Noisy resampling parameter sweeps",
        description = "Runs all seeds of one (algo, problem, std, param) experiment, one process per seed."
    )
    parser.add_argument("--algo", type=str, required=True,
                   choices=["cbr", "cbr_nsga3", "sr", "sr_nsga3", "mocba", "mocba_nsga3", "rtea"],
                   help="cbr/cbr_nsga3 = CBR (tau sweep), sr/sr_nsga3 = static-resampling (k sweep), "
                        "mocba/mocba_nsga3 = MOCBA (budget sweep), rtea = RTEA (archive resamples k sweep, NSGA-II only)")
    parser.add_argument("--problem", type=str, required=True,
                   choices=['NZDT1', 'NZDT2', 'NZDT3', 'NZDT4', 'NZDT6', 'NDTLZ1', 'NDTLZ2', 'NDTLZ3', 'NDTLZ7'])
    parser.add_argument("--std", type=float, required=True)
    parser.add_argument("--noise-type", type=str, required=True,
                   choices=["gaussian", "..."])
    parser.add_argument("--n-seeds", type=int, default=31, help="Seeds 0 .. n-seeds-1. Defaults to 31.")

    # Algorithm-specific swept parameters (validated against --algo below).
    parser.add_argument("--threshold", type=float,
                   help="Resampling threshold tau. Required for --algo cbr/cbr_nsga3.")
    parser.add_argument("--num-neighbors", type=int,
                   help="Number of neighbors used for UCB formula. Required for --algo cbr/cbr_nsga3")
    parser.add_argument("--n-samples", type=int,
                   help="Static number of samples k. Required for --algo sr/sr_nsga3.")
    parser.add_argument("--budget", type=int,
                   help="MOCBA resampling budget distributed per generation. Required for --algo mocba/mocba_nsga3.")
    parser.add_argument("--init-replications", type=int, default=5,
                   help="MOCBA initial replications per individual. Defaults to 5. Only used for --algo mocba/mocba_nsga3.")
    parser.add_argument("--archive-resamples", type=int,
                   help="RTEA archive resamples per iteration k. Required for --algo rtea.")

    args = parser.parse_args()

    seeds = list(range(args.n_seeds))

    if args.algo in ("cbr", "cbr_nsga3"):
        if args.threshold is None:
            parser.error(f"--threshold is required when --algo {args.algo}")
        if args.num_neighbors is None:
            parser.error(f"--num-neighbors is required when --algo {args.algo}")
        func = tau_sweep
        tasks = [(s, args.threshold, args.num_neighbors, args.algo, args.problem, args.std, args.noise_type) for s in seeds]
    elif args.algo in ("sr", "sr_nsga3"):
        if args.n_samples is None:
            parser.error(f"--n-samples is required when --algo {args.algo}")
        func = resampling_sweep
        tasks = [(s, args.algo, args.problem, args.std, args.noise_type, args.n_samples) for s in seeds]
    elif args.algo in ("mocba", "mocba_nsga3"):
        if args.budget is None:
            parser.error(f"--budget is required when --algo {args.algo}")
        func = mocba_sweep
        tasks = [(s, args.algo, args.problem, args.std, args.noise_type, args.budget, args.init_replications) for s in seeds]
    else:  # args.algo == "rtea"
        if args.archive_resamples is None:
            parser.error("--archive-resamples is required when --algo rtea")
        func = rtea_sweep
        tasks = [(s, args.problem, args.std, args.noise_type, args.archive_resamples) for s in seeds]

    with mp.Pool(processes=len(seeds)) as pool:
        pool.starmap(func, tasks)
