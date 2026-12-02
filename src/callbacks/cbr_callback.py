"""This module implements a standard callback that collects most useful metrics."""
# Make other project modules accessible
import sys
import os

sys.path.insert(1, os.path.join(os.path.dirname(__file__), ".."))

# Logger import
from config.logging_mixin import LoggingMixin

# Minkowski distance import
from src.resampling.cb_resampling import CB_Resampling

# Package import
import numpy as np
import pandas as pd

# Pymoo import
from pymoo.core.callback import Callback
from pymoo.core.algorithm import Algorithm
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
from pymoo.indicators.igd_plus import IGDPlus
from pymoo.indicators.gd_plus import GDPlus

# Python imports
from pathlib import Path
from shutil import rmtree
import pickle

class CBR_Callback(Callback, LoggingMixin):
    """This class implements the standard callback used in most experiments."""

    def __init__(self) -> None:
        self.means = []
        self.suggested_thresholds = []
        self.re_evaluations = [] # Re-evaluations (summed) per generation
        self.evaluations_per_gen = [] # Stores the evaluation counter after every generation
        self.clean_fronts = []
        self.igd_plus = []
        self.gd_plus = []
        self.noise_misinfo = []

        # Returned set: non-dominated by the estimates, scored without filtering by the true values
        self.returned_fronts = [] # True F values of the returned set
        self.returned_n_evals = [] # Samples of every solution in the returned set
        self.returned_igd_plus = []
        self.returned_gd_plus = []

        # Resampling behaviour, only filled for CBR, None for other algorithms
        self.parents = [] # Parents that could be resampled in this generation
        self.parents_resampled = []
        self.T_start = [] # T of the pareto method before and after the resampling loop, None for other methods
        self.T_end = []
        self.chances_by_n = [] # Index = samples a parent had when the resampling decision was made
        self.taken_by_n = []
        self.discarded_by_n = [] # Index = final samples of the solutions that left in this generation

        # Population at the end of the previous generation, these are the parents of the next one
        self._previous_parents = None
        self._previous_n_evals = None
        self._previous_front = None
        self._previous_T = None
        self._previous_n_eval = None

        self.logger.info(f"Instance of {self.__class__.__name__} created.")
        super().__init__()

    def notify(self, algorithm: Algorithm) -> None:
        """Handler function that runs at end of every generation to log results.

        Args:
            algorithm (Algorithm): Instance of the algorithm for which to collect data."""

        # Safety checks
        assert algorithm.pop is not None, f"Tried to execute notify function, but algorithm.pop was None."
        assert algorithm.problem is not None, f"Problem instance inside the supplied algorithm was None."
        assert all(hasattr(ind, "mean") for ind in algorithm.pop), f"Tried to execute notify function, but not all individuals of population have attribute 'mean'."
        assert all(hasattr(ind, "suggested_threshold") for ind in algorithm.pop), f"Tried to execute notify function, but not all individuals of population have attribute 'suggested_threshold'."
        assert all(hasattr(ind, "n_evals") for ind in algorithm.pop), f"Tried to execute notify function, but not all individuals of population have attribute 'n_evals'."
        assert callable(getattr(algorithm.problem, "evaluate_noiseless")), f"{algorithm.problem.__class__.__name__} does not have an 'evaluate_noiseless' funciton."
        assert callable(getattr(algorithm.problem, "pareto_front")), f"{algorithm.problem.__class__.__name__} does not have an 'pareto_front' function."

        # Compute true F values
        clean_pop = algorithm.problem.evaluate_noiseless(algorithm.pop.get("X"))
        clean_front = clean_pop[NonDominatedSorting().do(F = clean_pop, only_non_dominated_front = True)]

        # Collect metrics
        self.means.append([ind.mean for ind in algorithm.pop])
        self.suggested_thresholds.append([ind.suggested_threshold for ind in algorithm.pop])
        self.re_evaluations.append(np.sum([ind.n_evals for ind in algorithm.pop]))
        self.evaluations_per_gen.append(algorithm.evaluator.n_eval)
        self.clean_fronts.append(clean_front)
        self.igd_plus.append(self.calculate_igd_plus(true_pf = algorithm.problem.pareto_front(), approx_pf = clean_front))
        self.gd_plus.append(self.calculate_gd_plus(true_pf = algorithm.problem.pareto_front(), approx_pf = clean_front))
        self.noise_misinfo.append(self.calculate_noise_misinfo(algorithm=algorithm))
        self._log_returned_set(algorithm=algorithm, clean_pop=clean_pop)
        self._log_resampling(algorithm=algorithm)

        self.logger.debug(f"Callback collected metrics, Ammount --> Means:{len(self.means)}, Suggested Thresholds: {len(self.suggested_thresholds)}, Re-Evaluations: {len(self.re_evaluations)}.")
        return super().notify(algorithm)

    def _log_returned_set(self, algorithm: Algorithm, clean_pop: np.ndarray) -> None:
        """Scores the set the algorithm would return without knowing the true values.

        That is every individual of the population that is non-dominated based on its estimate
        (F is the running mean). algorithm.opt is not used, for NSGA-III it only holds part of this set.

        Args:
            algorithm (Algorithm): Instance of the running algorithm.
            clean_pop (np.ndarray): True F values of the whole population, in population order."""

        front = NonDominatedSorting().do(F = algorithm.pop.get("F"), only_non_dominated_front = True)
        returned_front = clean_pop[front]

        self.returned_fronts.append(returned_front)
        self.returned_n_evals.append(np.array([ind.n_evals for ind in algorithm.pop[front]]))
        self.returned_igd_plus.append(self.calculate_igd_plus(true_pf = algorithm.problem.pareto_front(), approx_pf = returned_front))
        self.returned_gd_plus.append(self.calculate_gd_plus(true_pf = algorithm.problem.pareto_front(), approx_pf = returned_front))

    def _log_resampling(self, algorithm: Algorithm) -> None:
        """Logs which parents CBR resampled in this generation and how many samples solutions leave with.

        pymoo hands the same Individual objects from one generation to the next, so the parents
        saved at the end of the previous generation show their new n_evals now.

        Args:
            algorithm (Algorithm): Instance of the running algorithm."""

        parents = parents_resampled = T_start = T_end = None
        chances_by_n = taken_by_n = discarded_by_n = None

        # Only CBR resamples parents at most once per generation and creates offspring with a single sample
        if hasattr(algorithm, "resampling_threshold"):
            n_eval = algorithm.evaluator.n_eval

            if self._previous_parents is None:
                # First generation, nothing could be resampled yet
                parents, parents_resampled = 0, 0
                chances_by_n, taken_by_n = np.zeros(0, dtype = int), np.zeros(0, dtype = int)
                discarded_by_n = np.array([0, n_eval - len(algorithm.pop)])
            else:
                n_before = self._previous_n_evals
                n_after = np.array([ind.n_evals for ind in self._previous_parents])
                resampled = n_after - n_before

                parents = len(self._previous_parents)
                parents_resampled = int(resampled.sum())
                chances_by_n = np.bincount(n_before)
                taken_by_n = np.bincount(n_before[resampled == 1], minlength = len(chances_by_n))

                current_ids = {id(ind) for ind in algorithm.pop}
                previous_ids = {id(ind) for ind in self._previous_parents}
                offspring = n_eval - self._previous_n_eval - parents_resampled

                # Parents that did not survive have their final sample count
                left = np.array([id(ind) not in current_ids for ind in self._previous_parents])
                discarded_by_n = np.bincount(n_after[left], minlength = 2)
                # Offspring that did not survive right away only ever had one sample
                discarded_by_n[1] += offspring - len(current_ids - previous_ids)

                if algorithm.method == "pareto":
                    # T grows by one inside the loop for every resampled rank 0 parent
                    T_start = self._previous_T
                    T_end = T_start + int(resampled[self._previous_front].sum())

            self._previous_parents = list(algorithm.pop)
            self._previous_n_evals = np.array([ind.n_evals for ind in algorithm.pop])
            self._previous_n_eval = n_eval
            if algorithm.method == "pareto":
                self._previous_front = np.asarray(algorithm.pop.get("rank") == 0, dtype = bool)
                self._previous_T = int(CB_Resampling._get_pareto_reevals(algorithm))

        self.parents.append(parents)
        self.parents_resampled.append(parents_resampled)
        self.T_start.append(T_start)
        self.T_end.append(T_end)
        self.chances_by_n.append(chances_by_n)
        self.taken_by_n.append(taken_by_n)
        self.discarded_by_n.append(discarded_by_n)

    def save_data(self, data_path: str= f"{Path(__file__).resolve().parents[2]}/data/results.pkl", wipe_old_data = True):
        """Function that saves the current data of the callback to a predefined path.

        Splits the data into two files: `data_path` gets everything the analysis
        scripts actually read (clean_fronts, igd_plus, gd_plus, evaluations_per_gen,
        re_evaluations, noise_misinfo) plus the returned set and resampling logs, while "means" and "suggested_thresholds" --
        full-population, per-generation arrays that dwarf everything else and that
        neither main_analysis.py nor tau_sweep_analysis.py reads -- go to a sibling
        "<stem>.extras.pkl" file. Nothing is discarded (no need to rerun experiments
        to get them back later), but routine syncs of `data_path` alone stay small.

        Args:
            data_path (str, Path, optional): Path that leads to the data directory (where it should be created). Defaults to project_root/data.
            wipe_old_data (bool, optional): Decides if existing data gets wiped and new directory is created instead. Defaults to true.
        """

        data_dir = Path(data_path).parent
        # Wipes data if path exists and argument is set correctly
        if wipe_old_data and Path.exists(Path(data_dir)):
            rmtree(data_dir)
            self.logger.debug(f"Removed existing {data_dir}")

        # Create data path
        self.logger.debug(f"Creating data directory at {data_dir}")
        os.makedirs(data_dir, exist_ok = True)

        # Core columns -- everything except the full-population arrays.
        core_dict = {
            "clean_fronts": self.clean_fronts,
            "re_evaluations": self.re_evaluations,
            "evaluations_per_gen": self.evaluations_per_gen,
            "igd_plus": self.igd_plus,
            "gd_plus": self.gd_plus,
            "noise_misinfo": self.noise_misinfo,
            "returned_fronts": self.returned_fronts,
            "returned_n_evals": self.returned_n_evals,
            "returned_igd_plus": self.returned_igd_plus,
            "returned_gd_plus": self.returned_gd_plus,
            "parents": self.parents,
            "parents_resampled": self.parents_resampled,
            "T_start": self.T_start,
            "T_end": self.T_end,
            "chances_by_n": self.chances_by_n,
            "taken_by_n": self.taken_by_n,
            "discarded_by_n": self.discarded_by_n,
        }

        # Extra columns -- full-population per-generation data, currently unused
        # by analysis but kept around in case it's needed later.
        extras_dict = {
            "means": self.means,
            "suggested_thresholds": self.suggested_thresholds,
        }

        with open(data_path, "wb") as f:
            pickle.dump(obj = pd.DataFrame(core_dict), file = f)

        extras_path = Path(data_path).parent / f"{Path(data_path).stem}.extras.pkl"
        with open(extras_path, "wb") as f:
            pickle.dump(obj = pd.DataFrame(extras_dict), file = f)

    def calculate_igd_plus(self, true_pf: np.ndarray, approx_pf) -> float:
        """Calculates the IGD+ between the true Pareto front and the approximated one.

        Args:
            true_pf(np.ndarray): Actual pareto front of the problem.
            approx_pf(): Current approximated pareto front."""

        igd_plus_indicator = IGDPlus(pf = true_pf)
        igd_plus_value = igd_plus_indicator.do(F = approx_pf)
        assert igd_plus_value is not None, f"Tried to calculate IGD+ value but was None."
        return igd_plus_value

    def calculate_gd_plus(self, true_pf: np.ndarray, approx_pf):
        """Calculates the GD+ between the true Pareto front and the approximated one.

        Args:
            true_pf(np.ndarray): Actual pareto front of the problem.
            approx_pf(): Current approximated pareto front."""

        gd_plus_indiator = GDPlus(pf = true_pf)
        gd_plus_value = gd_plus_indiator.do(F = approx_pf)
        assert gd_plus_value is not None, f"Tried to calculate GD+ value but was None."
        return gd_plus_value

    def calculate_noise_misinfo(self, algorithm: Algorithm) -> float:
        """Method that calculates noise misinformation according to RTEA paper of Fieldsend.

        Args:
            algorithm (pymoo.Algorithm): Algorithm instance

        Returns:
            float: Average noise misinformation value.
        """

        # Get function values and also noise free values
        noisy_values = algorithm.opt.get("F")
        noise_free_values = algorithm.problem.evaluate_noiseless(algorithm.opt.get("X"))

        noise_misinfo = np.sqrt(np.sum([CB_Resampling._minkowski_dist(noisy_values[i], noise_free_values[i])**2 for i in range(len(algorithm.opt))])/len(noisy_values))

        self.logger.debug(f"Noise misinformation was calculated as {noise_misinfo}")

        return noise_misinfo
