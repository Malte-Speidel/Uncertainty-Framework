"""Shared factory for building noisy benchmark problem instances by name, used by
the experiment drivers and analysis scripts so the problem-name match block isn't
copy-pasted at every call site."""

from src.problems.noisy_zdt import NZDT1, NZDT2, NZDT3, NZDT4, NZDT5, NZDT6
from src.problems.noisy_dtlz import NDTLZ1, NDTLZ2, NDTLZ3, NDTLZ7


def make_problem(name: str, noise_std: float = 0.1, noise_type: str = "gaussian"):
    """Builds a noisy problem instance by name.

    Args:
        name (str): Problem name, e.g. "NZDT1" or "NDTLZ1".
        noise_std (float, optional): Noise standard deviation. Defaults to 0.1.
        noise_type (str, optional): Noise type. Defaults to "gaussian".

    Returns:
        Problem: A pymoo problem instance.
    """
    match name:
        case "NZDT1": return NZDT1(noise_std=noise_std, noise_type=noise_type)
        case "NZDT2": return NZDT2(noise_std=noise_std, noise_type=noise_type)
        case "NZDT3": return NZDT3(noise_std=noise_std, noise_type=noise_type)
        case "NZDT4": return NZDT4(noise_std=noise_std, noise_type=noise_type)
        case "NZDT5": return NZDT5(noise_std=noise_std, noise_type=noise_type)
        case "NZDT6": return NZDT6(noise_std=noise_std, noise_type=noise_type)
        case "NDTLZ1": return NDTLZ1(noise_std=noise_std, noise_type=noise_type)
        case "NDTLZ2": return NDTLZ2(noise_std=noise_std, noise_type=noise_type)
        case "NDTLZ3": return NDTLZ3(noise_std=noise_std, noise_type=noise_type)
        case "NDTLZ7": return NDTLZ7(noise_std=noise_std, noise_type=noise_type)
        case _: raise ValueError(f"Supplied problem instance name did not match implemented problems. Supplied name '{name}'.")
