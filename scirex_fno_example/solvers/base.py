"""Base PDE solver"""
import numpy as np


class PDESolver:
    """Base class for PDE solvers"""
    
    @staticmethod
    def _check_stability(u: np.ndarray, step: int) -> bool:
        """Check if solution is stable"""
        if np.any(np.isnan(u)) or np.any(np.isinf(u)):
            print(f"Solution became unstable at step {step}")
            return False
        return True