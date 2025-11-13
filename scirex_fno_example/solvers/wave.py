"""Wave equation solver"""
import numpy as np
from typing import Tuple
from .base import PDESolver


class WaveSolver(PDESolver):
    """Solver for wave equation: u_tt = c^2 u_xx"""
    
    @staticmethod
    def solve(nx: int = 256, nt: int = 100, c: float = 1.0, 
              L: float = 1.0, T: float = 0.3) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Solve wave equation with periodic boundary conditions
        
        Args:
            nx: Number of spatial points
            nt: Number of time steps
            c: Wave speed
            L: Domain length
            T: Final time
            
        Returns:
            Tuple of (x, t, u) arrays
        """
        x = np.linspace(0, L, nx)
        dx = x[1] - x[0]
        
        # Ensure CFL stability
        dt_max = 0.5 * dx / c
        dt = min(T / nt, dt_max)
        nt_actual = int(np.ceil(T / dt)) + 1
        t = np.linspace(0, T, nt_actual)
        dt = t[1] - t[0]
        
        # Initial condition: Gaussian pulse
        u0 = np.exp(-100 * (x - 0.5)**2)
        
        # Solution array
        u = np.zeros((nt_actual, nx))
        u[0] = u0
        u[1] = u0  # Zero initial velocity
        
        # Finite difference
        r = (c * dt / dx) ** 2
        if r > 1.0:
            raise ValueError(f"CFL condition violated: r={r:.4f} > 1.0")
        
        for n in range(1, nt_actual - 1):
            u[n+1, 1:-1] = (2*u[n, 1:-1] - u[n-1, 1:-1] + 
                            r * (u[n, 2:] - 2*u[n, 1:-1] + u[n, :-2]))
            # Periodic boundary
            u[n+1, 0] = (2*u[n, 0] - u[n-1, 0] + r * (u[n, 1] - 2*u[n, 0] + u[n, -1]))
            u[n+1, -1] = (2*u[n, -1] - u[n-1, -1] + r * (u[n, 0] - 2*u[n, -1] + u[n, -2]))
            
            if not PDESolver._check_stability(u[n+1], n+1):
                return x, t[:n+1], u[:n+1]
        
        return x, t, u