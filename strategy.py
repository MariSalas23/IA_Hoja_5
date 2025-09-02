# strategy.py
from __future__ import annotations
import numpy as np
from abc import ABC, abstractmethod


class Strategy(ABC):
    def compute_distribution(self, origin: dict, mapping: dict) -> np.ndarray:
        """
        Compute the induced distribution of a random variable X over {0,1,2}.

        Parameters
        ----------
        origin : dict of {int: float}
            Base probability measure on Ω. Keys are sample points ω,
            values are probabilities.
        mapping : dict of {int: list}
            Random variable X. Keys are outcome categories in {0,1,2},
            values are lists of points w that map to that category.


        Returns
        -------
        dist : ndarray of shape (3,)
            Normalized distribution (P[X=0], P[X=1], P[X=2]).
        """

        # Validaciones
        if not isinstance(origin, dict):
            raise TypeError("Origin must be a dict.")
        if len(origin) == 0:
            raise ValueError("Origin is empty.")
        total = float(np.sum(list(origin.values())))
        if total <= 0: # Si la suma no positiva, no se puede normalizar la medida de probabilidad
            raise ValueError("Origin probabilities must result in positive value.")

        norm_origin = {w: float(p) / total for w, p in origin.items()} # Normalizar la medida base sobre Ω

        dist = np.zeros(3, dtype=float)
        for k in (0, 1, 2): # Acumular por categorías: 0,1,2
            ws = mapping.get(k, [])
            s = 0.0
            for w in ws:
                s += norm_origin.get(w, 0.0)
            dist[k] = s

        s = dist.sum() # Normalizar en caso de que el mapping no cubra toda la masa
        if s > 0:
            dist = dist / s

        return dist # Returns ndarray of shape (3,). Normalized distribution (P[X=0], P[X=1], P[X=2]).

    def expected_payoff(self, opponent_dist, payoff_table) -> np.ndarray:
        """
        Compute expected payoff of each action.

        Parameters
        ----------
        opponent_dist : array-like of shape (3,) or dict {int: float}
            Opponent distribution over {0,1,2}. If dict, must have keys 0,1,2.
        payoff_table : array-like of shape (3,3)
            Payoff matrix: rows = our actions a, cols = opponent outcomes o.

        Returns
        -------
        values : ndarray of shape (3,)
            Expected payoff of each action a=0,1,2.
        """

        # Convertir/normalizar la distribución del oponente p(o)
        if isinstance(opponent_dist, dict):
            p = np.array([opponent_dist.get(i, 0.0) for i in range(3)], dtype=float)
        else:
            p = np.asarray(opponent_dist, dtype=float).reshape(-1)
        if p.size != 3:
            raise ValueError("Must have length 3.")
        s = p.sum()
        if s <= 0:
            raise ValueError("Must have positive sum.")
        p = np.clip(p, 0.0, np.inf) / p.sum()

        # Validar la tabla de pagos
        table = np.asarray(payoff_table, dtype=float)
        if table.shape != (3, 3):
            raise ValueError("Must have shape (3,3).")

        # Valor esperado por acción (fila)
        return table @ p # Returns ndarray of shape (3,). Expected payoff of each action a=0,1,2.

    def expected_utility(self, opponent_dist, payoff_table, utility_fn) -> np.ndarray:
        """
        Compute expected utility of each action.

        Parameters
        ----------
        opponent_dist : array-like of shape (3,) or dict {int: float}
            Opponent distribution over {0,1,2}.
        payoff_table : array-like of shape (3,3)
            Payoff matrix.
        utility_fn : callable
            Function applied elementwise to the payoff_table.

        Returns
        -------
        values : ndarray of shape (3,)
            Expected utility of each action a=0,1,2.
        """

        # Convertir/normalizar p(o) como en expected_payoff
        if isinstance(opponent_dist, dict):
            p = np.array([opponent_dist.get(i, 0.0) for i in range(3)], dtype=float)
        else:
            p = np.asarray(opponent_dist, dtype=float).reshape(-1)
        if p.size != 3:
            raise ValueError("Must have length 3.")
        s = p.sum()
        if s <= 0:
            raise ValueError("Must have positive sum.")
        p = np.clip(p, 0.0, np.inf) / p.sum()

        # Validar y aplicar utilidad sobre la matriz de pagos
        table = np.asarray(payoff_table, dtype=float)
        if table.shape != (3, 3):
            raise ValueError("Must have shape (3,3).")

        # utility_fn se aplica sobre la matriz de pagos
        util_table = utility_fn(table)

        util_table = np.asarray(util_table)
        if util_table.shape != table.shape:
            # Intentar aplicar elemento a elemento
            try:
                util_table = np.vectorize(utility_fn)(table)
            except Exception:
                pass
            util_table = np.asarray(util_table)
            # Si aún no coincide, broadcastear el escalar a (3,3)
            if util_table.shape != table.shape:
                util_table = np.full_like(table, float(np.squeeze(util_table)))

        return util_table @ p # Returns ndarray of shape (3,). Expected utility of each action a=0,1,2.

    @abstractmethod
    def decision(self, rng: np.random.Generator) -> int:
        """
        Decide which action to take.

        Parameters
        ----------
        rng : numpy.random.Generator
            Random number generator for tie-breaking.

        Returns
        -------
        action : int
            The chosen action in {0=Rock, 1=Paper, 2=Scissors}.
        """
        raise NotImplementedError("Subclasses must implement this method.")