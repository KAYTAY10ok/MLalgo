"""
Une COUCHE DENSE : un groupe de neurones qui regardent tous les mêmes entrées.

CE QUE CALCULE UNE COUCHE (propagation avant)
---------------------------------------------
Pour un paquet (« lot ») de n exemples X de forme (n, n_entrees) :

    Z = X · W + b        # somme pondérée : (n, n_entrees)·(n_entrees, n_sorties) -> (n, n_sorties)
    A = f(Z)             # activation appliquée case par case

* ``W[i, j]`` est le POIDS de la LIAISON entre l'entrée i et le neurone j ;
* ``b[j]`` est le BIAIS du neurone j (son « seuil » de déclenchement) ;
* la colonne j de W contient donc toutes les liaisons entrantes du neurone j.

CE QUE CALCULE UNE COUCHE (rétropropagation)
--------------------------------------------
On reçoit ``dA`` = ∂Perte/∂A (comment la perte change si A bouge). Par la
règle de dérivation en chaîne :

    dZ = dA ⊙ f'(Z)      # ⊙ = multiplication case par case
    dW = Xᵀ · dZ         # gradient des poids
    db = Σ dZ (sur les exemples)
    dX = dZ · Wᵀ         # transmis à la couche précédente

C'est tout ! Un réseau profond n'est qu'une pile de ces deux calculs.
"""
from __future__ import annotations

import numpy as np

from ..fonctions.catalogue import obtenir
from .initialisation import initialiser_poids


class CoucheDense:
    def __init__(self, n_entrees: int, n_sorties: int, activation: str = "relu", init: str = "auto",
                 rng: np.random.Generator | None = None, echelle: float = 1.0,
                 W: np.ndarray | None = None, b: np.ndarray | None = None):
        rng = rng or np.random.default_rng()
        self.activation = activation
        self.fn = obtenir(activation)
        self.init = init
        self.W = initialiser_poids(n_entrees, n_sorties, init, activation, rng, echelle) if W is None else np.array(W, float)
        self.b = np.zeros(n_sorties) if b is None else np.array(b, float)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._X: np.ndarray | None = None
        self._Z: np.ndarray | None = None

    # -- dimensions -------------------------------------------------------
    @property
    def n_entrees(self) -> int:
        return self.W.shape[0]

    @property
    def n_sorties(self) -> int:
        return self.W.shape[1]

    @property
    def nb_parametres(self) -> int:
        return self.W.size + self.b.size

    # -- calculs ----------------------------------------------------------
    def propager(self, X: np.ndarray, memoriser: bool = True) -> np.ndarray:
        Z = X @ self.W + self.b
        if memoriser:  # on garde X et Z pour la rétropropagation
            self._X, self._Z = X, Z
        return self.fn.f(Z)

    def retropropager(self, dA: np.ndarray) -> np.ndarray:
        if self._X is None:
            raise RuntimeError("propager() doit être appelé avant retropropager().")
        dZ = dA * self.fn.df(self._Z)
        self.dW = self._X.T @ dZ
        self.db = dZ.sum(axis=0)
        return dZ @ self.W.T

    def copier(self) -> "CoucheDense":
        return CoucheDense(self.n_entrees, self.n_sorties, self.activation, self.init, W=self.W.copy(), b=self.b.copy())

    def __repr__(self) -> str:
        return f"CoucheDense({self.n_entrees} -> {self.n_sorties}, activation={self.activation})"
