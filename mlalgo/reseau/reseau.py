"""
LE RÉSEAU DE NEURONES : une pile de couches denses (perceptron multicouche).

    entrées ──► couche cachée 1 ──► couche cachée 2 ──► … ──► couche de sortie
               (activation f)      (activation f)            (identité : scores bruts)

* Couches cachées : la fonction d'activation choisie par le banc d'essai.
* Couche de sortie : identité. Les scores bruts deviennent des probabilités
  (softmax) dans la fonction de perte pour une classification, ou restent tels
  quels pour une régression.

CROISSANCE (ce qui permet de « fabriquer petit à petit » le réseau)
-------------------------------------------------------------------
* :meth:`Reseau.elargir` ajoute k neurones à une couche cachée. Leurs liaisons
  SORTANTES sont initialisées presque à 0 : au moment de l'ajout, le réseau
  calcule (presque) exactement la même chose qu'avant — on ne détruit pas ce
  qui a déjà été appris (idée de « Net2Net », Chen, Goodfellow & Shlens 2015).
* :meth:`Reseau.approfondir` insère une nouvelle couche initialisée proche de
  l'identité (matrice diagonale) : là encore le réseau garde ses connaissances,
  exactement pour ReLU et approximativement pour les autres fonctions.

Il n'y a AUCUNE limite codée en dur sur le nombre de couches ou de neurones :
seule la mémoire de la machine borne la taille.
"""
from __future__ import annotations

import numpy as np

from ..fonctions.catalogue import obtenir
from .couche import CoucheDense


class Reseau:
    def __init__(self, couches: list[CoucheDense], type_tache: str):
        self.couches = couches
        self.type_tache = type_tache

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    @classmethod
    def creer(cls, n_entrees: int, tailles_cachees: list[int], n_sorties: int, activation: str,
              type_tache: str, init: str = "auto", rng: np.random.Generator | None = None,
              echelle: float = 1.0) -> "Reseau":
        rng = rng or np.random.default_rng()
        couches, precedent = [], n_entrees
        for taille in tailles_cachees:
            couches.append(CoucheDense(precedent, taille, activation, init, rng, echelle))
            precedent = taille
        couches.append(CoucheDense(precedent, n_sorties, "identite", "xavier", rng))
        return cls(couches, type_tache)

    # ------------------------------------------------------------------
    # Calculs
    # ------------------------------------------------------------------
    def propager(self, X: np.ndarray, memoriser: bool = True) -> np.ndarray:
        A = X
        for couche in self.couches:
            A = couche.propager(A, memoriser)
        return A

    def retropropager(self, dSortie: np.ndarray) -> None:
        d = dSortie
        for couche in reversed(self.couches):
            d = couche.retropropager(d)

    def predire_brut(self, X: np.ndarray, taille_lot: int = 4096) -> np.ndarray:
        """Sortie brute du réseau, calculée par paquets pour économiser la mémoire."""
        if len(X) <= taille_lot:
            return self.propager(X, memoriser=False)
        return np.vstack([self.propager(X[i:i + taille_lot], memoriser=False) for i in range(0, len(X), taille_lot)])

    def activations(self, X: np.ndarray) -> list[np.ndarray]:
        """Valeurs de sortie de chaque couche (pour visualiser ce que « voient » les neurones)."""
        sorties, A = [], X
        for couche in self.couches:
            A = couche.propager(A, memoriser=False)
            sorties.append(A)
        return sorties

    # ------------------------------------------------------------------
    # Informations
    # ------------------------------------------------------------------
    @property
    def tailles(self) -> list[int]:
        return [self.couches[0].n_entrees] + [c.n_sorties for c in self.couches]

    @property
    def nb_parametres(self) -> int:
        return sum(c.nb_parametres for c in self.couches)

    @property
    def nb_liaisons(self) -> int:
        return sum(c.W.size for c in self.couches)

    @property
    def nb_neurones_caches(self) -> int:
        return sum(c.n_sorties for c in self.couches[:-1])

    @property
    def nb_couches_cachees(self) -> int:
        return len(self.couches) - 1

    @property
    def activation(self) -> str:
        return self.couches[0].activation if len(self.couches) > 1 else "identite"

    def neurone(self, indice_couche: int, j: int) -> dict:
        """Fiche d'identité du neurone j de la couche ``indice_couche``."""
        couche = self.couches[indice_couche]
        suivante = self.couches[indice_couche + 1] if indice_couche + 1 < len(self.couches) else None
        return {
            "couche": indice_couche,
            "indice": j,
            "activation": couche.activation,
            "biais": float(couche.b[j]),
            "poids_entrants": couche.W[:, j].copy(),
            "poids_sortants": suivante.W[j, :].copy() if suivante is not None else None,
        }

    def description(self) -> str:
        cachees = " → ".join(str(t) for t in self.tailles[1:-1]) or "aucune"
        return (f"{self.tailles[0]} entrées → [{cachees}] ({self.activation}) → {self.tailles[-1]} sorties, "
                f"{self.nb_parametres:,} paramètres".replace(",", " "))

    # ------------------------------------------------------------------
    # Croissance
    # ------------------------------------------------------------------
    def elargir(self, indice_couche: int, k: int, rng: np.random.Generator,
                echelle_sortie: float = 1e-3) -> list[int]:
        """Ajoute ``k`` neurones à la couche cachée ``indice_couche``. Renvoie leurs indices."""
        if indice_couche >= len(self.couches) - 1:
            raise ValueError("Seules les couches cachées peuvent être élargies.")
        couche, suivante = self.couches[indice_couche], self.couches[indice_couche + 1]
        ancien = couche.n_sorties
        tmp = CoucheDense(couche.n_entrees, k, couche.activation, couche.init, rng)
        # Les poids entrants des nouveaux neurones suivent la même loi que ceux de la couche.
        couche.W = np.hstack([couche.W, tmp.W])
        couche.b = np.concatenate([couche.b, np.zeros(k)])
        # Liaisons sortantes quasi nulles : la sortie du réseau ne change presque pas.
        suivante.W = np.vstack([suivante.W, rng.normal(0.0, echelle_sortie, size=(k, suivante.n_sorties))])
        for c in (couche, suivante):
            c.dW, c.db = np.zeros_like(c.W), np.zeros_like(c.b)
        return list(range(ancien, ancien + k))

    def approfondir(self, apres_couche: int, rng: np.random.Generator, bruit: float = 1e-2) -> int:
        """Insère une nouvelle couche cachée juste après la couche ``apres_couche``.

        La nouvelle couche a autant de neurones que la précédente et commence
        proche de l'identité (W ≈ I) : elle « laisse passer » le signal puis apprend.
        Renvoie l'indice de la nouvelle couche.
        """
        precedente = self.couches[apres_couche]
        largeur = precedente.n_sorties
        W = np.eye(largeur) + rng.normal(0.0, bruit, size=(largeur, largeur))
        nouvelle = CoucheDense(largeur, largeur, precedente.activation, precedente.init, W=W, b=np.zeros(largeur))
        self.couches.insert(apres_couche + 1, nouvelle)
        return apres_couche + 1

    # ------------------------------------------------------------------
    # Copie et sauvegarde
    # ------------------------------------------------------------------
    def copier(self) -> "Reseau":
        return Reseau([c.copier() for c in self.couches], self.type_tache)

    def etat_poids(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [(c.W.copy(), c.b.copy()) for c in self.couches]

    def restaurer_poids(self, etat: list[tuple[np.ndarray, np.ndarray]]) -> None:
        for c, (W, b) in zip(self.couches, etat):
            c.W, c.b = W.copy(), b.copy()

    def vers_dict(self, inclure_poids: bool = True) -> dict:
        d = {
            "type_tache": self.type_tache,
            "tailles": self.tailles,
            "couches": [],
        }
        for i, c in enumerate(self.couches):
            fn = obtenir(c.activation)
            info = {"indice": i, "type": "dense", "entrees": c.n_entrees, "sorties": c.n_sorties,
                    "activation": c.activation, "activation_formule": fn.formule, "init": c.init,
                    "nb_parametres": c.nb_parametres, "role": "sortie" if i == len(self.couches) - 1 else "cachee"}
            if inclure_poids:
                info["W"] = c.W.tolist()
                info["b"] = c.b.tolist()
            d["couches"].append(info)
        return d

    @classmethod
    def depuis_poids(cls, activations: list[str], poids: list[tuple[np.ndarray, np.ndarray]], type_tache: str) -> "Reseau":
        couches = [CoucheDense(W.shape[0], W.shape[1], act, "xavier", W=W, b=b) for act, (W, b) in zip(activations, poids)]
        return cls(couches, type_tache)
