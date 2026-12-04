"""
L'ENTRAÎNEMENT : la boucle qui fait apprendre le réseau.

    pour chaque ÉPOQUE (un passage complet sur les données d'entraînement) :
        mélanger les exemples
        pour chaque LOT de quelques exemples :
            1. propagation avant   : sortie = réseau(X_lot)
            2. perte               : à quel point la sortie est fausse
            3. rétropropagation    : gradient de la perte pour chaque poids
            4. pas d'optimisation  : poids ← poids - taux × gradient (selon l'optimiseur)
        mesurer la perte sur la VALIDATION
        si elle ne s'améliore plus depuis « patience » époques : on arrête
        (ARRÊT PRÉCOCE) et on restaure les meilleurs poids rencontrés.

Pourquoi des LOTS (mini-batches) ? Calculer le gradient sur tous les exemples
est lent ; sur un seul, il est très bruité. Un lot de 16 à 128 exemples est un
bon compromis, et le léger bruit aide même à sortir des mauvais minima.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Callable

import numpy as np

from .metriques import score_principal
from .optimiseurs import creer_optimiseur
from .pertes import perte_et_gradient
from .reseau import Reseau


@dataclass
class ConfigEntrainement:
    taux: float = 1e-3              # taux d'apprentissage
    optimiseur: str = "adam"
    taille_lot: int = 32
    epoques: int = 50
    l2: float = 0.0
    patience: int = 8               # arrêt précoce après N époques sans progrès
    ecretage: float = 5.0           # norme maximale du gradient
    decroissance: float = 0.0       # le taux est multiplié par (1 - decroissance) à chaque époque
    graine: int = 0

    def vers_dict(self) -> dict:
        return asdict(self)


@dataclass
class Historique:
    perte_train: list[float] = field(default_factory=list)
    perte_val: list[float] = field(default_factory=list)
    score_val: list[float] = field(default_factory=list)
    meilleure_epoque: int = 0
    meilleure_perte_val: float = float("inf")
    duree_s: float = 0.0
    interrompu: bool = False
    diverge: bool = False

    def vers_dict(self) -> dict:
        return asdict(self)


def evaluer(reseau: Reseau, X: np.ndarray, Y: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Renvoie (perte, score) du réseau sur un jeu d'exemples, sans apprendre."""
    sortie = reseau.predire_brut(X)
    perte, _ = perte_et_gradient(sortie, Y, reseau.type_tache)
    if reseau.type_tache == "classification":
        pred = sortie.argmax(axis=1)
    else:
        pred = sortie[:, 0]
    return perte, score_principal(reseau.type_tache, y, pred)


def entrainer(reseau: Reseau, X_train: np.ndarray, Y_train: np.ndarray, X_val: np.ndarray, Y_val: np.ndarray,
              y_val: np.ndarray, config: ConfigEntrainement,
              rappel: Callable[[int, float, float, float], None] | None = None,
              limite_secondes: float | None = None) -> Historique:
    """Entraîne ``reseau`` sur place et renvoie l'historique.

    ``rappel(epoque, perte_train, perte_val, score_val)`` est appelé après chaque
    époque (sert à l'affichage en direct). ``Ctrl+C`` arrête proprement en gardant
    les meilleurs poids.
    """
    rng = np.random.default_rng(config.graine)
    opt = creer_optimiseur(config.optimiseur, config.taux, config.l2, config.ecretage)
    hist = Historique()
    meilleurs_poids = reseau.etat_poids()
    sans_progres = 0
    debut = time.perf_counter()
    n = len(X_train)
    lot = max(1, min(config.taille_lot, n))
    try:
        for epoque in range(config.epoques):
            ordre = rng.permutation(n)
            pertes = []
            with np.errstate(over="ignore", invalid="ignore"):
                for i in range(0, n, lot):
                    idx = ordre[i:i + lot]
                    sortie = reseau.propager(X_train[idx])
                    perte, grad = perte_et_gradient(sortie, Y_train[idx], reseau.type_tache)
                    if not np.isfinite(perte):
                        raise FloatingPointError
                    reseau.retropropager(grad)
                    opt.pas(reseau)
                    pertes.append(perte)
                perte_val, score_val = evaluer(reseau, X_val, Y_val, y_val)
            if not np.isfinite(perte_val):
                raise FloatingPointError
            hist.perte_train.append(float(np.mean(pertes)))
            hist.perte_val.append(float(perte_val))
            hist.score_val.append(float(score_val))
            if perte_val < hist.meilleure_perte_val - 1e-9:
                hist.meilleure_perte_val, hist.meilleure_epoque = float(perte_val), epoque
                meilleurs_poids = reseau.etat_poids()
                sans_progres = 0
            else:
                sans_progres += 1
            if rappel:
                rappel(epoque, hist.perte_train[-1], perte_val, score_val)
            if sans_progres >= config.patience:
                break
            if limite_secondes and time.perf_counter() - debut > limite_secondes:
                break
            opt.taux *= (1.0 - config.decroissance)
    except KeyboardInterrupt:
        hist.interrompu = True
    except FloatingPointError:
        # Les calculs ont explosé (taux trop grand, fonction instable…) : on le signale.
        hist.diverge = True
    reseau.restaurer_poids(meilleurs_poids)
    hist.duree_s = time.perf_counter() - debut
    return hist
