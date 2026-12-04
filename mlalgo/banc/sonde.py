"""
LES ESSAIS UNITAIRES DU BANC : ce qui est exécuté (et chronométré) des milliers de fois.

1) LE NEURONE SONDE (évaluation ultra-rapide d'une fonction du tableau)
----------------------------------------------------------------------
Pour juger une fonction f sur les données, on construit une mini-couche de m
neurones « sondes » dont les poids d'entrée sont TIRÉS AU HASARD :

    H = f( X · W + b )      W ~ Normale(0, échelle/√d),  b ~ Uniforme(-biais, +biais)

puis on calcule EXACTEMENT (sans itérations) la meilleure façon de combiner
ces m neurones pour prédire la cible, par les moindres carrés régularisés :

    A = (HᵀH + λI)⁻¹ · Hᵀ · Y          (régression « ridge »)
    prédiction = H_validation · A

Cette technique s'appelle une « machine à apprentissage extrême » (Extreme
Learning Machine, Huang et al. 2006). Elle prend une fraction de milliseconde
et révèle très bien si la FORME de f convient aux données : si même des
neurones aléatoires utilisant f expliquent bien la cible, un vrai réseau
entraîné avec f fera encore mieux.

Les paramètres testés à chaque essai :
* ``echelle``  : amplitude des poids (quelle partie de la courbe de f est utilisée) ;
* ``biais``    : étendue des seuils des neurones ;
* ``neurones`` : nombre de neurones sondes m ;
* ``lambda``   : force de la régularisation ;
* ``graine``   : tirage aléatoire (deux graines = deux réseaux sondes différents).

2) L'ESSAI D'HYPERPARAMÈTRES (court entraînement réel)
------------------------------------------------------
Un petit réseau (1 couche cachée) est vraiment entraîné quelques époques avec
un taux d'apprentissage, un optimiseur, une taille de lot, une régularisation
et une initialisation donnés. Plus lent (dizaines de ms) mais plus fidèle.

Les deux fonctions d'évaluation lisent les données dans une variable globale
``_DONNEES`` : chaque processus (cœur du processeur) en reçoit une copie une
seule fois au démarrage, au lieu de la recevoir à chaque essai.
"""
from __future__ import annotations

import signal
import time

import numpy as np

from ..fonctions.catalogue import obtenir

_DONNEES: dict | None = None


def initialiser_travailleur(donnees: dict) -> None:
    """Installe les données d'essai dans le processus courant."""
    global _DONNEES
    _DONNEES = donnees


def initialiser_processus(donnees: dict) -> None:
    """Initialisation d'un processus de calcul parallèle.

    Il ignore Ctrl+C : c'est le processus principal qui gère l'arrêt proprement.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    np.seterr(all="ignore")
    initialiser_travailleur(donnees)


def preparer_donnees(partition, type_tache: str, n_max_train: int = 1500, n_max_val: int = 600,
                     graine: int = 0, **extra) -> dict:
    """Sous-échantillonne la partition pour que chaque essai reste très rapide."""
    rng = np.random.default_rng(graine)

    def extrait(X, Y, y, n_max):
        if len(X) <= n_max:
            return X, Y, y
        idx = rng.choice(len(X), n_max, replace=False)
        return X[idx], Y[idx], y[idx]

    Xtr, Ytr, ytr = extrait(partition.X_train, partition.Y_train, partition.y_train, n_max_train)
    Xva, Yva, yva = extrait(partition.X_val, partition.Y_val, partition.y_val, n_max_val)
    return {"Xtr": Xtr, "Ytr": Ytr, "ytr": ytr, "Xva": Xva, "Yva": Yva, "yva": yva, "type": type_tache, **extra}


def score_sonde(fid: str, echelle: float, biais: float, neurones: int, lam: float, graine: int) -> float:
    """Score de validation d'une couche sonde utilisant la fonction ``fid``."""
    D = _DONNEES
    Xtr, Xva = D["Xtr"], D["Xva"]
    rng = np.random.default_rng(graine)
    d = Xtr.shape[1]
    W = rng.normal(0.0, echelle / np.sqrt(d), size=(d, neurones))
    b = rng.uniform(-biais, biais, size=neurones)
    f = obtenir(fid).f
    with np.errstate(all="ignore"):
        Htr = f(Xtr @ W + b)
        Hva = f(Xva @ W + b)
        if not (np.all(np.isfinite(Htr)) and np.all(np.isfinite(Hva))):
            return float("nan")
        Htr = np.hstack([Htr, np.ones((len(Htr), 1))])  # colonne de 1 = biais de la sortie
        Hva = np.hstack([Hva, np.ones((len(Hva), 1))])
        G = Htr.T @ Htr
        G[np.diag_indices_from(G)] += lam * (np.trace(G) / G.shape[0] + 1e-12)
        try:
            A = np.linalg.solve(G, Htr.T @ D["Ytr"])
        except np.linalg.LinAlgError:
            return float("nan")
        sortie = Hva @ A
    if not np.all(np.isfinite(sortie)):
        return float("nan")
    if D["type"] == "classification":
        return float(np.mean(sortie.argmax(axis=1) == D["yva"]))
    y = D["yva"]
    ss_tot = float(np.sum((y - y.mean()) ** 2)) or 1.0
    return max(-10.0, 1.0 - float(np.sum((y - sortie[:, 0]) ** 2)) / ss_tot)


def evaluer_sonde(essai: dict) -> dict:
    """Exécute UN essai du banc et mesure sa durée à la nanoseconde près."""
    t0 = time.perf_counter_ns()
    score = score_sonde(essai["fonction"], essai["echelle"], essai["biais"], essai["neurones"],
                        essai["lambda"], essai["graine"])
    essai = dict(essai)
    essai["score"] = score
    essai["duree_ms"] = (time.perf_counter_ns() - t0) / 1e6
    return essai


def evaluer_hyper(essai: dict) -> dict:
    """Entraîne vraiment un petit réseau avec les hyperparamètres de ``essai``."""
    from ..reseau.entraineur import ConfigEntrainement, entrainer, evaluer
    from ..reseau.reseau import Reseau

    D = _DONNEES
    t0 = time.perf_counter_ns()
    rng = np.random.default_rng(essai["graine"])
    reseau = Reseau.creer(D["Xtr"].shape[1], [essai["neurones"]], D["Ytr"].shape[1], essai["fonction"], D["type"],
                          essai["init"], rng, essai.get("echelle", 1.0))
    cfg = ConfigEntrainement(taux=essai["taux"], optimiseur=essai["optimiseur"], taille_lot=essai["taille_lot"],
                             epoques=D.get("epoques", 8), l2=essai["l2"], patience=D.get("epoques", 8),
                             graine=essai["graine"])
    hist = entrainer(reseau, D["Xtr"], D["Ytr"], D["Xva"], D["Yva"], D["yva"], cfg, limite_secondes=D.get("limite_s", 5.0))
    with np.errstate(all="ignore"):
        perte, score = evaluer(reseau, D["Xva"], D["Yva"], D["yva"])
    essai = dict(essai)
    essai["perte_val"] = float(perte) if np.isfinite(perte) else float("inf")
    essai["score"] = float(score) if np.isfinite(score) else float("nan")
    essai["diverge"] = hist.diverge
    essai["epoques_faites"] = len(hist.perte_val)
    essai["duree_ms"] = (time.perf_counter_ns() - t0) / 1e6
    return essai
