"""
MÉTRIQUES : des notes compréhensibles par un humain.

La perte sert à l'apprentissage, mais elle est peu parlante. On affiche donc :

* **R²** (régression) : 1 = prédiction parfaite, 0 = pas mieux que de toujours
  répondre la moyenne, négatif = pire que la moyenne.
* **MAE** : erreur absolue moyenne, dans l'unité de la cible (ex. euros).
* **RMSE** : racine de l'erreur quadratique moyenne (pénalise les grosses erreurs).
* **Exactitude** (classification) : pourcentage de bonnes réponses.
* **F1 macro** : moyenne, sur toutes les classes, de l'équilibre précision/rappel.
  Indispensable quand une classe est rare (ex. « sauter » est rare dans le jeu).
* **Matrice de confusion** : ligne = vraie classe, colonne = classe prédite.
* **Corrélation de Spearman** : le CLASSEMENT prédit ressemble-t-il au vrai
  classement ? (parfait pour trier des annonces).
"""
from __future__ import annotations

import numpy as np


def r2(vrai: np.ndarray, pred: np.ndarray) -> float:
    vrai, pred = np.ravel(vrai), np.ravel(pred)
    ss_res = float(np.sum((vrai - pred) ** 2))
    ss_tot = float(np.sum((vrai - vrai.mean()) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0


def mae(vrai, pred) -> float:
    return float(np.mean(np.abs(np.ravel(vrai) - np.ravel(pred))))


def rmse(vrai, pred) -> float:
    return float(np.sqrt(np.mean((np.ravel(vrai) - np.ravel(pred)) ** 2)))


def exactitude(vrai, pred) -> float:
    return float(np.mean(np.ravel(vrai) == np.ravel(pred)))


def matrice_confusion(vrai, pred, nb_classes: int) -> np.ndarray:
    M = np.zeros((nb_classes, nb_classes), dtype=int)
    np.add.at(M, (np.ravel(vrai).astype(int), np.ravel(pred).astype(int)), 1)
    return M


def f1_macro(vrai, pred, nb_classes: int) -> float:
    M = matrice_confusion(vrai, pred, nb_classes)
    f1s = []
    for k in range(nb_classes):
        tp = M[k, k]
        fp = M[:, k].sum() - tp
        fn = M[k, :].sum() - tp
        if tp + fp + fn == 0:
            continue
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s)) if f1s else 0.0


def _rangs(v: np.ndarray) -> np.ndarray:
    ordre = np.argsort(v, kind="mergesort")
    rangs = np.empty(len(v))
    rangs[ordre] = np.arange(len(v))
    return rangs


def spearman(a, b) -> float:
    a, b = np.ravel(a), np.ravel(b)
    if len(a) < 2:
        return 0.0
    ra, rb = _rangs(a), _rangs(b)
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def score_principal(type_tache: str, vrai, pred) -> float:
    """La note mise en avant partout : exactitude (classification) ou R² (régression)."""
    return exactitude(vrai, pred) if type_tache == "classification" else r2(vrai, pred)


def nom_score(type_tache: str) -> str:
    return "exactitude" if type_tache == "classification" else "R²"


def format_score(type_tache: str, valeur: float) -> str:
    if valeur is None or not np.isfinite(valeur):
        return "échec"
    if type_tache == "classification":
        return f"{valeur * 100:6.2f}%"
    return f"{valeur:+.4f}"
