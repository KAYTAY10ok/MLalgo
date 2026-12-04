"""
FONCTIONS DE PERTE : mesurer « à quel point le réseau se trompe ».

Le réseau apprend en faisant baisser ce nombre. Chaque fonction renvoie la
perte (un nombre) ET son gradient par rapport à la sortie du réseau (le point
de départ de la rétropropagation).

* **Régression** -> erreur quadratique moyenne (MSE) :
      perte = moyenne( (prédiction - cible)² )
  Les grosses erreurs coûtent très cher (elles sont au carré).

* **Classification** -> softmax + entropie croisée :
      p = softmax(z)    transforme les scores bruts z en probabilités qui somment à 1
      perte = -moyenne( ln p[classe_correcte] )
  Si le réseau donne 99 % à la bonne classe, perte ≈ 0,01 ; s'il donne 1 %, perte ≈ 4,6.
  Gradient remarquablement simple : (p - cible_one_hot) / n.
"""
from __future__ import annotations

import numpy as np


def softmax(Z: np.ndarray) -> np.ndarray:
    # On soustrait le maximum de chaque ligne : le résultat est identique
    # mathématiquement mais exp() ne déborde plus jamais.
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def mse(sortie: np.ndarray, cible: np.ndarray) -> tuple[float, np.ndarray]:
    diff = sortie - cible
    perte = float(np.mean(diff ** 2))
    gradient = 2.0 * diff / diff.size
    return perte, gradient


def entropie_croisee(logits: np.ndarray, cible_one_hot: np.ndarray) -> tuple[float, np.ndarray]:
    P = softmax(logits)
    n = logits.shape[0]
    perte = float(-np.sum(cible_one_hot * np.log(P + 1e-12)) / n)
    gradient = (P - cible_one_hot) / n
    return perte, gradient


def perte_et_gradient(sortie: np.ndarray, cible: np.ndarray, type_tache: str) -> tuple[float, np.ndarray]:
    if type_tache == "classification":
        return entropie_croisee(sortie, cible)
    return mse(sortie, cible)


def nom_perte(type_tache: str) -> str:
    return "entropie croisée (softmax)" if type_tache == "classification" else "erreur quadratique moyenne (MSE)"
