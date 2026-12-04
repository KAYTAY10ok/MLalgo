"""
Le MODÈLE COMPLET = réseau + tout ce qu'il faut pour l'utiliser sur des données brutes.

Le réseau ne comprend que des nombres normalisés. Pour prédire sur une vraie
annonce ou une vraie image, il faut :
  1. normaliser les entrées avec les MÊMES moyennes/écarts-types que pendant l'entraînement ;
  2. passer dans le réseau ;
  3. revenir à l'unité d'origine (régression) ou choisir la classe la plus probable.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..donnees.jeu_de_donnees import Normaliseur
from .pertes import softmax
from .reseau import Reseau


@dataclass
class ModeleComplet:
    reseau: Reseau
    norm_entrees: Normaliseur
    norm_sortie: Normaliseur | None
    type_tache: str
    classes: list[str] | None
    noms_entrees: list[str]
    nom_sortie: str

    def sortie_brute(self, X_brut: np.ndarray) -> np.ndarray:
        X = self.norm_entrees.transformer(np.atleast_2d(np.asarray(X_brut, dtype=float)))
        return self.reseau.predire_brut(X)

    def predire(self, X_brut: np.ndarray) -> np.ndarray:
        """Régression : valeurs dans l'unité d'origine. Classification : indices de classes."""
        s = self.sortie_brute(X_brut)
        if self.type_tache == "classification":
            return s.argmax(axis=1)
        return self.norm_sortie.inverse(s)[:, 0]

    def probabilites(self, X_brut: np.ndarray) -> np.ndarray:
        if self.type_tache != "classification":
            raise ValueError("Les probabilités n'ont de sens que pour une classification.")
        return softmax(self.sortie_brute(X_brut))
