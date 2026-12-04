"""
Initialisation des poids : par quelles valeurs commencer ?

Si tous les poids valaient 0, tous les neurones d'une couche calculeraient la
même chose et recevraient le même gradient : ils resteraient identiques pour
toujours (« problème de symétrie »). On tire donc des valeurs aléatoires…
mais pas n'importe lesquelles :

* trop grandes  -> les sommes explosent, les fonctions en S saturent ;
* trop petites  -> le signal s'éteint de couche en couche.

Les règles classiques choisissent l'écart-type pour que la variance du signal
reste à peu près constante à travers les couches :

=========  ===========================  ==========================================
Nom        Écart-type                   Pour quelles fonctions ?
=========  ===========================  ==========================================
xavier     √(2 / (n_entrées + n_sorties)) tanh, sigmoïde, fonctions symétriques (Glorot & Bengio 2010)
he         √(2 / n_entrées)             ReLU et cousines (He et al. 2015)
lecun      √(1 / n_entrées)             SELU (LeCun 1998)
sonde      échelle / √(n_entrées)       échelle trouvée par le banc d'essai de ce programme
=========  ===========================  ==========================================
"""
from __future__ import annotations

import numpy as np

from ..fonctions.catalogue import obtenir

METHODES = ("xavier", "he", "lecun", "sonde")


def ecart_type_init(n_entrees: int, n_sorties: int, methode: str, echelle: float = 1.0) -> float:
    if methode == "xavier":
        return float(np.sqrt(2.0 / (n_entrees + n_sorties)))
    if methode == "he":
        return float(np.sqrt(2.0 / n_entrees))
    if methode == "lecun":
        return float(np.sqrt(1.0 / n_entrees))
    if methode == "sonde":
        return float(echelle / np.sqrt(n_entrees))
    raise ValueError(f"Méthode d'initialisation inconnue : {methode}")


def resoudre_methode(methode: str, activation: str) -> str:
    """« auto » => méthode conseillée pour cette fonction d'activation dans le catalogue."""
    return obtenir(activation).init_conseillee if methode == "auto" else methode


def initialiser_poids(n_entrees: int, n_sorties: int, methode: str, activation: str,
                      rng: np.random.Generator, echelle: float = 1.0) -> np.ndarray:
    """Matrice de poids (n_entrees × n_sorties) tirée selon une loi normale centrée."""
    methode = resoudre_methode(methode, activation)
    sigma = ecart_type_init(n_entrees, n_sorties, methode, echelle)
    return rng.normal(0.0, sigma, size=(n_entrees, n_sorties))
