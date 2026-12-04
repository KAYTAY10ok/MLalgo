"""
OPTIMISEURS : comment modifier les poids une fois les gradients connus.

Le gradient indique dans quelle direction la perte AUGMENTE le plus vite ; on
fait donc un petit pas dans la direction opposée (« descente de gradient »).
La taille du pas est le **taux d'apprentissage** (learning rate) : trop grand,
on saute par-dessus le minimum ; trop petit, on n'avance pas.

* **SGD**      : w ← w - taux · g
* **Momentum** : on accumule une « vitesse » v ← 0,9·v + g ; w ← w - taux · v.
                 Comme une bille qui prend de l'élan : traverse les zones plates.
* **RMSProp**  : divise le pas par la moyenne mobile de g² : chaque poids a son
                 propre pas adapté.
* **Adam**     : Momentum + RMSProp + correction du démarrage. Le choix par défaut
                 de la plupart des praticiens (Kingma & Ba, 2014).

Deux protections sont ajoutées :
* **régularisation L2** (weight decay) : on ajoute l2·w au gradient, ce qui
  pousse les poids vers 0 et limite le surapprentissage ;
* **écrêtage du gradient** (clipping) : si la norme totale du gradient dépasse
  un seuil, on le réduit, pour éviter les « explosions ».
"""
from __future__ import annotations

import numpy as np


class Optimiseur:
    nom = "base"

    def __init__(self, taux: float = 1e-3, l2: float = 0.0, ecretage: float = 5.0):
        self.taux = taux
        self.l2 = l2
        self.ecretage = ecretage
        self.etat: dict = {}
        self.t = 0

    def _parametres(self, reseau):
        """Liste (clé, paramètre, gradient) ; la L2 ne s'applique qu'aux poids, pas aux biais."""
        for i, couche in enumerate(reseau.couches):
            yield (i, "W"), couche.W, couche.dW + self.l2 * couche.W
            yield (i, "b"), couche.b, couche.db

    def pas(self, reseau) -> float:
        """Met à jour tous les poids du réseau. Renvoie la norme du gradient (diagnostic)."""
        self.t += 1
        triplets = list(self._parametres(reseau))
        norme = float(np.sqrt(sum(float(np.sum(g * g)) for _, _, g in triplets)))
        facteur = self.ecretage / norme if self.ecretage and norme > self.ecretage else 1.0
        for cle, p, g in triplets:
            etat = self.etat.get(cle)
            if etat is None or etat.get("forme") != p.shape:  # le réseau a grandi : on repart de zéro
                etat = self.etat[cle] = {"forme": p.shape}
            p -= self._direction(g * facteur, etat)
        return norme

    def _direction(self, g: np.ndarray, etat: dict) -> np.ndarray:
        raise NotImplementedError


class SGD(Optimiseur):
    nom = "sgd"

    def _direction(self, g, etat):
        return self.taux * g


class Momentum(Optimiseur):
    nom = "momentum"

    def __init__(self, taux=1e-2, l2=0.0, ecretage=5.0, beta=0.9):
        super().__init__(taux, l2, ecretage)
        self.beta = beta

    def _direction(self, g, etat):
        v = etat.setdefault("v", np.zeros_like(g))
        v *= self.beta
        v += g
        return self.taux * v


class RMSProp(Optimiseur):
    nom = "rmsprop"

    def __init__(self, taux=1e-3, l2=0.0, ecretage=5.0, beta=0.9, eps=1e-8):
        super().__init__(taux, l2, ecretage)
        self.beta, self.eps = beta, eps

    def _direction(self, g, etat):
        s = etat.setdefault("s", np.zeros_like(g))
        s *= self.beta
        s += (1 - self.beta) * g * g
        return self.taux * g / (np.sqrt(s) + self.eps)


class Adam(Optimiseur):
    nom = "adam"

    def __init__(self, taux=1e-3, l2=0.0, ecretage=5.0, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__(taux, l2, ecretage)
        self.b1, self.b2, self.eps = beta1, beta2, eps

    def _direction(self, g, etat):
        m = etat.setdefault("m", np.zeros_like(g))
        v = etat.setdefault("v", np.zeros_like(g))
        etat["t"] = etat.get("t", 0) + 1
        m *= self.b1
        m += (1 - self.b1) * g
        v *= self.b2
        v += (1 - self.b2) * g * g
        m_corr = m / (1 - self.b1 ** etat["t"])  # correction : m et v partent de 0
        v_corr = v / (1 - self.b2 ** etat["t"])
        return self.taux * m_corr / (np.sqrt(v_corr) + self.eps)


OPTIMISEURS = {"sgd": SGD, "momentum": Momentum, "rmsprop": RMSProp, "adam": Adam}


def creer_optimiseur(nom: str, taux: float, l2: float = 0.0, ecretage: float = 5.0) -> Optimiseur:
    return OPTIMISEURS[nom](taux=taux, l2=l2, ecretage=ecretage)
