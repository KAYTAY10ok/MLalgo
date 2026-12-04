"""
UN NEURONE, PAS À PAS (version pédagogique en Python pur, sans NumPy).

Ce fichier n'est pas utilisé pour l'entraînement (trop lent) : il sert à
COMPRENDRE. Le menu « Mode apprendre » l'utilise pour montrer chaque calcul
avec de vrais nombres.

Un neurone artificiel fait trois choses :

1. **Somme pondérée** : chaque entrée xᵢ est multipliée par le poids wᵢ de sa
   liaison, puis on additionne et on ajoute le biais b :
       z = w₁·x₁ + w₂·x₂ + … + wₙ·xₙ + b
2. **Activation** : a = f(z), où f vient du tableau des fonctions.
3. **Apprentissage** (s'il connaît la bonne réponse y) :
       erreur      e = a - y
       perte       L = e²
       ∂L/∂a       = 2e
       ∂L/∂z       = 2e · f'(z)              (dérivation en chaîne)
       ∂L/∂wᵢ      = 2e · f'(z) · xᵢ
       ∂L/∂b       = 2e · f'(z)
       mise à jour wᵢ ← wᵢ - taux · ∂L/∂wᵢ   (descente de gradient)

Un réseau de neurones n'est rien d'autre que des milliers de ces neurones
branchés les uns aux autres, et calculés en parallèle sous forme de matrices.
"""
from __future__ import annotations

import math

import numpy as np

from ..fonctions.catalogue import obtenir


class Neurone:
    def __init__(self, poids: list[float], biais: float = 0.0, activation: str = "sigmoide"):
        self.poids = list(poids)
        self.biais = float(biais)
        self.activation = activation

    def _f(self, z: float) -> float:
        return float(obtenir(self.activation).f(np.asarray(z, dtype=float)))

    def _df(self, z: float) -> float:
        return float(obtenir(self.activation).df(np.asarray(z, dtype=float)))

    def calculer(self, entrees: list[float]) -> tuple[float, float, list[str]]:
        """Renvoie (z, a, explication) où explication détaille chaque opération."""
        if len(entrees) != len(self.poids):
            raise ValueError("Il faut autant d'entrées que de poids.")
        lignes = ["1) Somme pondérée z = Σ wᵢ·xᵢ + b"]
        z = 0.0
        for i, (w, x) in enumerate(zip(self.poids, entrees), 1):
            terme = w * x
            z += terme
            lignes.append(f"   w{i}·x{i} = {w:+.4f} × {x:+.4f} = {terme:+.4f}   (cumul : {z:+.4f})")
        z += self.biais
        lignes.append(f"   + biais b = {self.biais:+.4f}  →  z = {z:+.4f}")
        a = self._f(z)
        fn = obtenir(self.activation)
        lignes.append(f"2) Activation a = f(z) avec f = {fn.nom} : {fn.formule}")
        lignes.append(f"   a = f({z:+.4f}) = {a:+.6f}")
        return z, a, lignes

    def apprendre(self, entrees: list[float], cible: float, taux: float = 0.5) -> tuple[float, list[str]]:
        """Un pas de descente de gradient sur la perte (a - cible)². Renvoie (perte_avant, explication)."""
        z, a, lignes = self.calculer(entrees)
        e = a - cible
        perte = e * e
        dfz = self._df(z)
        delta = 2 * e * dfz
        lignes += [
            f"3) Erreur e = a - y = {a:+.6f} - {cible:+.4f} = {e:+.6f}   →   perte L = e² = {perte:.6f}",
            f"4) Gradient : ∂L/∂z = 2·e·f'(z) = 2 × {e:+.6f} × {dfz:+.6f} = {delta:+.6f}",
        ]
        for i, x in enumerate(entrees):
            g = delta * x
            ancien = self.poids[i]
            self.poids[i] -= taux * g
            lignes.append(f"   w{i + 1} : ∂L/∂w = {delta:+.5f} × {x:+.4f} = {g:+.5f}  →  "
                          f"w ← {ancien:+.5f} - {taux} × {g:+.5f} = {self.poids[i]:+.5f}")
        ancien_b = self.biais
        self.biais -= taux * delta
        lignes.append(f"   b  : ∂L/∂b = {delta:+.5f}  →  b ← {ancien_b:+.5f} - {taux} × {delta:+.5f} = {self.biais:+.5f}")
        _, a2, _ = self.calculer(entrees)
        lignes.append(f"5) Après ce pas : a = {a2:+.6f}, nouvelle perte = {(a2 - cible) ** 2:.6f} "
                      f"({'en baisse ✔' if (a2 - cible) ** 2 < perte else 'pas de baisse : taux trop grand ?'})")
        return perte, lignes


def demonstration_et_logique(activation: str = "sigmoide", epoques: int = 1000, taux: float = 0.3) -> tuple[Neurone, list[str]]:
    """Un seul neurone apprend la porte logique ET (vrai seulement si les deux entrées valent 1)."""
    import random
    random.seed(0)
    n = Neurone([random.uniform(-1, 1), random.uniform(-1, 1)], 0.0, activation)
    exemples = [([0.0, 0.0], 0.0), ([0.0, 1.0], 0.0), ([1.0, 0.0], 0.0), ([1.0, 1.0], 1.0)]
    journal = []
    for ep in range(epoques):
        total = 0.0
        for x, y in exemples:
            perte, _ = n.apprendre(x, y, taux)
            total += perte
        if ep in (0, 9, 99, epoques - 1) or (ep + 1) % max(1, epoques // 4) == 0:
            journal.append(f"époque {ep + 1:5d} : perte moyenne = {total / 4:.5f}")
    for x, y in exemples:
        _, a, _ = n.calculer(x)
        journal.append(f"ET({int(x[0])}, {int(x[1])}) = {y:.0f}   neurone → {a:.3f}  {'✔' if round(a) == y else '✘'}")
    return n, journal


def sigmoide_python(z: float) -> float:
    """La sigmoïde écrite « à la main » pour montrer qu'il n'y a pas de magie."""
    return 1.0 / (1.0 + math.exp(-z)) if z > -700 else 0.0
