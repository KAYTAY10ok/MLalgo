"""
PLAN D'EXTENSION : comment passer de ce petit réseau à une architecture géante.

Pendant la construction progressive, on a mesuré la perte de validation pour
des réseaux de tailles croissantes. On ajuste une LOI D'ÉCHELLE (scaling law) :

    perte ≈ a · (nombre_de_paramètres)^(-α)

(en échelle log-log, c'est une droite : log(perte) = log(a) - α·log(P)).
Les grands modèles de langage suivent ce type de loi (Kaplan et al. 2020 ;
Hoffmann et al. 2022). L'exposant α observé ici sur une petite plage est une
ESTIMATION GROSSIÈRE, utile pour orienter une IA, pas une garantie.

On propose ensuite des architectures ×10, ×100, ×1 000 et ×1 000 000 de
paramètres, en grandissant à la fois en largeur et en profondeur
(P ∝ profondeur × largeur² pour un perceptron multicouche).
"""
from __future__ import annotations

import math

import numpy as np


def ajuster_loi_echelle(journal: list[dict]) -> dict | None:
    points = [(e["nb_parametres"], e["perte_val"]) for e in journal
              if e["accepte"] and math.isfinite(e["perte_val"]) and e["perte_val"] > 0]
    P = np.array([p for p, _ in points], dtype=float)
    L = np.array([l for _, l in points], dtype=float)
    if len(np.unique(P)) < 2:
        return None
    pente, ordonnee = np.polyfit(np.log(P), np.log(L), 1)
    return {"alpha": float(-pente), "a": float(np.exp(ordonnee)), "nb_points": int(len(P)),
            "formule": f"perte ≈ {np.exp(ordonnee):.4g} × P^(-{-pente:.3f})"}


def nb_parametres_mlp(tailles: list[int]) -> int:
    """Nombre de paramètres d'un perceptron : pour chaque couche, entrées × sorties poids + sorties biais."""
    return sum(a * b + b for a, b in zip(tailles[:-1], tailles[1:]))


def _largeur_pour_cible(n_entrees: int, n_sorties: int, profondeur: int, cible: float) -> tuple[int, list[int], int]:
    """Choisit la largeur des couches cachées dont le nombre de paramètres est le plus proche de ``cible``.

    P ≈ profondeur × largeur² n'est qu'une approximation (elle ignore les couches d'entrée et de
    sortie, qui comptent beaucoup dans un petit réseau). On part de cette estimation, puis on
    compare le VRAI nombre de paramètres de quelques largeurs voisines. Au-delà de 64 neurones,
    on ne garde que des multiples de 64 : les GPU calculent plus vite ces tailles.
    """
    estimation = max(1.0, math.sqrt(cible / profondeur))
    if estimation < 64:
        candidates = range(max(1, int(estimation * 0.5)), int(estimation * 2) + 2)
    else:
        centre = int(round(estimation / 64))
        candidates = [64 * k for k in range(max(1, centre - 2), centre + 3)]
    meilleur = None
    for largeur in candidates:
        tailles = [n_entrees] + [largeur] * profondeur + [n_sorties]
        p = nb_parametres_mlp(tailles)
        ecart = abs(math.log(p / cible))  # écart relatif : ×2 trop grand compte autant que ×2 trop petit
        if meilleur is None or ecart < meilleur[0]:
            meilleur = (ecart, largeur, tailles, p)
    return meilleur[1], meilleur[2], meilleur[3]


def plan_extension(reseau, journal: list[dict], nb_exemples: int, activation: str, hyper: dict,
                   conseils_tache: list[str]) -> dict:
    loi = ajuster_loi_echelle(journal)
    P0 = reseau.nb_parametres
    cachees = reseau.tailles[1:-1] or [1]
    profondeur0 = len(cachees)
    largeur0 = max(cachees)
    niveaux = []
    for nom, facteur in (("×10", 10), ("×100", 100), ("×1 000", 1000), ("géant ×1 000 000", 1_000_000)):
        # On répartit la croissance entre profondeur (× f^(1/3)) et largeur, sachant que
        # P ≈ profondeur × largeur² pour un perceptron multicouche.
        cible = P0 * facteur
        profondeur = max(profondeur0, int(round(profondeur0 * facteur ** (1 / 3))))
        largeur, tailles, nb_params = _largeur_pour_cible(reseau.tailles[0], reseau.tailles[-1], profondeur, cible)
        prediction = loi["a"] * nb_params ** (-loi["alpha"]) if loi and loi["alpha"] > 0 else None
        niveaux.append({
            "nom": nom, "tailles": tailles, "nb_parametres": nb_params,
            "perte_val_extrapolee": prediction,
            "exemples_conseilles": int(10 * nb_params),
            "taux_apprentissage_conseille": float(hyper.get("taux", 1e-3) * math.sqrt(largeur0 / largeur)),
            "connexions_residuelles": profondeur > 6,
            "normalisation": "LayerNorm" if profondeur > 6 else "aucune",
            "memoire_poids_float32": nb_params * 4,
        })
    return {
        "loi_echelle_observee": loi,
        "base": {"tailles": reseau.tailles, "nb_parametres": P0, "activation": activation, "nb_exemples": nb_exemples},
        "niveaux": niveaux,
        "principes": [
            f"Garder l'activation « {activation} » (gagnante du banc d'essai) et l'optimiseur « {hyper.get('optimiseur')} ».",
            "Réduire le taux d'apprentissage quand la largeur augmente (≈ 1/√largeur) et utiliser un échauffement (warm-up).",
            "Au-delà de ~6 couches : connexions résiduelles (x + f(x)) et normalisation de couche pour que le gradient circule.",
            "Données : viser au moins 10 exemples par paramètre ; sinon augmenter la régularisation (L2, dropout) "
            "ou générer/augmenter les données.",
            "Initialiser le grand réseau par croissance fonctionnelle à partir de ces poids (Net2Net) plutôt qu'au hasard.",
            "Entraîner en précision mixte sur GPU, par lots plus grands, avec sauvegardes régulières.",
            "Toujours garder un jeu de test jamais vu pour vérifier que la taille apporte vraiment quelque chose.",
        ],
        "conseils_specifiques_tache": conseils_tache,
    }
