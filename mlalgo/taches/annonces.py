"""
TÂCHE « ANNONCES » : repérer les meilleures affaires (rapport qualité / prix).

Chaque annonce d'objet d'occasion est décrite par 11 colonnes (prix, prix du
neuf, état, âge, note du vendeur…). Le réseau apprend à prédire un
**score d'affaire** de 0 à 100, puis on classe les annonces.

D'OÙ VIENNENT LES DONNÉES ?
---------------------------
Sans connexion à un vrai site, on SIMULE un marché réaliste : une formule
cachée (inconnue du réseau) combine la qualité perçue et le prix, avec du bruit
(les acheteurs ne sont pas parfaitement rationnels). Le réseau ne voit que les
colonnes et le score : il doit redécouvrir la formule tout seul.

Pour tes vraies annonces : exporte-les en CSV avec les mêmes colonnes et une
colonne ``score_affaire`` (ta propre note sur quelques dizaines d'annonces),
puis utilise le menu « Mes données CSV ». Ou bien, après l'entraînement,
charge un CSV d'annonces SANS score : le modèle les classera.
"""
from __future__ import annotations

import numpy as np

from ..console import saisie
from ..console.style import c, info, sous_titre
from ..console.tableau import tableau
from ..donnees.jeu_de_donnees import JeuDeDonnees
from ..reseau import metriques as M
from .base import Tache

COLONNES = ["prix", "prix_neuf", "etat", "age_mois", "note_vendeur", "nb_avis_vendeur", "nb_photos",
            "longueur_description", "garantie_mois", "distance_km", "livraison"]
DESCRIPTIONS = {
    "prix": "prix demandé (€)", "prix_neuf": "prix de l'objet neuf (€)", "etat": "état de 1 (abîmé) à 5 (comme neuf)",
    "age_mois": "âge de l'objet (mois)", "note_vendeur": "note du vendeur sur 5", "nb_avis_vendeur": "nombre d'avis du vendeur",
    "nb_photos": "nombre de photos", "longueur_description": "longueur de la description (caractères)",
    "garantie_mois": "garantie restante (mois)", "distance_km": "distance jusqu'au vendeur (km)",
    "livraison": "livraison possible (1) ou non (0)",
}


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def generer_annonces(n: int, rng: np.random.Generator) -> np.ndarray:
    prix_neuf = np.exp(rng.uniform(np.log(30), np.log(3000), n))
    etat = rng.integers(1, 6, n).astype(float)
    age = rng.gamma(2.0, 14.0, n)
    note = np.clip(rng.normal(4.1, 0.7, n), 1, 5)
    avis = rng.poisson(rng.choice([2, 15, 80], n)).astype(float)
    photos = rng.integers(0, 13, n).astype(float)
    desc = rng.gamma(2.0, 120.0, n)
    garantie = np.where(rng.random(n) < 0.3, rng.integers(1, 25, n), 0).astype(float)
    distance = rng.gamma(1.5, 40.0, n)
    livraison = (rng.random(n) < 0.55).astype(float)
    # Le prix demandé suit vaguement la valeur réelle, avec beaucoup de dispersion (bonnes et mauvaises affaires).
    valeur = prix_neuf * (0.25 + 0.12 * etat) * np.exp(-age / 90)
    prix = valeur * np.exp(rng.normal(0.0, 0.45, n))
    return np.column_stack([prix, prix_neuf, etat, age, note, avis, photos, desc, garantie, distance, livraison])


def score_cache(X: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """La « vraie » formule du marché (le réseau ne la voit jamais)."""
    prix, prix_neuf, etat, age, note, avis, photos, desc, garantie, distance, livraison = X.T
    confiance = _sig((note - 3.6) * 2.5) * (1 - np.exp(-avis / 12))
    qualite = (0.38 * (etat - 1) / 4 + 0.14 * np.exp(-age / 30) + 0.22 * confiance
               + 0.09 * np.minimum(photos, 8) / 8 + 0.07 * np.tanh(desc / 250) + 0.10 * np.minimum(garantie, 24) / 24)
    valeur_percue = prix_neuf * (0.2 + 0.7 * qualite)
    rapport = np.log(valeur_percue / prix)
    penalite_distance = 0.6 * (1 - livraison) * np.tanh(distance / 120)
    score = 100 * _sig(1.8 * rapport + 2.2 * (qualite - 0.45) - penalite_distance)
    if rng is not None:
        score = score + rng.normal(0, 2.5, len(score))
    return np.clip(score, 0, 100)


class TacheAnnonces(Tache):
    id = "annonces"
    nom = "Annonces — meilleures affaires qualité/prix"
    objectif = "Prédire un score d'affaire (0-100) pour classer des annonces d'occasion selon leur rapport qualité/prix."
    description = "11 colonnes par annonce (prix, prix du neuf, état, âge, vendeur, photos, garantie, distance…)."
    nb_exemples_defaut = 6000

    def generer_donnees(self, n: int, graine: int) -> JeuDeDonnees:
        rng = np.random.default_rng(graine)
        X = generer_annonces(n, rng)
        y = score_cache(X, rng)
        return JeuDeDonnees("annonces", X, y, "regression", list(COLONNES), "score_affaire",
                            description=f"{n} annonces simulées ; score d'affaire moyen {y.mean():.1f}/100.")

    def demontrer(self, modele, donnees, partition, interactif: bool) -> dict:
        from .base import demonstration_generique
        resultat = demonstration_generique(modele, donnees, partition, n_lignes=6)
        print(sous_titre("Classement de 40 nouvelles annonces par le réseau"))
        rng = np.random.default_rng(2024)
        X = generer_annonces(40, rng)
        vrai = score_cache(X)
        pred = modele.predire(X)
        ordre = np.argsort(-pred)
        lignes = []
        for rang, i in enumerate(ordre[:12], 1):
            a = X[i]
            lignes.append([rang, f"{a[0]:.0f} €", f"{a[1]:.0f} €", f"{int(a[2])}/5", f"{a[3]:.0f}", f"{a[4]:.1f} ({int(a[5])})",
                           int(a[6]), int(a[8]), "oui" if a[10] else f"non ({a[9]:.0f} km)",
                           c(f"{pred[i]:.1f}", "vert_vif"), f"{vrai[i]:.1f}"])
        print(tableau(["Rang", "Prix", "Neuf", "État", "Âge (mois)", "Vendeur", "Photos", "Garantie", "Livraison",
                       "Score IA", "Score réel"], lignes, ">>>>>>>>>>>", titre="Top 12 des meilleures affaires selon l'IA"))
        rho = M.spearman(vrai, pred)
        top_vrai = set(np.argsort(-vrai)[:10])
        top_pred = set(ordre[:10])
        print(info(f"Corrélation de classement (Spearman) : {rho:+.3f}   |   "
                   f"{len(top_vrai & top_pred)}/10 des vraies meilleures affaires sont dans le top 10 de l'IA"))
        resultat.update({"spearman_classement": rho, "top10_communs": len(top_vrai & top_pred)})
        if interactif and saisie.oui_non("Évaluer une annonce à toi ?", False):
            self.utiliser(modele)
        return resultat

    def utiliser(self, modele) -> None:
        print(info("Décris une annonce (Entrée = valeur par défaut)."))
        defauts = [250, 600, 4, 18, 4.5, 30, 6, 300, 0, 25, 1]
        while True:
            valeurs = []
            for nom, d in zip(COLONNES, defauts):
                valeurs.append(saisie.nombre(f"  {DESCRIPTIONS[nom]}", d, entier=False))
            score = modele.predire(np.array(valeurs)[None, :])[0]
            verdict = "excellente affaire" if score > 75 else "bonne affaire" if score > 55 else "prix correct" if score > 40 else "à éviter"
            print(c(f"  → Score d'affaire prédit : {score:.1f}/100 ({verdict})", "vert_vif", "gras"))
            if not saisie.oui_non("Une autre annonce ?", False):
                return

    def conseils_extension(self) -> list[str]:
        return [
            "Collecter de vraies annonces (API ou export CSV) et de vrais signaux (vendu en combien de temps, "
            "prix final) comme cible à la place du score simulé.",
            "Ajouter le texte de l'annonce via un encodeur de phrases (Transformer) et les photos via un CNN, "
            "concaténés aux colonnes numériques (modèle multimodal).",
            "Comparer avec des arbres de décision boostés (XGBoost/LightGBM), souvent excellents sur les tableaux.",
            "Apprendre à classer directement (perte de classement par paires, « learning to rank »).",
        ]
