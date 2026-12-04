"""
Qu'est-ce qu'une TÂCHE ? Le BUT concret pour lequel on fabrique le réseau.

Une tâche sait :
1. ``preparer(interactif)`` : poser ses questions (ex. l'expression mathématique) ;
2. ``generer_donnees(n, graine)`` : fabriquer (ou charger) le tableau de données ;
3. ``demontrer(modele, donnees, partition)`` : montrer le RÉSULTAT final de façon
   concrète (l'IA joue, classe des annonces, lit une page…) et renvoyer des chiffres ;
4. ``utiliser(modele)`` : mode interactif après rechargement d'un modèle exporté ;
5. ``conseils_extension()`` : ce qu'une IA devrait faire pour passer à une
   architecture géante pour CE type de problème (inclus dans l'export).

Pour ajouter ton propre objectif : crée une classe qui hérite de ``Tache``,
implémente ces méthodes, puis ajoute-la dans ``taches/__init__.py``.
"""
from __future__ import annotations

import numpy as np

from ..console import saisie
from ..console.graphiques import nuage_points_pred, tracer_courbes
from ..console.style import c, info
from ..console.tableau import tableau
from ..donnees.jeu_de_donnees import JeuDeDonnees, Partition
from ..reseau import metriques as M


class Tache:
    id = "base"
    nom = "Tâche"
    objectif = ""
    description = ""
    nb_exemples_defaut = 2000

    def __init__(self):
        self.parametres: dict = {}

    # -- cycle de vie ----------------------------------------------------
    def preparer(self, interactif: bool) -> None:
        """Questions spécifiques posées avant de générer les données."""

    def configurer(self, parametres: dict) -> None:
        """Restaure les paramètres (après rechargement d'un modèle exporté)."""
        self.parametres = dict(parametres or {})

    def generer_donnees(self, n: int, graine: int) -> JeuDeDonnees:
        raise NotImplementedError

    def demontrer(self, modele, donnees: JeuDeDonnees, partition: Partition, interactif: bool) -> dict:
        return demonstration_generique(modele, donnees, partition)

    def utiliser(self, modele) -> None:
        utilisation_generique(modele)

    def conseils_extension(self) -> list[str]:
        return []


def demonstration_generique(modele, donnees: JeuDeDonnees, partition: Partition, n_lignes: int = 12) -> dict:
    """Métriques sur le jeu de TEST + tableau de quelques prédictions."""
    X_test = donnees.X[partition.indices_test]
    y_test = donnees.y[partition.indices_test]
    pred = modele.predire(X_test)
    resultat: dict = {}
    if donnees.type_tache == "classification":
        k = len(donnees.classes)
        resultat = {"exactitude": M.exactitude(y_test, pred), "f1_macro": M.f1_macro(y_test, pred, k)}
        print(info(f"Exactitude sur le test : {resultat['exactitude'] * 100:.2f} %   F1 macro : {resultat['f1_macro']:.4f}"))
        mc = M.matrice_confusion(y_test, pred, k)
        if k <= 12:
            lignes = [[c(donnees.classes[i], "gras")] + [c(str(v), "vert_vif" if i == j and v else "rouge" if v else "gris")
                                                         for j, v in enumerate(mc[i])] for i in range(k)]
            print(tableau(["vrai \\ prédit"] + list(donnees.classes), lignes, "<" + ">" * k, titre="Matrice de confusion"))
        resultat["matrice_confusion"] = mc.tolist()
    else:
        resultat = {"r2": M.r2(y_test, pred), "mae": M.mae(y_test, pred), "rmse": M.rmse(y_test, pred)}
        print(info(f"R² test : {resultat['r2']:+.4f}   MAE : {resultat['mae']:.4g}   RMSE : {resultat['rmse']:.4g}"))
        print(nuage_points_pred(y_test, pred, donnees.nom_sortie))
        if donnees.nb_entrees == 1 and donnees.nom != "maths":
            # Une seule entrée : on peut dessiner la courbe apprise par-dessus les données.
            xs = np.linspace(donnees.X[:, 0].min(), donnees.X[:, 0].max(), 300)
            print(tracer_courbes([(donnees.X[:, 0], donnees.y, "jaune_vif", "données", "points"),
                                  (xs, modele.predire(xs[:, None]), "cyan_vif", "courbe apprise par le réseau")],
                                 largeur=80, hauteur=16, titre=f"{donnees.nom_sortie} en fonction de {donnees.noms_entrees[0]}"))
    lignes = []
    for i in range(min(n_lignes, len(X_test))):
        entrees = ", ".join(f"{v:.3g}" for v in X_test[i][:5]) + (" …" if X_test.shape[1] > 5 else "")
        if donnees.type_tache == "classification":
            ok = pred[i] == y_test[i]
            lignes.append([entrees, donnees.classes[y_test[i]], donnees.classes[pred[i]], c("✔", "vert_vif") if ok else c("✘", "rouge")])
        else:
            lignes.append([entrees, f"{y_test[i]:.4g}", f"{pred[i]:.4g}", f"{pred[i] - y_test[i]:+.3g}"])
    entetes = ["Entrées (aperçu)", "Vrai", "Prédit", "OK" if donnees.type_tache == "classification" else "Erreur"]
    print(tableau(entetes, lignes, "<>>>", titre="Exemples du jeu de test (jamais vus pendant l'apprentissage)"))
    return resultat


def utilisation_generique(modele) -> None:
    """Saisie libre de valeurs d'entrée -> prédiction."""
    print(info("Entrées attendues : " + ", ".join(modele.noms_entrees[:30]) + (" …" if len(modele.noms_entrees) > 30 else "")))
    while True:
        txt = saisie.texte(f"Tape {len(modele.noms_entrees)} valeurs séparées par des virgules (vide = quitter)", "")
        if not txt:
            return
        try:
            valeurs = np.array([float(v.replace(" ", "")) for v in txt.replace(";", ",").split(",")])
            if valeurs.size != len(modele.noms_entrees):
                raise ValueError
        except ValueError:
            print(c("  Il faut exactement le bon nombre de valeurs numériques.", "rouge"))
            continue
        pred = modele.predire(valeurs[None, :])[0]
        if modele.type_tache == "classification":
            proba = modele.probabilites(valeurs[None, :])[0]
            print(c(f"  → classe prédite : {modele.classes[pred]} (confiance {proba[pred] * 100:.1f} %)", "vert_vif"))
        else:
            print(c(f"  → {modele.nom_sortie} prédit : {pred:.6g}", "vert_vif"))
