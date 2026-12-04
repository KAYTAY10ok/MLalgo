"""
TÂCHES « MES DONNÉES » : utiliser ton propre tableau.

* **CSV** : n'importe quel fichier tableur exporté en CSV (Excel, LibreOffice,
  Google Sheets…). La dernière colonne est la cible par défaut. Les colonnes de
  texte sont automatiquement transformées en nombres (encodage one-hot).
* **Saisie manuelle** : tu tapes ton tableau directement dans la console
  (une ligne par exemple, valeurs séparées par des virgules), ou tu pars d'un
  tableau d'exemple. Il est sauvegardé dans ``mes_donnees.csv``.

Le programme détecte seul s'il s'agit d'une classification (peu de valeurs
entières ou du texte dans la cible) ou d'une régression (nombres continus).
"""
from __future__ import annotations

import os

import numpy as np

from ..console import saisie
from ..console.style import alerte, c, info, succes
from ..console.tableau import tableau
from ..donnees.jeu_de_donnees import JeuDeDonnees, charger_csv, lire_tableau_texte
from .base import Tache

TABLEAU_EXEMPLE = """temperature,soleil_heures,weekend,ventes_glaces
""" + "\n".join(
    f"{t:.1f},{s:.1f},{w},{max(0.0, 12 * t - 0.18 * t * t + 9 * s + 40 * w - 60 + e):.0f}"
    for t, s, w, e in zip(np.random.default_rng(3).uniform(5, 38, 80), np.random.default_rng(4).uniform(0, 12, 80),
                          np.random.default_rng(5).integers(0, 2, 80), np.random.default_rng(6).normal(0, 12, 80)))


def _sous_echantillon(jeu: JeuDeDonnees, n: int | None, graine: int) -> JeuDeDonnees:
    if n and jeu.nb_exemples > n:
        idx = np.random.default_rng(graine).choice(jeu.nb_exemples, n, replace=False)
        jeu.X, jeu.y = jeu.X[idx], jeu.y[idx]
        jeu.description += f" Sous-échantillon de {n} lignes."
    return jeu


class TacheCSV(Tache):
    id = "csv"
    nom = "Mes données CSV"
    objectif = "Apprendre à prédire la colonne cible d'un fichier CSV fourni par l'utilisateur."
    description = "Ton propre tableau : chaque ligne un exemple, chaque colonne une caractéristique."
    nb_exemples_defaut = 0  # 0 = toutes les lignes

    def preparer(self, interactif: bool) -> None:
        if interactif and not self.parametres.get("fixe"):
            while True:
                chemin = saisie.texte("Chemin du fichier CSV", self.parametres.get("chemin", "donnees.csv"))
                if os.path.exists(chemin):
                    break
                print(alerte("Fichier introuvable."))
            self.parametres["chemin"] = chemin
            with open(chemin, encoding="utf-8-sig") as f:
                entete = f.readline().strip()
            print(info(f"Première ligne : {entete[:150]}"))
            self.parametres["cible"] = saisie.texte("Colonne à prédire (nom ou numéro, -1 = dernière)", "-1")
            self.parametres["type"] = saisie.choisir("Type de problème", [("auto", "Détection automatique"),
                                                                          ("classification", "Classification (catégories)"),
                                                                          ("regression", "Régression (nombre continu)")], "auto")
        if "chemin" not in self.parametres:
            raise ValueError("Aucun fichier CSV indiqué (option --csv).")

    def generer_donnees(self, n: int, graine: int) -> JeuDeDonnees:
        p = self.parametres
        type_force = None if p.get("type", "auto") == "auto" else p["type"]
        jeu = charger_csv(p["chemin"], p.get("cible", "-1"), type_force)
        return _sous_echantillon(jeu, n, graine)

    def conseils_extension(self) -> list[str]:
        return ["Rassembler beaucoup plus de lignes (idéalement au moins 10 fois plus que de paramètres du réseau).",
                "Vérifier l'absence de fuite d'information (une colonne qui contient déjà la réponse).",
                "Comparer avec des arbres de décision boostés, très forts sur les données tabulaires."]


class TacheTableau(Tache):
    id = "tableau"
    nom = "Saisir un tableau de données à la main"
    objectif = "Apprendre la relation entre les colonnes d'un tableau saisi dans la console."
    description = "Tape ton tableau ligne par ligne, ou pars de l'exemple (ventes de glaces selon la météo)."
    nb_exemples_defaut = 0

    def preparer(self, interactif: bool) -> None:
        if not interactif:
            self.parametres.setdefault("contenu", TABLEAU_EXEMPLE)
            return
        choix = saisie.choisir("Quel tableau ?", [("exemple", "Tableau d'exemple : ventes de glaces selon la météo"),
                                                  ("saisir", "Je tape mon propre tableau")], "exemple")
        if choix == "exemple":
            self.parametres["contenu"] = TABLEAU_EXEMPLE
            return
        print(info("Première ligne = noms des colonnes (la DERNIÈRE colonne est celle à prédire)."))
        print(info("Puis une ligne par exemple, valeurs séparées par des virgules. Ligne vide pour terminer."))
        print(c("  exemple :  surface,pieces,prix\n             45,2,180000\n             80,4,310000", "gris"))
        lignes = []
        while True:
            l = saisie.texte(f"ligne {len(lignes) + 1}", "")
            if not l:
                break
            lignes.append(l)
        if len(lignes) < 6:
            print(alerte("Il faut au moins un en-tête et 5 lignes : on utilise le tableau d'exemple."))
            self.parametres["contenu"] = TABLEAU_EXEMPLE
            return
        self.parametres["contenu"] = "\n".join(lignes)
        with open("mes_donnees.csv", "w", encoding="utf-8") as f:
            f.write(self.parametres["contenu"] + "\n")
        print(succes("Tableau sauvegardé dans mes_donnees.csv (réutilisable avec le menu CSV)."))

    def generer_donnees(self, n: int, graine: int) -> JeuDeDonnees:
        jeu = lire_tableau_texte(self.parametres.get("contenu", TABLEAU_EXEMPLE), -1, nom="tableau saisi")
        lignes = [[f"{v:g}" for v in jeu.X[i]] + [f"{jeu.y[i]:g}" if jeu.type_tache == "regression" else jeu.classes[jeu.y[i]]]
                  for i in range(min(8, jeu.nb_exemples))]
        print(tableau(jeu.noms_entrees + [jeu.nom_sortie], lignes, ">" * (jeu.nb_entrees + 1),
                      titre=f"Ton tableau ({jeu.nb_exemples} lignes, aperçu)"))
        return _sous_echantillon(jeu, n, graine)
