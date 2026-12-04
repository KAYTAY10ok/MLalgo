"""
TÂCHE « SAUTEUR » : apprendre à jouer à un jeu de saut d'obstacles.

Un petit jeu original de type « runner » : un carré avance tout seul vers la
droite ; la seule action possible est SAUTER. Il faut éviter :

    ▲  les pics au sol            (mortels au niveau du sol)
    █  les piliers                (hauts de 2 cases : il faut passer par le haut du saut)
    ▼  les pics suspendus         (mortels en hauteur : interdit de sauter dessous)

LE MONDE
--------
Le niveau est une grille ``mortel[colonne, rangée]`` (rangée 0 = sol, 6 rangées).
Le joueur avance d'une colonne par tick. Un saut suit une trajectoire
parabolique fixe (vitesse initiale 1,5 ; gravité 0,5 par tick) :

    décalage :  +1 +2 +3 +4 +5 +6 +7
    rangée   :   1  2  3  3  2  1  0  (atterrissage)

COMMENT L'IA APPREND-ELLE À JOUER ?
-----------------------------------
1. **Un professeur parfait** calcule, par programmation dynamique (en partant de
   la fin du niveau), depuis quelles colonnes un saut permet de finir le niveau.
   Il saute AU MILIEU de la fenêtre de saut possible (marge d'erreur maximale).
2. On enregistre des milliers de situations de jeu : ce que « voit » le joueur
   (les 14 colonnes devant lui) et la décision du professeur (sauter/attendre).
   Pour que l'IA sache aussi se rattraper, on joue en partie au hasard et le
   professeur corrige chaque situation (principe de DAgger, Ross et al. 2011).
3. Le réseau apprend à imiter le professeur (« apprentissage par imitation »).
4. On le fait jouer SEUL sur des niveaux qu'il n'a jamais vus.

LA VISION DU RÉSEAU (42 entrées)
--------------------------------
Pour chacune des 14 colonnes devant le joueur, 3 cases valant 0 ou 1 :
danger au sol, danger à mi-hauteur (pilier), danger en hauteur (pic suspendu).
"""
from __future__ import annotations

import sys
import time

import numpy as np

from ..console import saisie
from ..console.style import Etat, c, info, sous_titre, succes
from ..console.tableau import tableau
from ..donnees.jeu_de_donnees import JeuDeDonnees
from .base import Tache

HAUTEUR = 6
ARC = (1, 2, 3, 3, 2, 1, 0)       # rangée occupée aux décalages +1 … +7 après un saut
VISION = 14                       # colonnes visibles devant le joueur
DEPART = 2
LONGUEUR = 220


class Niveau:
    """Un niveau du jeu + les tables du professeur parfait."""

    def __init__(self, mortel: np.ndarray, types: np.ndarray):
        self.mortel = mortel          # bool (colonnes, rangées)
        self.types = types            # 0 vide, 1 pic, 2 pilier, 3 pic suspendu (pour l'affichage)
        self.fin = mortel.shape[0] - VISION - 8
        self._programmation_dynamique()

    def danger(self, col: int, rangee: int) -> bool:
        return 0 <= col < self.mortel.shape[0] and bool(self.mortel[col, rangee])

    def _programmation_dynamique(self) -> None:
        """G[c] : depuis le sol en colonne c, peut-on finir ? J[c] : sauter en c permet-il de finir ?"""
        n = self.mortel.shape[0]
        self.G = np.zeros(n + 10, dtype=bool)
        self.J = np.zeros(n + 10, dtype=bool)
        self.G[self.fin:] = True
        for col in range(self.fin - 1, -1, -1):
            saut_ok = all(not self.danger(col + k, ARC[k - 1]) for k in range(1, 8)) and self.G[col + 7]
            attente_ok = not self.danger(col + 1, 0) and self.G[col + 1]
            self.J[col] = saut_ok
            self.G[col] = saut_ok or attente_ok

    def decision_professeur(self, col: int) -> int:
        """1 = sauter, 0 = attendre. Saute au milieu de la fenêtre de saut utile."""
        b = col
        while b < self.fin and not self.danger(b + 1, 0):
            b += 1                      # b = dernière colonne de sol sûr avant le prochain danger au sol
        if b >= self.fin:
            return 0                    # plus aucun danger au sol : on ne saute pas
        e = b
        while e >= col and not self.J[e]:
            e -= 1                      # e = dernier moment où un saut fonctionne
        if e < col:
            return 0                    # aucun saut ne sauve d'ici au danger : la partie est perdue
        a = e
        while a - 1 >= 0 and self.J[a - 1] and not self.danger(a - 1, 0):
            a -= 1                      # a = début de la fenêtre de saut (peut être derrière nous)
        milieu = (a + e) // 2
        return int(col >= milieu and self.J[col])

    def vision(self, col: int) -> np.ndarray:
        """Les 42 valeurs vues par le réseau depuis la colonne ``col``."""
        bloc = np.zeros((VISION, 3))
        for k in range(1, VISION + 1):
            cc = col + k
            if cc < self.mortel.shape[0]:
                bloc[k - 1, 0] = self.mortel[cc, 0]
                bloc[k - 1, 1] = self.mortel[cc, 1]
                bloc[k - 1, 2] = self.mortel[cc, 2:].any()
        return bloc.ravel()


def generer_niveau(rng: np.random.Generator, longueur: int = LONGUEUR, difficulte: float = 1.0) -> Niveau:
    """Crée un niveau aléatoire GARANTI faisable (vérifié par le professeur)."""
    for _ in range(200):
        n = longueur + VISION + 10
        mortel = np.zeros((n, HAUTEUR), dtype=bool)
        types = np.zeros((n, HAUTEUR), dtype=int)
        col = DEPART + 12
        while col < longueur - 10:
            tirage = rng.random()
            if tirage < 0.45:                                   # pic(s) au sol
                l = int(rng.integers(1, 4))
                mortel[col:col + l, 0] = True
                types[col:col + l, 0] = 1
            elif tirage < 0.70:                                 # pilier
                l = int(rng.integers(1, 3))
                mortel[col:col + l, 0:2] = True
                types[col:col + l, 0:2] = 2
            elif tirage < 0.80:                                 # pic suspendu
                l = int(rng.integers(2, 6))
                mortel[col:col + l, 2:] = True
                types[col:col + l, 2:] = 3
            elif tirage < 0.90:                                 # combinaison pics puis pilier : saut au pixel près
                l = int(rng.integers(2, 4))
                mortel[col:col + l, 0] = True
                types[col:col + l, 0] = 1
                d = l + int(rng.integers(1, 4))
                mortel[col + d, 0:2] = True
                types[col + d, 0:2] = 2
                col += d + 1
            else:                                               # combinaison pic puis pic suspendu
                mortel[col, 0] = True
                types[col, 0] = 1
                d = int(rng.integers(6, 9))
                mortel[col + d:col + d + 3, 2:] = True
                types[col + d:col + d + 3, 2:] = 3
                col += d + 3
            col += int(rng.integers(max(3, int(5 / difficulte)), int(13 / difficulte) + 1))
        niveau = Niveau(mortel, types)
        if niveau.G[DEPART]:
            return niveau
    raise RuntimeError("Impossible de générer un niveau faisable.")


def jouer(niveau: Niveau, politique, epsilon: float = 0.0, rng=None, enregistrer: bool = False):
    """Fait jouer ``politique(col) -> 0/1`` sur un niveau.

    Renvoie (colonne_atteinte, gagne, trajectoire, situations) où ``situations`` est la
    liste des colonnes où une décision a été prise au sol.
    """
    col, saut = DEPART, 0
    trajectoire, situations = [(col, 0)], []
    while col < niveau.fin:
        if saut == 0:
            if enregistrer:
                situations.append(col)
            action = politique(col)
            if epsilon and rng is not None and rng.random() < epsilon:
                # Exploration : action au hasard, mais seulement si elle reste survivable
                # (on veut des situations variées, pas des parties perdues d'avance).
                alternative = 1 - action
                ok = niveau.J[col] if alternative == 1 else (not niveau.danger(col + 1, 0) and niveau.G[col + 1])
                if ok:
                    action = alternative
            if action == 1:
                saut = 1
        rangee = ARC[saut - 1] if saut else 0
        col += 1
        trajectoire.append((col, rangee))
        if niveau.danger(col, rangee):
            return col, False, trajectoire, situations
        if saut:
            saut = saut + 1 if saut < 7 else 0
    return col, True, trajectoire, situations


def dessiner(niveau: Niveau, trajectoire, debut: int, largeur: int, joueur: tuple | None = None) -> list[str]:
    """Image du niveau (colonnes ``debut`` à ``debut+largeur``) avec la trajectoire."""
    u = Etat.unicode
    symboles = {1: c("▲" if u else "^", "rouge_vif"), 2: c("█" if u else "#", "magenta_vif"), 3: c("▼" if u else "v", "rouge")}
    passage = {(x, r) for x, r in trajectoire}
    lignes = []
    for r in range(HAUTEUR - 1, -1, -1):
        morceaux = []
        for x in range(debut, debut + largeur):
            t = niveau.types[x, r] if x < niveau.types.shape[0] else 0
            if joueur and (x, r) == joueur:
                morceaux.append(c("■" if u else "@", "jaune_vif", "gras"))
            elif t:
                morceaux.append(symboles[t])
            elif (x, r) in passage:
                morceaux.append(c("·" if u else ".", "cyan_vif"))
            else:
                morceaux.append(" ")
        lignes.append("".join(morceaux))
    lignes.append(c(("▔" if u else "=") * largeur, "vert"))
    return lignes


class TacheSauteur(Tache):
    id = "sauteur"
    nom = "Sauteur — jeu de saut d'obstacles"
    objectif = "Savoir jouer seul à un jeu de saut d'obstacles (finir des niveaux jamais vus)."
    description = ("Le réseau voit les 14 colonnes devant lui (42 cases) et décide à chaque instant au sol : "
                   "sauter ou attendre. Il apprend en imitant un professeur parfait calculé par programmation dynamique.")
    nb_exemples_defaut = 15000

    def generer_donnees(self, n: int, graine: int) -> JeuDeDonnees:
        rng = np.random.default_rng(graine)
        X, y = [], []
        nb_niveaux = 0
        while len(y) < n:
            niveau = generer_niveau(rng)
            nb_niveaux += 1
            for eps in (0.0, 0.2, 0.35):
                _, _, _, situations = jouer(niveau, niveau.decision_professeur, eps, rng, enregistrer=True)
                for col in situations:
                    if niveau.G[col]:   # seules les situations encore gagnables ont une bonne réponse
                        X.append(niveau.vision(col))
                        y.append(niveau.decision_professeur(col))
        X, y = np.array(X[:n]), np.array(y[:n])
        noms = [f"c+{k}:{z}" for k in range(1, VISION + 1) for z in ("sol", "mi", "haut")]
        return JeuDeDonnees("sauteur", X, y, "classification", noms, "action", ["attendre", "sauter"],
                            description=f"{len(y)} situations de jeu tirées de {nb_niveaux} niveaux "
                                        f"({y.mean() * 100:.1f} % de « sauter »).")

    def _politique_reseau(self, modele, niveau):
        cache = {}

        def politique(col):
            if col not in cache:
                cache[col] = int(modele.predire(niveau.vision(col)[None, :])[0])
            return cache[col]
        return politique

    def evaluer_jeu(self, modele, nb_niveaux: int = 40, graine: int = 12345) -> dict:
        rng = np.random.default_rng(graine)
        politiques = {
            "IA (réseau)": None,
            "toujours attendre": lambda col: 0,
            "au hasard (10 %)": lambda col, r=np.random.default_rng(1): int(r.random() < 0.1),
        }
        res = {nom: {"gagnes": 0, "distance": 0.0} for nom in politiques}
        exemple = None
        for _ in range(nb_niveaux):
            niveau = generer_niveau(rng)
            for nom, pol in politiques.items():
                pol = pol or self._politique_reseau(modele, niveau)
                col, gagne, traj, _ = jouer(niveau, pol)
                res[nom]["gagnes"] += int(gagne)
                res[nom]["distance"] += min(1.0, (col - DEPART) / (niveau.fin - DEPART))
                if nom == "IA (réseau)" and exemple is None:
                    exemple = (niveau, traj, col, gagne)
        for nom in res:
            res[nom]["distance"] /= nb_niveaux
            res[nom]["taux_victoire"] = res[nom]["gagnes"] / nb_niveaux
        return {"politiques": res, "exemple": exemple, "nb_niveaux": nb_niveaux}

    def demontrer(self, modele, donnees, partition, interactif: bool) -> dict:
        from .base import demonstration_generique
        resultat = demonstration_generique(modele, donnees, partition, n_lignes=6)
        print(sous_titre("L'IA joue seule sur 40 niveaux qu'elle n'a jamais vus"))
        jeu = self.evaluer_jeu(modele)
        lignes = []
        for nom, r in jeu["politiques"].items():
            lignes.append([nom, f"{r['gagnes']}/{jeu['nb_niveaux']}", f"{r['taux_victoire'] * 100:.1f} %", f"{r['distance'] * 100:.1f} %"])
        lignes.append(["professeur parfait", f"{jeu['nb_niveaux']}/{jeu['nb_niveaux']}", "100.0 %", "100.0 %"])
        print(tableau(["Joueur", "Niveaux finis", "Victoires", "Distance moyenne"], lignes, "<>>>", titre="Résultats de jeu"))
        niveau, traj, col, gagne = jeu["exemple"]
        print(sous_titre("Trajectoire de l'IA sur le premier niveau (· = chemin suivi)"))
        largeur = 100
        for debut in range(0, min(niveau.fin, 300), largeur):
            print("\n".join(dessiner(niveau, traj, debut, min(largeur, niveau.types.shape[0] - debut))))
        print(succes("Niveau terminé !") if gagne else c(f"Perdu à la colonne {col}.", "rouge_vif"))
        if interactif and sys.stdout.isatty() and saisie.oui_non("Voir l'IA jouer en direct (animation) ?", True):
            self.animer(modele, np.random.default_rng(int(time.time())))
        resultat["jeu"] = {k: {kk: float(vv) for kk, vv in v.items()} for k, v in jeu["politiques"].items()}
        return resultat

    def animer(self, modele, rng, largeur: int = 64, fps: float = 24.0) -> None:
        niveau = generer_niveau(rng)
        pol = self._politique_reseau(modele, niveau)
        col, gagne, traj, _ = jouer(niveau, pol)
        hauteur = HAUTEUR + 2
        print("\n" * hauteur, end="")
        for i, (x, r) in enumerate(traj):
            debut = max(0, x - 8)
            image = dessiner(niveau, traj[:i + 1], debut, largeur, joueur=(x, r))
            sys.stdout.write(f"\x1b[{hauteur}A")
            sys.stdout.write("\n".join(l + "\x1b[K" for l in image) + "\n")
            sys.stdout.write(f"colonne {x:4d} / {niveau.fin}\x1b[K\n")
            sys.stdout.flush()
            time.sleep(1.0 / fps)
        print(succes("L'IA a fini le niveau !") if gagne else c("L'IA a perdu.", "rouge_vif"))

    def utiliser(self, modele) -> None:
        print(info("L'IA va jouer sur des niveaux tout neufs."))
        jeu = self.evaluer_jeu(modele, 20, graine=int(time.time()))
        r = jeu["politiques"]["IA (réseau)"]
        print(info(f"Victoires : {r['gagnes']}/20, distance moyenne {r['distance'] * 100:.1f} %"))
        if sys.stdout.isatty():
            while saisie.oui_non("Regarder une partie ?", True):
                self.animer(modele, np.random.default_rng(int(time.time())))

    def conseils_extension(self) -> list[str]:
        return [
            "Remplacer la vision symbolique (42 cases) par les pixels de l'écran et un réseau convolutif (CNN).",
            "Utiliser ce réseau comme politique initiale puis l'améliorer par apprentissage par renforcement "
            "(PPO ou DQN) avec pour récompense la distance parcourue.",
            "Ajouter de la mémoire (LSTM/Transformer sur les dernières images) pour gérer vitesse variable et "
            "obstacles mobiles.",
            "Générer des niveaux de plus en plus difficiles (curriculum learning) et varier la physique du saut.",
        ]
