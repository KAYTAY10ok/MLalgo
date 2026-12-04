"""
TÂCHE « MATHS » : apprendre une expression mathématique complexe et y répondre.

Tu donnes une expression (ex. ``sin(x)*x^2/(1+abs(x))``) ; le programme :
1. la compile avec l'analyseur sûr (``expression.py``) ;
2. tire des milliers de points au hasard dans le domaine choisi et calcule la
   valeur EXACTE en chacun : c'est le tableau de données ;
3. cherche la fonction d'activation et l'architecture qui imitent le mieux
   cette expression ;
4. répond ensuite à tes questions (``f(1.5)``, ``x=0.3, y=2``…) en comparant la
   réponse du RÉSEAU à la réponse EXACTE.

CE QU'IL FAUT RETENIR
---------------------
Un réseau de neurones est un **approximateur universel** (théorème de Cybenko,
1989) : avec assez de neurones, il imite n'importe quelle fonction continue sur
un domaine borné. Mais :
* il donne une valeur APPROCHÉE, jamais exacte ;
* hors du domaine d'entraînement (extrapolation), il se trompe souvent beaucoup.
C'est pourquoi la calculatrice exacte (l'analyseur) reste disponible : une IA
sérieuse combine les deux (le réseau pour l'intuition, le calcul symbolique
pour la rigueur).
"""
from __future__ import annotations

import re

import numpy as np

from ..console import saisie
from ..console.graphiques import tracer_courbes
from ..console.style import alerte, c, info, sous_titre
from ..console.tableau import tableau
from ..donnees.jeu_de_donnees import JeuDeDonnees
from .base import Tache
from .expression import ErreurExpression, Expression, evaluer

EXEMPLES = [
    ("sin(x)*x^2/(1+abs(x))", "onde dont l'amplitude grandit"),
    ("x^3 - 2*x + cos(3*x)", "polynôme + oscillation"),
    ("exp(-x^2)*sin(5*x)", "paquet d'ondes amorti"),
    ("sqrt(abs(x))*sign(x) + 0.3*sin(4*x)", "racine signée bruitée"),
    ("sin(x)*cos(y) + 0.5*x*y/(1+x^2)", "surface à 2 variables"),
    ("log(1+x^2+y^2) - tanh(x*y)", "surface à 2 variables (logarithme)"),
]


class TacheMaths(Tache):
    id = "maths"
    nom = "Maths — apprendre une expression mathématique complexe"
    objectif = "Approximer une expression mathématique donnée et répondre à des questions numériques sur elle."
    description = "Le tableau de données = des points (x, y…) tirés au hasard et la valeur exacte de l'expression."
    nb_exemples_defaut = 4000

    def __init__(self):
        super().__init__()
        self.parametres = {"expression": EXEMPLES[0][0], "domaine": [-3.0, 3.0]}

    def preparer(self, interactif: bool) -> None:
        if not interactif or self.parametres.get("fixe"):
            return
        options = [(str(i), f"{e}  {c('(' + d + ')', 'gris')}") for i, (e, d) in enumerate(EXEMPLES)]
        options.append(("perso", "Taper ma propre expression"))
        choix = saisie.choisir("Quelle expression apprendre ?", options, "0")
        if choix == "perso":
            while True:
                texte = saisie.texte("Expression (variables x, y, z…)", "x*sin(x)")
                try:
                    expr = Expression(texte)
                    if not expr.variables:
                        print(alerte("Il faut au moins une variable (ex. x)."))
                        continue
                    break
                except ErreurExpression as exc:
                    print(alerte(str(exc)))
        else:
            texte = EXEMPLES[int(choix)][0]
        a = saisie.nombre("Borne basse du domaine", -3.0, entier=False)
        b = saisie.nombre("Borne haute du domaine", 3.0, mini=a + 1e-6, entier=False)
        self.parametres = {"expression": texte, "domaine": [float(a), float(b)]}

    @property
    def expression(self) -> Expression:
        return Expression(self.parametres["expression"])

    def generer_donnees(self, n: int, graine: int) -> JeuDeDonnees:
        rng = np.random.default_rng(graine)
        expr = self.expression
        a, b = self.parametres["domaine"]
        valeurs = {v: rng.uniform(a, b, n) for v in expr.variables}
        y = np.asarray(expr(**valeurs), dtype=float) * np.ones(n)
        ok = np.isfinite(y)
        X = np.column_stack([valeurs[v] for v in expr.variables])[ok]
        if ok.sum() < n:
            print(alerte(f"{n - ok.sum()} points écartés (valeur non définie, ex. division par 0 ou racine négative)."))
        return JeuDeDonnees("maths", X, y[ok], "regression", list(expr.variables), "f",
                            description=f"f({', '.join(expr.variables)}) = {expr.texte} sur [{a:g} ; {b:g}], "
                                        f"{int(ok.sum())} points. Notation polonaise : {expr.notation_polonaise()}",
                            meta={"expression": expr.texte})

    def demontrer(self, modele, donnees, partition, interactif: bool) -> dict:
        from .base import demonstration_generique
        resultat = demonstration_generique(modele, donnees, partition, n_lignes=8)
        expr = self.expression
        a, b = self.parametres["domaine"]
        if len(expr.variables) == 1:
            marge = 0.3 * (b - a)
            xs = np.linspace(a - marge, b + marge, 400)
            exact = np.asarray(expr(**{expr.variables[0]: xs}), dtype=float) * np.ones_like(xs)
            reseau = modele.predire(xs[:, None])
            print(sous_titre("Courbe exacte et courbe apprise (le domaine d'entraînement est entre les pointillés verticaux)"))
            dedans = (xs >= a) & (xs <= b)
            print(tracer_courbes([(xs, exact, "jaune_vif", "exacte"), (xs, reseau, "cyan_vif", "réseau")],
                                 largeur=90, hauteur=18, titre=f"f(x) = {expr.texte}"))
            err_dedans = np.nanmean(np.abs(exact[dedans] - reseau[dedans]))
            err_dehors = np.nanmean(np.abs(exact[~dedans] - reseau[~dedans]))
            print(info(f"Erreur moyenne DANS le domaine : {err_dedans:.4g}   |   HORS du domaine (extrapolation) : "
                       f"{err_dehors:.4g}  → un réseau n'est fiable que là où il a appris."))
            resultat.update({"erreur_dans_domaine": float(err_dedans), "erreur_extrapolation": float(err_dehors)})
        rng = np.random.default_rng(7)
        points = {v: np.round(rng.uniform(a, b, 8), 3) for v in expr.variables}
        X = np.column_stack([points[v] for v in expr.variables])
        exact = np.asarray(expr(**points), dtype=float) * np.ones(len(X))
        pred = modele.predire(X)
        lignes = [[", ".join(f"{v}={X[i, j]:+.3f}" for j, v in enumerate(expr.variables)), f"{exact[i]:+.5f}",
                   c(f"{pred[i]:+.5f}", "cyan_vif"), f"{pred[i] - exact[i]:+.2e}"] for i in range(len(X))]
        print(tableau(["Question", "Réponse exacte", "Réponse du réseau", "Écart"], lignes, "<>>>",
                      titre="Questions-réponses"))
        if interactif and saisie.oui_non("Poser tes propres questions ?", True):
            self.utiliser(modele)
        return resultat

    def utiliser(self, modele) -> None:
        expr = self.expression
        print(info(f"Expression apprise : f({', '.join(expr.variables)}) = {expr.texte}"))
        print(info("Exemples : « f(1.5) », « x=0.3, y=2 », ou un calcul libre « 2^10 + sqrt(2) » (calcul exact)."))
        while True:
            q = saisie.texte("Question (vide = quitter)", "")
            if not q:
                return
            try:
                valeurs = self._lire_question(q, expr.variables)
            except (ValueError, ErreurExpression) as exc:
                print(alerte(str(exc)))
                continue
            if valeurs is None:
                try:
                    print(c(f"  = {float(evaluer(q)):.12g}   (calcul exact par l'analyseur)", "vert_vif"))
                except (ErreurExpression, TypeError, ValueError) as exc:
                    print(alerte(str(exc)))
                continue
            X = np.array([[valeurs[v] for v in expr.variables]])
            exact = float(np.asarray(expr(**valeurs)))
            pred = float(modele.predire(X)[0])
            a, b = self.parametres["domaine"]
            hors = any(not (a <= valeurs[v] <= b) for v in expr.variables)
            print(c(f"  réseau : {pred:+.6f}   exact : {exact:+.6f}   écart : {pred - exact:+.2e}", "vert_vif")
                  + (c("   ⚠ hors du domaine d'entraînement", "jaune_vif") if hors else ""))

    @staticmethod
    def _lire_question(q: str, variables: list[str]):
        m = re.fullmatch(r"\s*f\s*\((.*)\)\s*", q)
        if m:
            nombres = [float(evaluer(t)) for t in m.group(1).split(",")]
            if len(nombres) != len(variables):
                raise ValueError(f"f attend {len(variables)} valeur(s).")
            return dict(zip(variables, nombres))
        if "=" in q:
            valeurs = {}
            for morceau in q.split(","):
                nom, _, val = morceau.partition("=")
                valeurs[nom.strip()] = float(evaluer(val))
            manquantes = [v for v in variables if v not in valeurs]
            if manquantes:
                raise ValueError(f"Valeur manquante pour : {', '.join(manquantes)}")
            return valeurs
        return None

    def conseils_extension(self) -> list[str]:
        return [
            "Pour des réponses EXACTES : un modèle séquence-à-séquence (Transformer) qui lit l'expression comme du texte "
            "et produit le résultat ou la dérivée symbolique (cf. Lample & Charton 2019, « Deep Learning for Symbolic Mathematics »).",
            "Coupler le réseau à un moteur de calcul formel (comme cet analyseur) : le réseau propose, le calcul vérifie.",
            "Pour de très grands domaines : normaliser par morceaux, utiliser des activations périodiques (SIREN) "
            "ou des caractéristiques de Fourier en entrée.",
            "Régression symbolique (recherche génétique de formules) pour retrouver la formule elle-même.",
        ]
