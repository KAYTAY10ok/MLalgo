"""
ANALYSEUR D'EXPRESSIONS MATHÉMATIQUES (sûr, sans ``eval``).

Pourquoi ne pas utiliser ``eval()`` de Python ? Parce que ``eval`` exécute
N'IMPORTE QUEL code : taper ``__import__('os').system('rm -rf ~')`` détruirait
tes fichiers. Ici on écrit un vrai petit analyseur qui ne comprend QUE des
mathématiques.

FONCTIONNEMENT EN 3 ÉTAPES
--------------------------
1. **Découpage (lexer)** : ``"2*sin(x)^2"`` -> ``[2, *, sin, (, x, ), ^, 2]``
2. **Algorithme de la gare de triage** (Dijkstra, 1961) : transforme l'écriture
   habituelle en notation polonaise inverse en respectant les priorités
   (``^`` avant ``*`` et ``/``, avant ``+`` et ``-``) :
   ``2 x sin 2 ^ *``
3. **Évaluation avec une pile** : on lit de gauche à droite ; un nombre est
   empilé, un opérateur dépile ses arguments et empile le résultat.

Les calculs se font avec NumPy : ``evaluer("x^2", {"x": tableau_de_1000_valeurs})``
calcule les 1000 résultats d'un coup.

Syntaxe acceptée : nombres (``3``, ``2.5``, ``1e-3``), variables (``x``, ``y``…),
constantes ``pi`` et ``e``, opérateurs ``+ - * / ^ %`` (``**`` = ``^``),
parenthèses, moins unaire, et les fonctions ``sin cos tan asin acos atan sinh cosh
tanh exp log ln log10 log2 sqrt abs floor ceil round sign sigmoid``,
plus ``min(a,b)``, ``max(a,b)``, ``pow(a,b)``.
"""
from __future__ import annotations

import math
import re

import numpy as np

FONCTIONS_1 = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "asin": np.arcsin, "acos": np.arccos, "atan": np.arctan,
    "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh, "exp": np.exp, "log": np.log, "ln": np.log,
    "log10": np.log10, "log2": np.log2, "sqrt": np.sqrt, "abs": np.abs, "floor": np.floor, "ceil": np.ceil,
    "round": np.round, "sign": np.sign, "sigmoid": lambda v: 1 / (1 + np.exp(-v)),
}
FONCTIONS_2 = {"min": np.minimum, "max": np.maximum, "pow": np.power}
CONSTANTES = {"pi": math.pi, "e": math.e, "tau": 2 * math.pi}
# priorité, associativité (g = gauche, d = droite)
OPERATEURS = {"+": (1, "g"), "-": (1, "g"), "*": (2, "g"), "/": (2, "g"), "%": (2, "g"),
              "neg": (3, "d"), "^": (4, "d")}

_JETON = re.compile(r"\s*(?:(\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)|([A-Za-z_][A-Za-z_0-9]*)|(\*\*|[-+*/^%(),]))")


class ErreurExpression(ValueError):
    pass


def decouper(texte: str) -> list[tuple[str, str]]:
    """Étape 1 : liste de jetons (type, valeur)."""
    jetons, pos = [], 0
    texte = texte.strip()
    while pos < len(texte):
        m = _JETON.match(texte, pos)
        if not m or m.end() == pos:
            raise ErreurExpression(f"Caractère inattendu à la position {pos + 1} : « {texte[pos:pos + 10]} »")
        nombre, nom, symbole = m.groups()
        if nombre is not None:
            jetons.append(("nombre", nombre))
        elif nom is not None:
            jetons.append(("nom", nom))
        else:
            jetons.append(("op", "^" if symbole == "**" else symbole))
        pos = m.end()
    return jetons


def vers_polonaise(jetons: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Étape 2 : algorithme de la gare de triage -> notation polonaise inverse."""
    sortie, pile = [], []
    precedent = None  # pour distinguer le moins unaire (-x) du moins binaire (a-x)
    for i, (typ, val) in enumerate(jetons):
        if typ == "nombre":
            sortie.append(("nombre", val))
        elif typ == "nom":
            suivant = jetons[i + 1] if i + 1 < len(jetons) else None
            if suivant == ("op", "("):
                if val not in FONCTIONS_1 and val not in FONCTIONS_2:
                    raise ErreurExpression(f"Fonction inconnue : {val}")
                pile.append(("fonction", val))
            else:
                sortie.append(("variable", val))
        elif val == ",":
            while pile and pile[-1] != ("op", "("):
                sortie.append(pile.pop())
            if not pile:
                raise ErreurExpression("Virgule mal placée.")
        elif val == "(":
            pile.append(("op", "("))
        elif val == ")":
            while pile and pile[-1] != ("op", "("):
                sortie.append(pile.pop())
            if not pile:
                raise ErreurExpression("Parenthèse fermante en trop.")
            pile.pop()
            if pile and pile[-1][0] == "fonction":
                sortie.append(pile.pop())
        else:
            unaire = precedent is None or (precedent[0] == "op" and precedent[1] not in (")",))
            if val in "+-" and unaire:
                if val == "-":
                    pile.append(("op", "neg"))
                precedent = (typ, val)
                continue
            p1, assoc = OPERATEURS[val]
            while pile and pile[-1][0] == "op" and pile[-1][1] in OPERATEURS:
                p2 = OPERATEURS[pile[-1][1]][0]
                if p2 > p1 or (p2 == p1 and assoc == "g"):
                    sortie.append(pile.pop())
                else:
                    break
            pile.append(("op", val))
        precedent = (typ, val)
    while pile:
        el = pile.pop()
        if el == ("op", "("):
            raise ErreurExpression("Parenthèse ouvrante non fermée.")
        sortie.append(el)
    return sortie


def evaluer_polonaise(polonaise, variables: dict):
    """Étape 3 : évaluation avec une pile."""
    pile = []
    for typ, val in polonaise:
        if typ == "nombre":
            pile.append(float(val))
        elif typ == "variable":
            if val in variables:
                pile.append(variables[val])
            elif val in CONSTANTES:
                pile.append(CONSTANTES[val])
            else:
                raise ErreurExpression(f"Variable inconnue : {val}")
        elif typ == "fonction":
            if val in FONCTIONS_2:
                if len(pile) < 2:
                    raise ErreurExpression(f"{val}() attend 2 arguments.")
                b, a = pile.pop(), pile.pop()
                pile.append(FONCTIONS_2[val](a, b))
            else:
                if not pile:
                    raise ErreurExpression(f"{val}() attend 1 argument.")
                pile.append(FONCTIONS_1[val](pile.pop()))
        elif val == "neg":
            if not pile:
                raise ErreurExpression("Moins unaire sans argument.")
            pile.append(-pile.pop())
        else:
            if len(pile) < 2:
                raise ErreurExpression(f"L'opérateur {val} attend 2 arguments.")
            b, a = pile.pop(), pile.pop()
            pile.append({"+": np.add, "-": np.subtract, "*": np.multiply, "/": np.divide,
                         "%": np.mod, "^": np.power}[val](a, b))
    if len(pile) != 1:
        raise ErreurExpression("Expression incomplète ou mal formée.")
    return pile[0]


class Expression:
    """Expression compilée une fois, évaluable ensuite autant de fois qu'on veut."""

    def __init__(self, texte: str):
        self.texte = texte
        self.polonaise = vers_polonaise(decouper(texte))
        self.variables = sorted({v for t, v in self.polonaise if t == "variable" and v not in CONSTANTES})

    def __call__(self, **variables):
        with np.errstate(all="ignore"):
            return evaluer_polonaise(self.polonaise, variables)

    def notation_polonaise(self) -> str:
        return " ".join(v for _, v in self.polonaise)


def evaluer(texte: str, variables: dict | None = None):
    return Expression(texte)(**(variables or {}))
