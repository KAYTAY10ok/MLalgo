"""
Dessin de tableaux dans la console.

Exemple ::

    print(tableau(["Nom", "Score"], [["relu", "0.91"], ["tanh", "0.88"]],
                  alignements="<>", titre="Classement"))

    ┌──────┬───────┐
    │ Nom  │ Score │
    ├──────┼───────┤
    │ relu │  0.91 │
    │ tanh │  0.88 │
    └──────┴───────┘

Les largeurs de colonnes sont calculées automatiquement en ignorant les codes
couleur (voir :func:`style.longueur_visible`).
"""
from __future__ import annotations

from typing import Sequence

from .style import ajuster, c, car, longueur_visible


def tableau(
    entetes: Sequence[str],
    lignes: Sequence[Sequence],
    alignements: str | Sequence[str] | None = None,
    titre: str | None = None,
    max_largeur_colonne: int = 60,
    separateurs: Sequence[int] = (),
) -> str:
    """Construit un tableau encadré.

    - ``alignements`` : une lettre par colonne parmi ``<`` (gauche), ``>`` (droite), ``^`` (centre).
    - ``separateurs`` : indices de lignes AVANT lesquelles tracer un trait horizontal.
    """
    n = len(entetes)
    cellules = [[str(x) for x in ligne] + [""] * (n - len(ligne)) for ligne in lignes]
    if alignements is None:
        alignements = "<" * n
    alignements = list(alignements) + ["<"] * (n - len(alignements))
    largeurs = []
    for j in range(n):
        w = longueur_visible(str(entetes[j]))
        for ligne in cellules:
            w = max(w, longueur_visible(ligne[j]))
        largeurs.append(min(w, max_largeur_colonne))

    h, v = car("─", "-"), car("│", "|")
    hg, hm, hd = car("┌", "+"), car("┬", "+"), car("┐", "+")
    mg, mm, md = car("├", "+"), car("┼", "+"), car("┤", "+")
    bg, bm, bd = car("└", "+"), car("┴", "+"), car("┘", "+")

    def trait(gauche, milieu, droite):
        return c(gauche + milieu.join(h * (w + 2) for w in largeurs) + droite, "gris")

    def rangee(valeurs, gras=False):
        morceaux = []
        for j, val in enumerate(valeurs):
            txt = ajuster(str(val), largeurs[j], alignements[j])
            morceaux.append(" " + (c(txt, "gras") if gras else txt) + " ")
        return c(v, "gris") + c(v, "gris").join(morceaux) + c(v, "gris")

    sortie = []
    if titre:
        sortie.append(c(titre, "gras", "cyan_vif"))
    sortie.append(trait(hg, hm, hd))
    sortie.append(rangee(entetes, gras=True))
    sortie.append(trait(mg, mm, md))
    for i, ligne in enumerate(cellules):
        if i in separateurs and i > 0:
            sortie.append(trait(mg, mm, md))
        sortie.append(rangee(ligne))
    sortie.append(trait(bg, bm, bd))
    return "\n".join(sortie)
