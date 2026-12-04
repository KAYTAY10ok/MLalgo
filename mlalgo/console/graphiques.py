"""
Graphiques dans la console : courbes, nuages de points, histogrammes, barres,
cartes de chaleur, images en niveaux de gris.

L'ASTUCE DU BRAILLE
-------------------
Un caractère de console est un gros rectangle : tracer une courbe avec des
« * » donne un résultat grossier. L'alphabet braille Unicode (U+2800 à U+28FF)
contient 256 caractères formés d'une grille de 2 × 4 points. En allumant les
bons points on obtient 8 « pixels » par caractère, donc une résolution 8 fois
meilleure. Chaque point correspond à un bit :

    colonne 0   colonne 1
      0x01        0x08      ligne 0
      0x02        0x10      ligne 1
      0x04        0x20      ligne 2
      0x40        0x80      ligne 3

Le caractère final est ``chr(0x2800 + somme_des_bits)``.
Si le terminal ne sait pas afficher le braille, l'option ``--ascii`` revient à
un pixel par caractère (le symbole « • » ou « * »).
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np

from .style import Etat, PALETTE, ajuster, c, car, format_nombre, longueur_visible

_BITS_BRAILLE = ((0x01, 0x08), (0x02, 0x10), (0x04, 0x20), (0x40, 0x80))


class Canevas:
    """Surface de dessin en « pixels » (braille 2×4 par caractère ou 1×1 en ASCII)."""

    def __init__(self, largeur: int, hauteur: int, braille: bool | None = None):
        self.braille = Etat.unicode if braille is None else braille
        self.sx, self.sy = (2, 4) if self.braille else (1, 1)
        self.largeur, self.hauteur = max(1, largeur), max(1, hauteur)
        self.px_l, self.px_h = self.largeur * self.sx, self.hauteur * self.sy
        self._bits = [[0] * self.largeur for _ in range(self.hauteur)]
        self._couleur: list[list[str | None]] = [[None] * self.largeur for _ in range(self.hauteur)]
        self._fond: dict[tuple[int, int], tuple[str, str]] = {}

    def point(self, px: float, py: float, couleur: str | None = None) -> None:
        """Allume le pixel (px, py) ; py = 0 correspond au HAUT du canevas."""
        px, py = int(round(px)), int(round(py))
        if not (0 <= px < self.px_l and 0 <= py < self.px_h):
            return
        cx, cy = px // self.sx, py // self.sy
        if self.braille:
            self._bits[cy][cx] |= _BITS_BRAILLE[py % 4][px % 2]
        else:
            self._bits[cy][cx] = 1
        if couleur:
            self._couleur[cy][cx] = couleur

    def segment(self, x0: float, y0: float, x1: float, y1: float, couleur: str | None = None) -> None:
        """Trace un segment en échantillonnant assez de points pour ne laisser aucun trou."""
        n = int(max(abs(x1 - x0), abs(y1 - y0))) + 1
        for t in np.linspace(0.0, 1.0, n + 1):
            self.point(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, couleur)

    def fond(self, cx: int, cy: int, caractere: str, style: str = "gris") -> None:
        """Caractère d'arrière-plan (axes, grille) affiché si la case est vide."""
        if 0 <= cx < self.largeur and 0 <= cy < self.hauteur:
            self._fond[(cx, cy)] = (caractere, style)

    def lignes(self) -> list[str]:
        sortie = []
        for cy in range(self.hauteur):
            morceaux = []
            for cx in range(self.largeur):
                bits = self._bits[cy][cx]
                if bits:
                    ch = chr(0x2800 + bits) if self.braille else "*"
                    coul = self._couleur[cy][cx]
                    morceaux.append(c(ch, coul) if coul else ch)
                elif (cx, cy) in self._fond:
                    ch, style = self._fond[(cx, cy)]
                    morceaux.append(c(ch, style))
                else:
                    morceaux.append(" ")
            sortie.append("".join(morceaux))
        return sortie


def _bornes(valeurs: Iterable[np.ndarray], marge: float = 0.05) -> tuple[float, float]:
    finies = [np.asarray(v, dtype=float)[np.isfinite(v)] for v in valeurs]
    finies = [v for v in finies if v.size]
    if not finies:
        return -1.0, 1.0
    bas = float(min(v.min() for v in finies))
    haut = float(max(v.max() for v in finies))
    if math.isclose(bas, haut):
        delta = abs(bas) * 0.1 or 1.0
        return bas - delta, haut + delta
    pad = (haut - bas) * marge
    return bas - pad, haut + pad


def tracer_courbes(
    series: Sequence[tuple],
    largeur: int = 60,
    hauteur: int = 14,
    titre: str | None = None,
    x_lim: tuple[float, float] | None = None,
    y_lim: tuple[float, float] | None = None,
    nuage: bool = False,
    legende: bool = True,
    largeur_etiquettes: int = 8,
) -> str:
    """Trace une ou plusieurs courbes.

    ``series`` : liste de tuples ``(xs, ys, couleur, etiquette[, "points"])`` ; le 5e élément
    optionnel ``"points"`` dessine cette série en points isolés.
    ``nuage=True`` dessine des points isolés au lieu de relier les points.
    Retourne une chaîne multi-lignes prête à être affichée.
    """
    xs_tous = [np.asarray(s[0], dtype=float) for s in series]
    ys_tous = [np.asarray(s[1], dtype=float) for s in series]
    xmin, xmax = x_lim if x_lim else _bornes(xs_tous, 0.0)
    ymin, ymax = y_lim if y_lim else _bornes(ys_tous)
    if xmax <= xmin:
        xmax = xmin + 1.0
    if ymax <= ymin:
        ymax = ymin + 1.0
    can = Canevas(largeur, hauteur)

    def vers_px(x, y):
        px = (x - xmin) / (xmax - xmin) * (can.px_l - 1)
        py = (ymax - y) / (ymax - ymin) * (can.px_h - 1)
        return px, py

    # Axes de référence (y = 0 et x = 0) dessinés en pointillés gris.
    if ymin < 0 < ymax:
        _, py0 = vers_px(0, 0)
        cy0 = int(round(py0)) // can.sy
        for cx in range(can.largeur):
            can.fond(cx, cy0, car("┄", "-"))
    if xmin < 0 < xmax:
        px0, _ = vers_px(0, 0)
        cx0 = int(round(px0)) // can.sx
        for cy in range(can.hauteur):
            can.fond(cx0, cy, car("┆", "|"))

    for i, (x, y) in enumerate(zip(xs_tous, ys_tous)):
        couleur = series[i][2] if len(series[i]) > 2 and series[i][2] else PALETTE[i % len(PALETTE)]
        points_seuls = nuage or (len(series[i]) > 4 and series[i][4] == "points")
        precedent = None
        for xv, yv in zip(x, y):
            if not (np.isfinite(xv) and np.isfinite(yv)):
                precedent = None
                continue
            # On écrête légèrement hors cadre pour montrer qu'une courbe « sort » du graphe.
            yv_c = min(max(yv, ymin - (ymax - ymin)), ymax + (ymax - ymin))
            p = vers_px(xv, yv_c)
            if points_seuls or precedent is None:
                can.point(*p, couleur)
            else:
                can.segment(*precedent, *p, couleur)
            precedent = p

    lignes = can.lignes()
    L = largeur_etiquettes

    def etiq(v: float) -> str:
        if abs(v) < 1e-3 * (ymax - ymin):
            v = 0.0  # une valeur minuscule devant l'étendue du graphe s'affiche « 0 » (pas « -2.3e-05 »)
        for chiffres in (3, 2, 1):
            texte = format_nombre(v, chiffres)
            if len(texte) <= L:
                return texte
        return texte

    sortie = []
    if titre:
        sortie.append(" " * (L + 1) + c(titre, "gras"))
    for i, l in enumerate(lignes):
        if i == 0:
            etiquette = etiq(ymax)
        elif i == len(lignes) - 1:
            etiquette = etiq(ymin)
        elif i == len(lignes) // 2 and len(lignes) > 4:
            etiquette = etiq((ymax + ymin) / 2)
        else:
            etiquette = ""
        sortie.append(c(ajuster(etiquette, L, ">"), "gris") + c(car("┤", "|"), "gris") + l)
    sortie.append(" " * L + c(car("└", "+") + car("─", "-") * largeur, "gris"))
    gauche, droite, milieu = format_nombre(xmin, 3), format_nombre(xmax, 3), format_nombre((xmin + xmax) / 2, 3)
    axe_x = list(" " * (largeur + 1))
    for pos, txt in ((0, gauche), ((largeur - len(milieu)) // 2, milieu), (largeur + 1 - len(droite), droite)):
        for k, ch in enumerate(txt):
            if 0 <= pos + k < len(axe_x):
                axe_x[pos + k] = ch
    sortie.append(" " * L + c("".join(axe_x), "gris"))
    if legende and any(len(s) > 3 and s[3] for s in series):
        elements = []
        for i, s in enumerate(series):
            if len(s) > 3 and s[3]:
                couleur = s[2] if s[2] else PALETTE[i % len(PALETTE)]
                elements.append(c(car("■ ", "# "), couleur) + str(s[3]))
        sortie.append(" " * (L + 1) + "   ".join(elements))
    return "\n".join(sortie)


def courbe_simple(valeurs: Sequence[float], largeur: int = 60, hauteur: int = 10, titre: str | None = None,
                  couleur: str = "cyan_vif", etiquette: str | None = None) -> str:
    """Raccourci : trace une suite de valeurs (x = 0, 1, 2, ...)."""
    v = np.asarray(valeurs, dtype=float)
    return tracer_courbes([(np.arange(len(v)), v, couleur, etiquette)], largeur, hauteur, titre)


def nuage_points_pred(vrai, pred, nom: str = "cible", largeur: int = 56, hauteur: int = 14) -> str:
    """Nuage « valeur vraie (x) / valeur prédite (y) » : parfait = tous les points sur la diagonale."""
    vrai, pred = np.ravel(vrai).astype(float), np.ravel(pred).astype(float)
    bas, haut = _bornes([vrai, pred], 0.02)
    diag = np.linspace(bas, haut, 50)
    return tracer_courbes([(diag, diag, "gris", "prédiction parfaite"), (vrai, pred, "cyan_vif", "exemples de test", "points")],
                          largeur, hauteur, f"{nom} : vrai (horizontal) vs prédit (vertical)", (bas, haut), (bas, haut))


def sparkline(valeurs: Sequence[float], largeur: int | None = None) -> str:
    """Mini-graphique sur une seule ligne : ▁▂▃▄▅▆▇█ (pratique dans les tableaux)."""
    v = np.asarray([x for x in valeurs if x is not None], dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return ""
    if largeur and v.size > largeur:
        # On ré-échantillonne pour tenir dans la largeur demandée.
        idx = np.linspace(0, v.size - 1, largeur).astype(int)
        v = v[idx]
    blocs = "▁▂▃▄▅▆▇█" if Etat.unicode else "_.-=+*#@"
    bas, haut = v.min(), v.max()
    if haut - bas < 1e-12:
        return blocs[3] * v.size
    niveaux = ((v - bas) / (haut - bas) * (len(blocs) - 1)).round().astype(int)
    return "".join(blocs[n] for n in niveaux)


def barre_progression(fraction: float, largeur: int = 30, couleur: str = "vert_vif") -> str:
    fraction = min(max(fraction, 0.0), 1.0)
    plein = int(round(fraction * largeur))
    return c(car("█", "#") * plein, couleur) + c(car("░", ".") * (largeur - plein), "gris") + f" {fraction * 100:5.1f}%"


def barres(etiquettes: Sequence[str], valeurs: Sequence[float], largeur: int = 40, couleurs: Sequence[str] | None = None,
           format_valeur=lambda v: format_nombre(v, 4), mini: float | None = None) -> str:
    """Diagramme en barres horizontales (une ligne par étiquette)."""
    vals = np.asarray(valeurs, dtype=float)
    finies = vals[np.isfinite(vals)]
    if finies.size == 0:
        return ""
    bas = min(0.0, float(finies.min())) if mini is None else mini
    haut = float(finies.max())
    etendue = haut - bas if haut > bas else 1.0
    larg_etiq = max(longueur_visible(e) for e in etiquettes)
    lignes = []
    for i, (e, v) in enumerate(zip(etiquettes, vals)):
        coul = couleurs[i] if couleurs else PALETTE[0]
        if not np.isfinite(v):
            barre = c("échec", "rouge")
        else:
            n = int(round((max(v, bas) - bas) / etendue * largeur))
            barre = c(car("█", "#") * n, coul) + c(car("·", ".") * (largeur - n), "gris")
        lignes.append(f"{ajuster(e, larg_etiq)} {barre} {format_valeur(v)}")
    return "\n".join(lignes)


def histogramme(valeurs: Sequence[float], nb_classes: int = 10, largeur: int = 36, couleur: str = "cyan_vif") -> str:
    """Histogramme horizontal : combien de valeurs tombent dans chaque intervalle."""
    v = np.asarray(valeurs, dtype=float).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return "(aucune valeur)"
    comptes, bords = np.histogram(v, bins=nb_classes)
    maxi = comptes.max() or 1
    lignes = []
    for k, n in enumerate(comptes):
        etiquette = f"[{format_nombre(bords[k], 3):>8} ; {format_nombre(bords[k + 1], 3):>8}["
        barre = c(car("█", "#") * int(round(n / maxi * largeur)), couleur)
        lignes.append(f"{etiquette} {barre} {n}")
    return "\n".join(lignes)


def carte_chaleur(matrice: np.ndarray, max_lignes: int = 12, max_colonnes: int = 48) -> str:
    """Affiche une matrice de poids : vert = positif, rouge = négatif, densité = intensité.

    Seul le coin supérieur gauche est montré si la matrice est trop grande.
    """
    M = np.asarray(matrice, dtype=float)
    sous = M[:max_lignes, :max_colonnes]
    # Échelle sur le 98e centile : quelques poids extrêmes n'écrasent pas le contraste des autres.
    echelle = float(np.percentile(np.abs(M), 98)) or float(np.abs(M).max()) or 1.0
    nuances = " ░▒▓█" if Etat.unicode else " .:+#"
    lignes = []
    for ligne_vals in sous:
        morceaux = []
        for w in ligne_vals:
            niveau = int(min(len(nuances) - 1, round(abs(w) / echelle * (len(nuances) - 1))))
            ch = nuances[niveau]
            morceaux.append(c(ch, "vert_vif" if w >= 0 else "rouge_vif") if niveau else ch)
        lignes.append("".join(morceaux))
    note = []
    if M.shape[0] > max_lignes or M.shape[1] > max_colonnes:
        note.append(c(f"(extrait {sous.shape[0]}×{sous.shape[1]} sur {M.shape[0]}×{M.shape[1]})", "gris"))
    return "\n".join(lignes + note)


def image_niveaux_gris(image: np.ndarray, double_largeur: bool = True) -> str:
    """Affiche une petite image (valeurs entre 0 et 1) avec des caractères de densité."""
    rampe = " .:-=+*#%@"
    img = np.clip(np.asarray(image, dtype=float), 0, 1)
    lignes = []
    for rangee in img:
        ch = "".join(rampe[int(round(p * (len(rampe) - 1)))] * (2 if double_largeur else 1) for p in rangee)
        lignes.append(ch)
    return "\n".join(lignes)


def image_demi_blocs(image: np.ndarray, seuil: float = 0.35) -> list[str]:
    """Image binaire compacte : 2 pixels verticaux par caractère avec ▀ ▄ █.

    Divise la hauteur par deux : idéal pour afficher une page entière de chiffres.
    """
    img = np.asarray(image, dtype=float) > seuil
    if img.shape[0] % 2:
        img = np.vstack([img, np.zeros((1, img.shape[1]), bool)])
    haut_c, bas_c, plein = (("▀", "▄", "█") if Etat.unicode else ("'", ",", "#"))
    lignes = []
    for r in range(0, img.shape[0], 2):
        h, b = img[r], img[r + 1]
        lignes.append("".join(plein if (x and y) else haut_c if x else bas_c if y else " " for x, y in zip(h, b)))
    return lignes


def juxtaposer(blocs: Sequence[str], espace: int = 3) -> str:
    """Place plusieurs blocs de texte multi-lignes côte à côte."""
    morceaux = [b.split("\n") for b in blocs]
    largeurs = [max((longueur_visible(l) for l in m), default=0) for m in morceaux]
    hauteur = max((len(m) for m in morceaux), default=0)
    lignes = []
    for i in range(hauteur):
        parts = []
        for m, w in zip(morceaux, largeurs):
            parts.append(ajuster(m[i] if i < len(m) else "", w))
        lignes.append((" " * espace).join(parts).rstrip())
    return "\n".join(lignes)


def grille(blocs: Sequence[str], largeur_totale: int, espace: int = 3) -> str:
    """Range des blocs en grille : autant par rangée que la largeur le permet."""
    if not blocs:
        return ""
    largeur_bloc = max(longueur_visible(l) for b in blocs for l in b.split("\n"))
    par_rangee = max(1, (largeur_totale + espace) // (largeur_bloc + espace))
    rangees = [juxtaposer(blocs[i:i + par_rangee], espace) for i in range(0, len(blocs), par_rangee)]
    return "\n\n".join(rangees)
