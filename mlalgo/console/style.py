"""
Mise en forme du texte dans la console : couleurs, titres, encadrés.

POURQUOI CE FICHIER ?
---------------------
Une console n'affiche que du texte. Pour la rendre lisible on utilise les
« séquences d'échappement ANSI » : de petits codes invisibles comme
``\\x1b[32m`` (passe en vert) et ``\\x1b[0m`` (revient à la normale).
Presque tous les terminaux modernes les comprennent (Linux, macOS,
Windows 10+).

Tout le reste du programme passe par la fonction :func:`c` pour colorer du
texte. Si les couleurs sont désactivées (option ``--sans-couleur``, variable
d'environnement ``NO_COLOR`` ou sortie redirigée vers un fichier), :func:`c`
renvoie simplement le texte brut.
"""
from __future__ import annotations

import os
import re
import shutil
import sys
import textwrap

# Sous Windows, cette commande vide active le support des codes ANSI.
if os.name == "nt":  # pragma: no cover - dépend du système
    os.system("")

# Table « nom lisible » -> code ANSI.
_CODES = {
    "reset": "0", "gras": "1", "faible": "2", "italique": "3", "souligne": "4",
    "rouge": "31", "vert": "32", "jaune": "33", "bleu": "34",
    "magenta": "35", "cyan": "36", "blanc": "37", "gris": "90",
    "rouge_vif": "91", "vert_vif": "92", "jaune_vif": "93", "bleu_vif": "94",
    "magenta_vif": "95", "cyan_vif": "96", "blanc_vif": "97",
}

# Palette utilisée pour distinguer plusieurs courbes / séries.
PALETTE = ["cyan_vif", "jaune_vif", "magenta_vif", "vert_vif", "bleu_vif", "rouge_vif"]


class Etat:
    """État global de l'affichage (modifiable par les options de la ligne de commande)."""

    couleurs: bool = sys.stdout.isatty() and "NO_COLOR" not in os.environ
    unicode: bool = True        # False => caractères ASCII purs (+-|*) au lieu de ┌─┐ et braille
    explications: bool = True   # False => masque les encadrés pédagogiques


def activer_couleurs(actif: bool) -> None:
    Etat.couleurs = bool(actif)


def activer_unicode(actif: bool) -> None:
    Etat.unicode = bool(actif)


def c(texte, *styles: str) -> str:
    """Colore ``texte`` avec un ou plusieurs styles, ex. ``c("OK", "vert", "gras")``."""
    texte = str(texte)
    if not Etat.couleurs or not styles:
        return texte
    codes = ";".join(_CODES[s] for s in styles if s in _CODES)
    return f"\x1b[{codes}m{texte}\x1b[0m" if codes else texte


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def sans_ansi(texte: str) -> str:
    """Retire les codes couleur (utile pour mesurer la largeur réelle ou écrire dans un fichier)."""
    return _ANSI_RE.sub("", texte)


def longueur_visible(texte: str) -> int:
    """Nombre de caractères réellement affichés (les codes ANSI ne prennent pas de place)."""
    return len(sans_ansi(texte))


def ajuster(texte: str, largeur: int, align: str = "<") -> str:
    """Complète ou coupe ``texte`` pour qu'il occupe exactement ``largeur`` colonnes."""
    vis = longueur_visible(texte)
    if vis > largeur:
        brut = sans_ansi(texte)
        return (brut[: max(0, largeur - 1)] + "…") if largeur > 0 else ""
    manque = largeur - vis
    if align == ">":
        return " " * manque + texte
    if align == "^":
        gauche = manque // 2
        return " " * gauche + texte + " " * (manque - gauche)
    return texte + " " * manque


def largeur_terminal(defaut: int = 110) -> int:
    """Largeur de la fenêtre de console (bornée pour rester lisible)."""
    try:
        largeur = shutil.get_terminal_size((defaut, 30)).columns
    except OSError:  # pragma: no cover
        largeur = defaut
    return max(60, min(largeur, 170))


def car(unicode_char: str, ascii_char: str) -> str:
    """Choisit un caractère Unicode joli ou son équivalent ASCII selon l'état."""
    return unicode_char if Etat.unicode else ascii_char


def ligne(caractere: str | None = None, largeur: int | None = None, style: str = "gris") -> str:
    caractere = caractere or car("─", "-")
    return c(caractere * (largeur or largeur_terminal()), style)


def titre_principal(texte: str) -> str:
    """Grand bandeau de titre."""
    largeur = largeur_terminal()
    h = car("═", "=")
    haut = c(car("╔", "+") + h * (largeur - 2) + car("╗", "+"), "cyan")
    bas = c(car("╚", "+") + h * (largeur - 2) + car("╝", "+"), "cyan")
    milieu = c(car("║", "|"), "cyan") + ajuster(c(texte, "gras", "blanc_vif"), largeur - 2, "^") + c(car("║", "|"), "cyan")
    return "\n".join([haut, milieu, bas])


def titre_etape(numero: int, total: int, texte: str) -> str:
    """Bandeau « ÉTAPE n/N — titre » affiché au début de chaque phase du programme."""
    largeur = largeur_terminal()
    etiquette = f" ÉTAPE {numero}/{total} "
    corps = f" {texte} "
    reste = max(0, largeur - len(etiquette) - len(corps) - 2)
    h = car("━", "=")
    return "\n" + c(h * 2, "magenta") + c(etiquette, "gras", "magenta_vif") + c(corps, "gras", "blanc_vif") + c(h * reste, "magenta")


def sous_titre(texte: str) -> str:
    return "\n" + c(car("▶ ", "> ") + texte, "gras", "cyan_vif")


def explication(texte: str) -> str:
    """Encadré pédagogique : explique ce qui se passe et pourquoi.

    Masqué si l'utilisateur lance le programme avec ``--sans-explications``.
    """
    if not Etat.explications:
        return ""
    largeur = largeur_terminal() - 4
    lignes = []
    # Les retours à la ligne du code source sont ignorés ; une ligne vide sépare deux paragraphes.
    for i, paragraphe in enumerate(re.split(r"\n\s*\n", textwrap.dedent(texte).strip())):
        if i:
            lignes.append("")
        lignes.extend(textwrap.wrap(" ".join(paragraphe.split()), largeur) or [""])
    barre = c(car("▌ ", "| "), "bleu_vif")
    entete = barre + c("Pour apprendre", "gras", "bleu_vif")
    return "\n".join([entete] + [barre + c(l, "bleu") for l in lignes])


def succes(texte: str) -> str:
    return c(car("✔ ", "[OK] ") + texte, "vert_vif")


def alerte(texte: str) -> str:
    return c(car("⚠ ", "[!] ") + texte, "jaune_vif")


def erreur(texte: str) -> str:
    return c(car("✘ ", "[X] ") + texte, "rouge_vif")


def info(texte: str) -> str:
    return c(car("• ", "* ") + texte, "blanc")


def format_nombre(x: float, chiffres: int = 4) -> str:
    """Affiche un nombre de façon compacte (notation scientifique si très petit/grand)."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return str(x)
    if x != x:  # NaN
        return "NaN"
    if x in (float("inf"), float("-inf")):
        return "+∞" if x > 0 else "-∞"
    if x == 0:
        return "0"
    if abs(x) >= 1e5 or abs(x) < 1e-3:
        return f"{x:.{max(1, chiffres - 2)}e}"
    return f"{x:.{chiffres}g}"


def format_entier(n: int) -> str:
    """1234567 -> '1 234 567' (séparateur de milliers à la française)."""
    return f"{int(n):,}".replace(",", " ")


def format_octets(n: float) -> str:
    for unite in ("o", "Ko", "Mo", "Go", "To"):
        if abs(n) < 1024:
            return f"{n:.1f} {unite}"
        n /= 1024
    return f"{n:.1f} Po"


class Tee:
    """Duplique tout ce qui est écrit dans la console vers un fichier (sans les couleurs).

    Utilisé pour enregistrer un rapport complet ``console.txt`` dans le dossier d'export.
    """

    def __init__(self, flux, chemin_fichier: str):
        self.flux = flux
        self.fichier = open(chemin_fichier, "w", encoding="utf-8")

    def write(self, texte: str) -> int:
        self.flux.write(texte)
        if not texte.startswith("\r"):  # les lignes d'état éphémères (\r) ne vont pas dans le fichier
            self.fichier.write(sans_ansi(texte))
        return len(texte)

    def flush(self) -> None:
        self.flux.flush()
        self.fichier.flush()

    def isatty(self) -> bool:
        return self.flux.isatty()

    def fermer(self) -> None:
        self.fichier.close()

    @property
    def encoding(self):  # certains modules lisent sys.stdout.encoding
        return getattr(self.flux, "encoding", "utf-8")
