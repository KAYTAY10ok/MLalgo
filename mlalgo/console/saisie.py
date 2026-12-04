"""
Questions posées à l'utilisateur dans la console (menus, nombres, oui/non).

Toutes les fonctions acceptent une valeur ``defaut`` : il suffit d'appuyer sur
Entrée pour la choisir. En mode automatique (``--auto``) ou si l'entrée standard
est fermée (script, test), la valeur par défaut est utilisée sans rien demander :
le programme peut ainsi tourner sans intervention humaine.
"""
from __future__ import annotations

from typing import Sequence

from .style import c, car


class ModeSaisie:
    automatique: bool = False


def _lire(invite: str) -> str | None:
    if ModeSaisie.automatique:
        print(invite + c("(auto)", "gris"))
        return None
    try:
        return input(invite)
    except EOFError:
        ModeSaisie.automatique = True  # plus d'entrée possible : on bascule en automatique
        print()
        return None


def choisir(question: str, options: Sequence[tuple[str, str]], defaut: str | None = None) -> str:
    """Affiche un menu numéroté et renvoie la CLÉ de l'option choisie.

    ``options`` : liste de couples ``(cle, libelle)``. L'utilisateur peut taper
    la clé ou le numéro affiché.
    """
    defaut = defaut if defaut is not None else options[0][0]
    print(c(question, "gras"))
    for i, (cle, libelle) in enumerate(options, 1):
        marque = c(car(" ◀ défaut", " <- défaut"), "gris") if cle == defaut else ""
        print(f"  {c(str(i).rjust(2), 'cyan_vif')}. {libelle}{marque}")
    while True:
        rep = _lire(c(car("› ", "> "), "cyan_vif"))
        if rep is None or rep.strip() == "":
            return defaut
        rep = rep.strip()
        if rep.isdigit() and 1 <= int(rep) <= len(options):
            return options[int(rep) - 1][0]
        for cle, _ in options:
            if rep.lower() == cle.lower():
                return cle
        print(c("  Choix invalide, recommence.", "rouge"))


def nombre(question: str, defaut: float, mini: float | None = None, maxi: float | None = None, entier: bool = True):
    """Demande un nombre (entier ou réel) dans un intervalle."""
    while True:
        rep = _lire(f"{c(question, 'gras')} [{c(defaut, 'cyan_vif')}] : ")
        if rep is None or rep.strip() == "":
            return defaut
        try:
            val = int(rep.replace(" ", "")) if entier else float(rep.replace(",", ".").replace(" ", ""))
        except ValueError:
            print(c("  Ce n'est pas un nombre valide.", "rouge"))
            continue
        if (mini is not None and val < mini) or (maxi is not None and val > maxi):
            print(c(f"  La valeur doit être entre {mini} et {maxi}.", "rouge"))
            continue
        return val


def texte(question: str, defaut: str = "") -> str:
    rep = _lire(f"{c(question, 'gras')} [{c(defaut, 'cyan_vif')}] : ")
    if rep is None or rep.strip() == "":
        return defaut
    return rep.strip()


def oui_non(question: str, defaut: bool = True) -> bool:
    suffixe = "O/n" if defaut else "o/N"
    rep = _lire(f"{c(question, 'gras')} [{suffixe}] : ")
    if rep is None or rep.strip() == "":
        return defaut
    return rep.strip().lower() in ("o", "oui", "y", "yes", "1")


def pause(message: str = "Appuie sur Entrée pour continuer…") -> None:
    _lire(c(message, "gris"))
