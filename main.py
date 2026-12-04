#!/usr/bin/env python3
"""
MLalgo — point d'entrée.

Lancer le menu interactif :
    python main.py

Lancer une tâche directement, sans questions :
    python main.py --tache sauteur --essais 1000 --auto
    python main.py --tache annonces --max --duree 20 --auto
    python main.py --tache maths --expression "x^3 - 2*x + cos(3*x)" --domaine -2 2 --auto
    python main.py --tache csv --csv mes_donnees.csv --cible prix --auto

Autres commandes :
    python main.py --catalogue           # tableau des fonctions + courbes
    python main.py --apprendre           # un neurone pas à pas
    python main.py --charger exports/... # réutiliser un modèle exporté
    python main.py --tests               # autotests

Toutes les options : python main.py --help
"""
from __future__ import annotations

import argparse
import sys


def analyser_arguments(argv=None) -> argparse.Namespace:
    from mlalgo.taches import CLASSES_TACHES
    p = argparse.ArgumentParser(description="MLalgo : banc d'essai de fonctions + construction progressive de réseaux de neurones.",
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    g = p.add_argument_group("Tâche")
    g.add_argument("--tache", choices=list(CLASSES_TACHES), help="tâche à lancer directement")
    g.add_argument("--auto", action="store_true", help="aucune question : valeurs par défaut (scripts, tests)")
    g.add_argument("--exemples", type=int, help="nombre d'exemples à générer/charger")
    g.add_argument("--csv", help="fichier CSV (tâche csv)")
    g.add_argument("--cible", default="-1", help="colonne cible du CSV (nom ou numéro, défaut : dernière)")
    g.add_argument("--type", choices=["auto", "classification", "regression"], default="auto", help="type de problème du CSV")
    g.add_argument("--expression", help="expression mathématique (tâche maths)")
    g.add_argument("--domaine", nargs=2, type=float, metavar=("MIN", "MAX"), help="domaine des variables (tâche maths)")
    g.add_argument("--mnist", help="CSV MNIST à utiliser pour la tâche manuscrit")

    b = p.add_argument_group("Banc d'essai (débit)")
    b.add_argument("--essais", type=int, default=1000, help="nombre de fonctions testées (100, 1000, 10000…)")
    b.add_argument("--max", action="store_true", help="mode MAXIMUM : tous les cœurs pendant --duree secondes")
    b.add_argument("--duree", type=float, default=30.0, help="durée du mode --max (secondes)")
    b.add_argument("--processus", type=int, help="nombre de cœurs (défaut : automatique)")
    b.add_argument("--debit", type=float, default=0.0, help="débit maximal en essais/seconde (0 = illimité)")
    b.add_argument("--affichage", choices=["tout", "records", "resume"], help="lignes affichées pendant le banc")
    b.add_argument("--essais-hyper", type=int, help="nombre d'essais d'hyperparamètres")

    a = p.add_argument_group("Architecture et entraînement")
    a.add_argument("--archi", choices=["auto", "rapide", "geant", "personnalise"], default="auto")
    a.add_argument("--max-couches", type=int)
    a.add_argument("--max-neurones", type=int)
    a.add_argument("--max-parametres", type=int)
    a.add_argument("--epoques", type=int, default=150, help="époques maximum de l'entraînement final")
    a.add_argument("--graine", type=int, default=42, help="graine aléatoire (reproductibilité)")
    a.add_argument("--export", default="exports", help="dossier des exports")

    d = p.add_argument_group("Affichage et autres commandes")
    d.add_argument("--sans-couleur", action="store_true")
    d.add_argument("--ascii", action="store_true", help="caractères ASCII seulement (si le braille s'affiche mal)")
    d.add_argument("--sans-explications", action="store_true", help="masque les encadrés pédagogiques")
    d.add_argument("--sans-galerie", action="store_true", help="n'affiche pas la galerie de courbes")
    d.add_argument("--catalogue", action="store_true", help="affiche le tableau des fonctions et quitte")
    d.add_argument("--apprendre", action="store_true", help="mode « un neurone pas à pas »")
    d.add_argument("--charger", help="dossier d'un modèle exporté à réutiliser")
    d.add_argument("--tests", action="store_true", help="lance les autotests")
    return p.parse_args(argv)


def main(argv=None) -> int:
    # Sous Windows, la console n'est pas toujours en UTF-8 : on la force si possible.
    for flux in (sys.stdout, sys.stderr):
        if hasattr(flux, "reconfigure"):
            try:
                flux.reconfigure(encoding="utf-8")
            except (ValueError, OSError):
                pass
    args = analyser_arguments(argv)

    from mlalgo.console import saisie
    from mlalgo.console.style import Etat, activer_couleurs, activer_unicode
    from mlalgo import menu
    from mlalgo.pipeline import Options
    from mlalgo.taches import creer_tache

    if args.sans_couleur:
        activer_couleurs(False)
    if args.ascii:
        activer_unicode(False)
    if args.sans_explications:
        Etat.explications = False
    saisie.ModeSaisie.automatique = args.auto

    o = Options(nb_essais=None if args.max else args.essais, duree_max_s=args.duree, processus=args.processus,
                debit_max_par_s=args.debit, affichage=args.affichage or ("records" if args.max or args.essais > 20000 else "tout"),
                nb_essais_hyper=args.essais_hyper, mode_archi=args.archi, max_couches=args.max_couches,
                max_neurones=args.max_neurones, max_parametres=args.max_parametres, epoques_finales=args.epoques,
                nb_exemples=args.exemples, graine=args.graine, interactif=not args.auto, dossier_export=args.export,
                galerie=not args.sans_galerie)

    if args.tests:
        return 0 if menu.lancer_autotests() else 1
    if args.catalogue:
        from mlalgo.pipeline import galerie_fonctions, tableau_catalogue
        print(tableau_catalogue(detail=True))
        print(galerie_fonctions())
        return 0
    if args.apprendre:
        menu.menu_apprendre()
        return 0
    if args.charger:
        menu.menu_charger(args.charger)
        return 0
    if args.tache:
        tache = creer_tache(args.tache)
        if args.tache == "csv":
            if not args.csv:
                print("L'option --csv est obligatoire pour la tâche csv.")
                return 2
            tache.parametres.update({"chemin": args.csv, "cible": args.cible, "type": args.type, "fixe": True})
        if args.tache == "maths" and (args.expression or args.domaine):
            if args.expression:
                tache.parametres["expression"] = args.expression
            if args.domaine:
                tache.parametres["domaine"] = list(args.domaine)
            tache.parametres["fixe"] = True
        if args.tache == "manuscrit" and args.mnist:
            tache.parametres.update({"source": "mnist", "chemin": args.mnist, "fixe": True})
        menu.executer_pipeline(tache, o)
        return 0
    menu.menu_principal(o)
    return 0


if __name__ == "__main__":
    sys.exit(main())
