"""
MENUS INTERACTIFS de la console.

Le menu principal propose les tâches, le catalogue des fonctions, le mode
« apprendre », le rechargement d'un modèle exporté et les autotests. Pour une
tâche, on choisit le DÉBIT du banc d'essai et la taille de l'architecture.
"""
from __future__ import annotations

import os
import subprocess
import sys

from .banc.executeur import nb_coeurs
from .console import saisie
from .console.graphiques import tracer_courbes
from .console.style import alerte, c, erreur, explication, info, sous_titre, succes, titre_principal
from .fonctions.catalogue import lister, obtenir
from .pipeline import Options, executer_pipeline, galerie_fonctions, tableau_catalogue
from .taches import CLASSES_TACHES, creer_tache

DEBITS = [("100", "100 essais (quelques secondes, idéal pour regarder défiler)"),
          ("1000", "1 000 essais"),
          ("10000", "10 000 essais"),
          ("100000", "100 000 essais"),
          ("1000000", "1 000 000 essais"),
          ("perso", "Nombre personnalisé"),
          ("max", f"MAXIMUM de la machine : tous les cœurs ({nb_coeurs()}) pendant une durée choisie")]


def regler_options(o: Options) -> Options:
    """Questions posées avant de lancer une tâche."""
    print(sous_titre("Réglages du banc d'essai"))
    print(explication("""
        Le DÉBIT est le nombre de fonctions (avec leurs paramètres) testées et chronométrées. Plus il est grand, plus la
        recherche est fine, mais plus elle est longue. « MAX » mesure d'abord la vitesse de ta machine, puis utilise tous
        ses cœurs pendant la durée choisie : c'est le maximum supportable par ton processeur."""))
    choix = saisie.choisir("Débit de fonctions à tester :", DEBITS, "1000")
    if choix == "perso":
        o.nb_essais = saisie.nombre("Nombre d'essais", 5000, mini=10)
    elif choix == "max":
        o.nb_essais = None
        o.duree_max_s = saisie.nombre("Durée du banc en secondes", 30, mini=2, entier=False)
        o.processus = nb_coeurs()
        o.affichage = "records"
    else:
        o.nb_essais = int(choix)
        if o.nb_essais > 20000:
            o.affichage = "records"
    o.affichage = saisie.choisir("Affichage des essais :", [
        ("tout", "Toutes les fonctions exécutées, une ligne par essai, horodatées à la milliseconde"),
        ("records", "Seulement les nouveaux records + une ligne d'état en direct (bien plus rapide)"),
        ("resume", "Ligne d'état seulement")], o.affichage)

    print(sous_titre("Taille de l'architecture"))
    o.mode_archi = saisie.choisir("Comment faire grandir le réseau ?", [
        ("auto", "Automatique : grandit tant que la validation s'améliore (conseillé)"),
        ("rapide", "Rapide : croissance courte, pour tester"),
        ("geant", "Géant : patience élevée, grandit jusqu'à la limite de la mémoire ou Ctrl+C"),
        ("personnalise", "Personnalisé : je fixe les limites")], o.mode_archi)
    if o.mode_archi == "personnalise":
        o.max_couches = saisie.nombre("Nombre maximal de couches cachées (0 = illimité)", 0, mini=0) or None
        o.max_neurones = saisie.nombre("Neurones maximum par couche (0 = illimité)", 0, mini=0) or None
        o.max_parametres = saisie.nombre("Paramètres maximum (0 = illimité)", 0, mini=0) or None

    if saisie.oui_non("Réglages avancés (cœurs, vitesse, époques, nombre d'exemples) ?", False):
        if o.nb_essais is not None:
            o.processus = saisie.nombre(f"Cœurs à utiliser (1 à {nb_coeurs()})", o.processus_effectifs(), 1, nb_coeurs())
            o.debit_max_par_s = saisie.nombre("Débit maximal en essais par seconde (0 = sans limite)", 0, mini=0, entier=False)
        o.nb_essais_hyper = saisie.nombre("Essais d'hyperparamètres (0 = automatique)", 0, mini=0) or None
        o.epoques_finales = saisie.nombre("Époques maximum de l'entraînement final", o.epoques_finales, mini=1)
        o.nb_exemples = saisie.nombre("Nombre d'exemples (0 = valeur par défaut de la tâche)", 0, mini=0) or None
        o.graine = saisie.nombre("Graine aléatoire (reproductibilité)", o.graine)
    return o


def menu_catalogue() -> None:
    print(tableau_catalogue(detail=True))
    print(galerie_fonctions())
    while True:
        fid = saisie.texte("Détail d'une fonction (son id, vide = retour)", "")
        if not fid:
            return
        try:
            f = obtenir(fid)
        except KeyError as exc:
            print(alerte(str(exc)))
            continue
        import numpy as np
        xs = np.linspace(-5, 5, 400)
        print(tracer_courbes([(xs, f.f(xs), "cyan_vif", f"f(x) = {f.formule}"), (xs, f.df(xs), "jaune_vif", f"f'(x) = {f.derivee}")],
                             80, 18, f.nom))
        print(info(f"Famille : {f.famille} | valeurs : {f.sortie} | initialisation conseillée : {f.init_conseillee}"))
        print(info(f"Origine : {f.origine}"))
        print(info(f.description))
        print(info(f"Équivalent PyTorch : {f.torch}"))


def menu_apprendre() -> None:
    from .reseau.neurone import Neurone, demonstration_et_logique
    print(titre_principal("MODE APPRENDRE : un neurone, pas à pas"))
    print(explication("""
        Un neurone reçoit des entrées x, les multiplie par les poids w de ses liaisons, ajoute un biais b, puis applique sa
        fonction d'activation. Ensuite, s'il connaît la bonne réponse, il corrige ses poids dans la direction qui réduit
        l'erreur : c'est la descente de gradient. Tout est montré avec les vrais nombres."""))
    act = saisie.texte("Fonction d'activation (id du catalogue)", "sigmoide")
    try:
        obtenir(act)
    except KeyError as exc:
        print(alerte(str(exc)))
        act = "sigmoide"
    n = Neurone([0.8, -0.4, 0.3], 0.1, act)
    entrees = [1.0, 2.0, -1.5]
    cible = saisie.nombre("Réponse attendue y", 1.0, entier=False)
    print(info(f"Entrées x = {entrees}, poids w = {n.poids}, biais b = {n.biais}"))
    for etape in range(3):
        print(c(f"\n— Pas d'apprentissage n°{etape + 1} —", "gras", "cyan_vif"))
        _, lignes = n.apprendre(entrees, cible, 0.5)
        print("\n".join(lignes))
    print(sous_titre("Un seul neurone apprend la porte logique ET"))
    _, journal = demonstration_et_logique(act if act != "heaviside" else "sigmoide")
    print("\n".join(journal))
    print(explication("""
        Un seul neurone sait apprendre ET ou OU, mais PAS le OU EXCLUSIF (XOR) : ses exemples ne sont pas séparables par
        une droite (Minsky & Papert, 1969). Il faut au moins une couche cachée : c'est exactement pourquoi on empile des
        neurones en réseau."""))


def menu_charger(chemin: str | None = None) -> None:
    from .console import affichage_reseau as ar
    from .export.exporteur import charger_modele
    if chemin is None:
        dossiers = sorted((os.path.join("exports", d) for d in os.listdir("exports")), key=os.path.getmtime, reverse=True) \
            if os.path.isdir("exports") else []
        if dossiers:
            print(info("Exports récents : " + ", ".join(dossiers[:5])))
        chemin = saisie.texte("Dossier ou fichier modele.json", dossiers[0] if dossiers else "exports")
    try:
        modele, bp = charger_modele(chemin)
    except (OSError, ValueError, KeyError) as exc:
        print(erreur(f"Chargement impossible : {exc}"))
        return
    print(succes(f"Modèle chargé : {bp['tache']['nom']} ({bp['cree_le']})"))
    print(ar.schema_reseau(modele.reseau, modele.noms_entrees, modele.classes or [modele.nom_sortie]))
    print(info(f"Métriques de test : {bp.get('metriques_test')}"))
    tache_id = bp["tache"]["id"]
    if tache_id in CLASSES_TACHES:
        tache = creer_tache(tache_id)
        tache.configurer(bp["tache"].get("parametres"))
        tache.utiliser(modele)


def lancer_autotests() -> bool:
    racine = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    print(info("Lancement des autotests (python -m unittest)…"))
    code = subprocess.call([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], cwd=racine)
    print(succes("Tous les tests passent.") if code == 0 else erreur("Des tests échouent."))
    return code == 0


def menu_principal(o: Options) -> None:
    while True:
        print(titre_principal("MLalgo — laboratoire de réseaux de neurones"))
        options = [(tid, f"{cls.nom}  {c('— ' + cls.objectif, 'gris')}") for tid, cls in CLASSES_TACHES.items()]
        options += [("catalogue", "Catalogue des fonctions mathématiques (tableau + courbes)"),
                    ("apprendre", "Mode apprendre : un neurone pas à pas"),
                    ("charger", "Charger un modèle exporté et l'utiliser"),
                    ("tests", "Lancer les autotests"),
                    ("quitter", "Quitter")]
        choix = saisie.choisir("Que veux-tu faire ?", options, "sauteur")
        if choix == "quitter":
            return
        try:
            if choix == "catalogue":
                menu_catalogue()
            elif choix == "apprendre":
                menu_apprendre()
            elif choix == "charger":
                menu_charger()
            elif choix == "tests":
                lancer_autotests()
            else:
                opts = regler_options(Options(**vars(o)))
                executer_pipeline(creer_tache(choix), opts)
        except KeyboardInterrupt:
            print(alerte("\nInterrompu : retour au menu."))
        except Exception as exc:  # on ne veut pas perdre la session pour une erreur de saisie
            print(erreur(f"{type(exc).__name__} : {exc}"))
        if saisie.ModeSaisie.automatique:
            return
        saisie.pause()
