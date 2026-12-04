"""
RÉGLAGE DES HYPERPARAMÈTRES : comment entraîner au mieux avec les fonctions retenues ?

Un HYPERPARAMÈTRE est un réglage choisi AVANT l'apprentissage (le réseau ne
l'apprend pas lui-même) :

* la fonction d'activation (parmi le top 3 du banc d'essai) ;
* le taux d'apprentissage (taille des pas) ;
* l'optimiseur (SGD, Momentum, RMSProp, Adam) ;
* la taille des lots ;
* la régularisation L2 ;
* l'initialisation des poids : « auto » (règle classique) ou « sonde »
  (échelle trouvée par le banc d'essai).

Méthode : RECHERCHE ALÉATOIRE (Bergstra & Bengio, 2012). Tirer les réglages au
hasard est étonnamment plus efficace qu'une grille régulière, car tous les
hyperparamètres n'ont pas la même importance. Chaque essai entraîne vraiment
un petit réseau quelques époques ; on classe par PERTE de validation (plus
fine que l'exactitude, qui avance par paliers).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from ..console.style import c, car, sous_titre
from ..reseau.metriques import format_score
from .executeur import Executeur
from .recherche_fonctions import AfficheurDirect
from .sonde import evaluer_hyper, preparer_donnees

OPTIMISEURS = ("adam", "rmsprop", "momentum", "sgd")
PLAGES_TAUX = {"adam": (3e-4, 3e-2), "rmsprop": (3e-4, 1e-2), "momentum": (3e-3, 1e-1), "sgd": (1e-2, 3e-1)}


@dataclass
class ConfigHyper:
    nb_essais: int = 24
    epoques: int = 8
    processus: int = 1
    affichage: str = "tout"
    graine: int = 0


@dataclass
class ResultatHyper:
    essais: list[dict]
    meilleur: dict
    duree_ms: float
    interrompu: bool


def ligne_essai_hyper(r: dict, t_ms: float, record: bool, type_tache: str) -> str:
    sep = c(car(" │ ", " | "), "gris")
    perte = r["perte_val"]
    p_txt = c("diverge", "rouge") if not math.isfinite(perte) else f"perte {perte:8.5f}"
    return (c(f"+{t_ms:11.3f} ms", "gris") + sep + f"#{r['num']:04d}" + sep + c(f"{r['fonction']:<14}", "cyan_vif") + sep
            + f"{r['optimiseur']:<8} taux={r['taux']:.1e} lot={r['taille_lot']:<3d} n={r['neurones']:<2d} "
              f"l2={r['l2']:.0e} init={r['init']:<5}" + sep + c(f"{r['duree_ms']:9.2f} ms", "jaune") + sep + p_txt
            + sep + format_score(type_tache, r["score"]) + (c(car("  ★ record", "  * record"), "jaune_vif", "gras") if record else ""))


def generer_essais(fonctions: list[str], params_sonde: dict, n: int, graine: int) -> list[dict]:
    rng = np.random.default_rng(graine)
    essais = []
    for i in range(n):
        fid = fonctions[i % len(fonctions)]
        echelle = (params_sonde.get(fid) or {}).get("echelle", 1.0)
        if i < len(fonctions):
            # Premier essai de chaque fonction : des réglages « raisonnables » servant de référence.
            essai = {"optimiseur": "adam", "taux": 3e-3, "taille_lot": 32, "neurones": 32, "l2": 0.0, "init": "auto"}
        else:
            opt = str(rng.choice(OPTIMISEURS))
            bas, haut = PLAGES_TAUX[opt]
            essai = {"optimiseur": opt,
                     "taux": float(np.exp(rng.uniform(np.log(bas), np.log(haut)))),
                     "taille_lot": int(rng.choice((16, 32, 64, 128))),
                     "neurones": int(rng.choice((8, 16, 32, 64))),
                     "l2": 0.0 if rng.random() < 0.3 else float(np.exp(rng.uniform(np.log(1e-6), np.log(1e-2)))),
                     "init": str(rng.choice(("auto", "sonde")))}
        essai.update({"num": i + 1, "fonction": fid, "echelle": float(echelle), "graine": int(rng.integers(1 << 31))})
        essais.append(essai)
    return essais


def lancer_hyper(partition, type_tache: str, fonctions: list[str], params_sonde: dict, config: ConfigHyper) -> ResultatHyper:
    donnees = preparer_donnees(partition, type_tache, n_max_train=2000, n_max_val=800, graine=config.graine,
                               epoques=config.epoques, limite_s=5.0)
    essais = generer_essais(fonctions, params_sonde, config.nb_essais, config.graine)
    resultats: list[dict] = []
    etat = {"record": float("inf")}
    t0_ns = time.perf_counter_ns()
    afficheur = AfficheurDirect(config.affichage, lambda r, t, rec: ligne_essai_hyper(r, t, rec, type_tache), t0_ns,
                                lambda: f"{len(resultats)}/{len(essais)} essais d'entraînement")

    def rappel(r: dict) -> None:
        resultats.append(r)
        record = math.isfinite(r["perte_val"]) and r["perte_val"] < etat["record"]
        if record:
            etat["record"] = r["perte_val"]
        afficheur.ajouter(r, record)

    print(sous_titre(f"{len(essais)} entraînements courts ({config.epoques} époques max chacun) sur {', '.join(fonctions)}"))
    interrompu = False
    try:
        with Executeur(donnees, config.processus) as ex:
            ex.executer(evaluer_hyper, essais, rappel)
    except KeyboardInterrupt:
        interrompu = True
        print(c("\n  Réglage interrompu (Ctrl+C) : on garde les essais terminés.", "jaune_vif"))
    afficheur.terminer()
    if not resultats:
        # Aucun essai terminé : on revient à des réglages sûrs.
        defaut = dict(essais[0])
        defaut.update({"perte_val": float("inf"), "score": float("nan"), "duree_ms": 0.0})
        resultats = [defaut]
    valides = [r for r in resultats if math.isfinite(r["perte_val"])] or resultats
    meilleur = min(valides, key=lambda r: r["perte_val"])
    return ResultatHyper(sorted(resultats, key=lambda r: r["perte_val"]), meilleur,
                         (time.perf_counter_ns() - t0_ns) / 1e6, interrompu)
