"""
LE BANC D'ESSAI DES FONCTIONS : quelle fonction du tableau colle le mieux aux données ?

On exécute un très grand nombre d'essais (le DÉBIT choisi : 100, 1 000,
10 000… ou le MAXIMUM de la machine pendant une durée donnée). Chaque essai =
une fonction du tableau + des paramètres tirés au hasard, évalué par le
neurone sonde (voir ``sonde.py``) et chronométré.

Pour ne pas gaspiller les essais, la recherche se fait en trois TOURS
(principe de la « réduction successive », *successive halving*) :

=====  ==============  ======  =====================================================
Tour   Nom             Budget  Fonctions testées
=====  ==============  ======  =====================================================
T1     Exploration     40 %    toutes, à parts égales, paramètres au hasard
T2     Sélection       35 %    la meilleure moitié ; moitié hasard, moitié autour
                               des meilleurs paramètres déjà trouvés
T3     Affinage        25 %    le top 3 ; petites variations autour du meilleur
=====  ==============  ======  =====================================================

Le classement utilise un « score robuste » : la moyenne des 3 meilleurs essais
de la fonction (un seul coup de chance ne suffit pas pour gagner).
Chaque essai est affiché avec son horodatage et sa durée en millisecondes, et
enregistré dans le journal CSV.
"""
from __future__ import annotations

import csv
import heapq
import itertools
import math
import sys
import time
from array import array
from dataclasses import dataclass, field

import numpy as np

from ..console.style import c, car, format_entier, info, sous_titre
from ..fonctions.catalogue import lister, obtenir
from ..reseau.metriques import format_score
from .executeur import Executeur, calibrer, nb_coeurs
from .sonde import evaluer_sonde, preparer_donnees

NEURONES_SONDE = (8, 16, 32, 64)
NOMS_TOURS = {1: "Exploration", 2: "Sélection", 3: "Affinage"}


@dataclass
class ConfigBanc:
    nb_essais: int | None = 1000        # None => mode MAX (limité par la durée)
    duree_max_s: float = 30.0           # durée totale en mode MAX
    processus: int = 1                  # nombre de cœurs utilisés
    debit_max_par_s: float = 0.0        # 0 = pas de limite
    affichage: str = "tout"             # tout | records | resume
    graine: int = 0
    journal_csv: str | None = None


@dataclass
class StatsFonction:
    scores: array = field(default_factory=lambda: array("d"))
    durees: array = field(default_factory=lambda: array("d"))
    meilleur: dict | None = None
    echecs: int = 0

    def score_robuste(self) -> float:
        finis = sorted((s for s in self.scores if math.isfinite(s)), reverse=True)
        return float(np.mean(finis[:3])) if finis else float("-inf")

    def resume(self, fid: str) -> dict:
        finis = np.array([s for s in self.scores if math.isfinite(s)])
        fn = obtenir(fid)
        return {
            "id": fid, "nom": fn.nom, "formule": fn.formule, "derivable": fn.derivable,
            "essais": len(self.scores), "echecs": self.echecs,
            "meilleur_score": float(finis.max()) if finis.size else None,
            "score_robuste": self.score_robuste() if finis.size else None,
            "score_moyen": float(finis.mean()) if finis.size else None,
            "score_median": float(np.median(finis)) if finis.size else None,
            "temps_moyen_ms": float(np.mean(self.durees)) if len(self.durees) else None,
            "temps_total_ms": float(np.sum(self.durees)),
            "meilleurs_parametres": {k: self.meilleur[k] for k in ("echelle", "biais", "neurones", "lambda", "graine")}
            if self.meilleur else None,
        }


@dataclass
class ResultatBanc:
    stats: dict[str, StatsFonction]
    classement: list[str]               # toutes les fonctions, de la meilleure à la pire
    classement_reseau: list[str]        # seulement les fonctions dérivables (utilisables par le réseau)
    meilleurs_essais: list[dict]
    nb_essais: int
    duree_ms: float
    debit_reel: float
    processus: int
    interrompu: bool
    debit_par_coeur: float | None = None

    def resume_fonctions(self) -> list[dict]:
        sortie = []
        for rang, fid in enumerate(self.classement, 1):
            d = self.stats[fid].resume(fid)
            d["rang"] = rang
            sortie.append(d)
        return sortie


class AfficheurDirect:
    """Affiche les résultats au fil de l'eau, horodatés à la milliseconde."""

    def __init__(self, mode: str, formateur, t0_ns: int, etiquette_statut):
        self.mode = mode
        self.formateur = formateur
        self.t0_ns = t0_ns
        self.etiquette_statut = etiquette_statut
        self.tampon: list[str] = []
        self.dernier_flush = time.perf_counter()
        self.dernier_statut = 0.0
        self.tty = sys.stdout.isatty()
        self.statut_affiche = False

    def ajouter(self, resultat: dict, record: bool) -> None:
        t_ms = (time.perf_counter_ns() - self.t0_ns) / 1e6
        resultat["t_ms"] = t_ms
        if self.mode == "tout" or (self.mode == "records" and record):
            self._effacer_statut()
            self.tampon.append(self.formateur(resultat, t_ms, record))
        maintenant = time.perf_counter()
        if maintenant - self.dernier_flush > 0.04:
            self.vider()
        if self.mode != "tout" and maintenant - self.dernier_statut > (0.2 if self.tty else 2.0):
            self.vider()
            statut = self.etiquette_statut()
            if self.tty:
                sys.stdout.write("\r\x1b[2K" + statut)
                self.statut_affiche = True
            else:
                sys.stdout.write(statut + "\n")
            sys.stdout.flush()
            self.dernier_statut = maintenant

    def _effacer_statut(self) -> None:
        if self.statut_affiche:
            sys.stdout.write("\r\x1b[2K")
            self.statut_affiche = False

    def vider(self) -> None:
        if self.tampon:
            self._effacer_statut()
            sys.stdout.write("\n".join(self.tampon) + "\n")
            self.tampon.clear()
        sys.stdout.flush()
        self.dernier_flush = time.perf_counter()

    def terminer(self) -> None:
        self.vider()
        self._effacer_statut()
        sys.stdout.flush()


def ligne_essai_sonde(r: dict, t_ms: float, record: bool, type_tache: str) -> str:
    sep = c(car(" │ ", " | "), "gris")
    score = r["score"]
    if not math.isfinite(score):
        sc = c("   échec", "rouge")
    else:
        sc = c(format_score(type_tache, score), "vert_vif" if record else "blanc")
    return (c(f"+{t_ms:11.3f} ms", "gris") + sep + f"#{r['num']:07d}" + sep + c(f"T{r['tour']}".ljust(4), "magenta")
            + sep + c(f"{r['fonction']:<14}", "cyan_vif") + sep
            + f"éch={r['echelle']:5.2f} biais={r['biais']:4.2f} n={r['neurones']:<2d} λ={r['lambda']:.0e}"
            + sep + c(f"{r['duree_ms']:8.3f} ms", "jaune") + sep + sc
            + (c(car("  ★ record", "  * record"), "jaune_vif", "gras") if record else ""))


def entete_essais_sonde() -> str:
    sep = car(" │ ", " | ")
    return c(f"{'horodatage':>15}{sep}{'essai':>8}{sep}{'tour':<4}{sep}{'fonction':<14}{sep}"
             f"{'paramètres testés':<34}{sep}{'durée':>11}{sep}score", "gras")


class Generateur:
    """Fabrique les essais (fonction + paramètres) de chaque tour."""

    def __init__(self, graine: int):
        self.rng = np.random.default_rng(graine)
        self.compteur = itertools.count(1)

    def aleatoire(self, fid: str, tour: int) -> dict:
        r = self.rng
        return {"num": next(self.compteur), "tour": tour, "fonction": fid,
                "echelle": float(np.exp(r.uniform(np.log(0.05), np.log(8.0)))),
                "biais": float(r.uniform(0.0, 3.0)),
                "neurones": int(r.choice(NEURONES_SONDE)),
                "lambda": float(np.exp(r.uniform(np.log(1e-6), np.log(1.0)))),
                "graine": int(r.integers(1 << 31))}

    def autour(self, base: dict, tour: int, force: float = 1.0) -> dict:
        """Variation autour d'un bon essai (comme une mutation en algorithme génétique)."""
        r = self.rng
        idx = NEURONES_SONDE.index(base["neurones"]) if base["neurones"] in NEURONES_SONDE else 1
        idx = int(np.clip(idx + r.integers(-1, 2) if r.random() < 0.3 * force else idx, 0, len(NEURONES_SONDE) - 1))
        return {"num": next(self.compteur), "tour": tour, "fonction": base["fonction"],
                "echelle": float(np.clip(base["echelle"] * np.exp(r.normal(0, 0.3 * force)), 0.01, 20.0)),
                "biais": float(np.clip(base["biais"] + r.normal(0, 0.3 * force), 0.0, 5.0)),
                "neurones": NEURONES_SONDE[idx],
                "lambda": float(np.clip(base["lambda"] * np.exp(r.normal(0, 0.7 * force)), 1e-8, 10.0)),
                "graine": int(r.integers(1 << 31))}


def lancer_banc(partition, type_tache: str, config: ConfigBanc, fonctions: list[str] | None = None) -> ResultatBanc:
    fonctions = fonctions or [f.id for f in lister()]
    donnees = preparer_donnees(partition, type_tache, graine=config.graine)
    gen = Generateur(config.graine)
    stats = {fid: StatsFonction() for fid in fonctions}
    meilleurs: list[tuple[float, int, dict]] = []  # tas des 20 meilleurs essais
    etat = {"n": 0, "record": float("-inf"), "record_fn": "-", "tour": 1}

    fichier_csv = open(config.journal_csv, "w", newline="", encoding="utf-8") if config.journal_csv else None
    ecrivain = csv.writer(fichier_csv) if fichier_csv else None
    if ecrivain:
        ecrivain.writerow(["num", "tour", "horodatage_ms", "fonction", "echelle", "biais", "neurones", "lambda",
                           "graine", "score", "duree_ms"])

    debit_coeur = None
    if config.nb_essais is None:
        # MODE MAX : on mesure d'abord la vitesse de la machine.
        print(info("Calibration : mesure de la vitesse d'un cœur…"))
        debit_coeur, ms_moyen = calibrer(donnees, lambda n: [gen.aleatoire(fonctions[i % len(fonctions)], 0) for i in range(n)])
        print(info(f"1 cœur ≈ {format_entier(debit_coeur)} essais/s ({ms_moyen:.3f} ms par essai) ; "
                   f"{config.processus} cœur(s) utilisés sur {nb_coeurs()} → maximum théorique ≈ "
                   f"{format_entier(debit_coeur * config.processus)} essais/s pendant {config.duree_max_s:.0f} s."))

    t0_ns = time.perf_counter_ns()

    def statut() -> str:
        ecoule = (time.perf_counter_ns() - t0_ns) / 1e9
        return (c(f"[T{etat['tour']} {NOMS_TOURS[etat['tour']]}] ", "magenta") + f"{format_entier(etat['n'])} essais"
                + c(" │ ", "gris") + f"{format_entier(etat['n'] / max(ecoule, 1e-9))} essais/s" + c(" │ ", "gris")
                + f"record : {etat['record_fn']} {format_score(type_tache, etat['record'])}" + c(" │ ", "gris") + f"{ecoule:.1f} s")

    afficheur = AfficheurDirect(config.affichage, lambda r, t, rec: ligne_essai_sonde(r, t, rec, type_tache), t0_ns, statut)

    def rappel(r: dict) -> None:
        etat["n"] += 1
        fid, score = r["fonction"], r["score"]
        st = stats[fid]
        st.scores.append(score)
        st.durees.append(r["duree_ms"])
        record = False
        if not math.isfinite(score):
            st.echecs += 1
        else:
            if st.meilleur is None or score > st.meilleur["score"]:
                st.meilleur = r
            if score > etat["record"]:
                etat["record"], etat["record_fn"], record = score, fid, True
            if len(meilleurs) < 20:
                heapq.heappush(meilleurs, (score, r["num"], r))
            elif score > meilleurs[0][0]:
                heapq.heapreplace(meilleurs, (score, r["num"], r))
        afficheur.ajouter(r, record)
        if ecrivain:
            ecrivain.writerow([r["num"], r["tour"], f"{r['t_ms']:.3f}", fid, f"{r['echelle']:.5g}", f"{r['biais']:.5g}",
                               r["neurones"], f"{r['lambda']:.3e}", r["graine"], f"{score:.6g}", f"{r['duree_ms']:.4f}"])

    def classement(seulement_derivables: bool = False) -> list[str]:
        ids = [f for f in fonctions if obtenir(f).derivable or not seulement_derivables]
        return sorted(ids, key=lambda f: (stats[f].score_robuste(), -np.mean(stats[f].durees) if len(stats[f].durees) else 0),
                      reverse=True)

    def essais_du_tour(tour: int, n: int) -> list[dict]:
        if tour == 1:
            ordre = list(gen.rng.permutation(fonctions))
            return [gen.aleatoire(ordre[i % len(ordre)], 1) for i in range(n)]
        if tour == 2:
            haut = classement()[: max(2, math.ceil(len(fonctions) / 2))]
            sortie = []
            for i in range(n):
                fid = haut[i % len(haut)]
                base = stats[fid].meilleur
                sortie.append(gen.autour(base, 2) if base is not None and (i // len(haut)) % 2 == 0 else gen.aleatoire(fid, 2))
            return sortie
        top = classement(True)[:3]
        sortie = []
        for i in range(n):
            fid = top[i % len(top)]
            base = stats[fid].meilleur
            force = 1.0 - 0.8 * i / max(n, 1)  # variations de plus en plus fines
            sortie.append(gen.autour(base, 3, force) if base is not None else gen.aleatoire(fid, 3))
        return sortie

    interrompu = False
    parts = (0.40, 0.35, 0.25)
    try:
        with Executeur(donnees, config.processus, config.debit_max_par_s) as ex:
            for tour in (1, 2, 3):
                etat["tour"] = tour
                cibles = {1: f"les {len(fonctions)} fonctions", 2: "la meilleure moitié", 3: "le top 3 (fonctions dérivables)"}
                print(sous_titre(f"Tour {tour} — {NOMS_TOURS[tour]} : {cibles[tour]}"))
                if config.affichage == "tout":
                    print(entete_essais_sonde())
                debut_tour, n_avant = time.perf_counter(), etat["n"]
                if config.nb_essais is not None:
                    total = config.nb_essais
                    n_tour = (math.ceil(total * parts[0]) if tour == 1 else
                              math.ceil(total * parts[1]) if tour == 2 else
                              max(0, total - etat["n"]))
                    ex.executer(evaluer_sonde, essais_du_tour(tour, n_tour), rappel)
                else:
                    fin = debut_tour + config.duree_max_s * parts[tour - 1]
                    paquet = max(config.processus * 16, int((debit_coeur or 1000) * config.processus * 0.25))
                    while time.perf_counter() < fin:
                        ex.executer(evaluer_sonde, essais_du_tour(tour, paquet), rappel)
                afficheur.terminer()
                duree_tour = time.perf_counter() - debut_tour
                n_tour_fait = etat["n"] - n_avant
                print(c(f"  Tour {tour} terminé : {format_entier(n_tour_fait)} essais en {duree_tour * 1000:.1f} ms "
                        f"({format_entier(n_tour_fait / max(duree_tour, 1e-9))} essais/s). Meilleure fonction provisoire : "
                        f"{classement()[0]}", "gris"))
    except KeyboardInterrupt:
        interrompu = True
        afficheur.terminer()
        print(c("\n  Banc interrompu (Ctrl+C) : on garde les résultats déjà obtenus.", "jaune_vif"))
    finally:
        if fichier_csv:
            fichier_csv.close()

    duree_ms = (time.perf_counter_ns() - t0_ns) / 1e6
    return ResultatBanc(stats=stats, classement=classement(), classement_reseau=classement(True),
                        meilleurs_essais=[e for _, _, e in sorted(meilleurs, reverse=True)], nb_essais=etat["n"],
                        duree_ms=duree_ms, debit_reel=etat["n"] / max(duree_ms / 1000, 1e-9),
                        processus=1 if config.debit_max_par_s else config.processus, interrompu=interrompu,
                        debit_par_coeur=debit_coeur)
