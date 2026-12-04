"""
LE PIPELINE : les 8 étapes, de la donnée brute au plan d'architecture pour une IA.

    ÉTAPE 1  Objectif et données ........ le tableau d'exemples (entrées -> cible)
    ÉTAPE 2  Tableau des fonctions ...... 27 fonctions mathématiques + leurs courbes
    ÉTAPE 3  Banc d'essai ............... N essais chronométrés à la milliseconde
    ÉTAPE 4  Hyperparamètres ............ entraînements courts pour régler l'apprentissage
    ÉTAPE 5  Construction progressive ... neurone par neurone, couche par couche
    ÉTAPE 6  Entraînement final ......... jusqu'à ce que la validation ne progresse plus
    ÉTAPE 7  Résultat ................... la tâche concrète (jouer, classer, lire, calculer)
    ÉTAPE 8  Export ..................... plan JSON + poids + prompt pour une IA

Chaque étape affiche un encadré « Pour apprendre » qui explique ce qui se passe.
Tout l'affichage est aussi enregistré dans ``console.txt`` du dossier d'export.
"""
from __future__ import annotations

import datetime as dt
import math
import os
import sys
import time
from dataclasses import dataclass

import numpy as np

from .banc.executeur import nb_coeurs
from .banc.recherche_fonctions import ConfigBanc, lancer_banc
from .banc.recherche_hyper import ConfigHyper, lancer_hyper
from .console import affichage_reseau as ar
from .console.graphiques import barres, grille, histogramme, sparkline, tracer_courbes
from .console.style import (Tee, alerte, c, explication, format_entier, info, largeur_terminal, sous_titre, succes,
                            titre_etape, titre_principal)
from .console.tableau import tableau
from .export.exporteur import exporter
from .export.plan_extension import plan_extension
from .fonctions.catalogue import lister, obtenir
from .reseau.constructeur import ConstructeurProgressif, LimitesArchitecture
from .reseau.entraineur import ConfigEntrainement, entrainer, evaluer
from .reseau.metriques import format_score, nom_score
from .reseau.modele import ModeleComplet
from .reseau.pertes import nom_perte

TOTAL = 8


@dataclass
class Options:
    nb_essais: int | None = 1000        # None = mode MAX (limité par la durée)
    duree_max_s: float = 30.0
    processus: int | None = None        # None = automatique
    debit_max_par_s: float = 0.0
    affichage: str = "tout"
    nb_essais_hyper: int | None = None
    epoques_hyper: int = 8
    mode_archi: str = "auto"
    max_couches: int | None = None
    max_neurones: int | None = None
    max_parametres: int | None = None
    epoques_finales: int = 150
    nb_exemples: int | None = None
    graine: int = 42
    interactif: bool = True
    dossier_export: str = "exports"
    galerie: bool = True

    def processus_effectifs(self) -> int:
        if self.processus:
            return max(1, self.processus)
        if self.nb_essais is None or self.nb_essais >= 5000:
            return nb_coeurs()
        return 1


# ---------------------------------------------------------------------------
# Affichages réutilisables (aussi utilisés par le menu « Catalogue »)
# ---------------------------------------------------------------------------

def tableau_catalogue(detail: bool = False) -> str:
    lignes = []
    for i, f in enumerate(lister(), 1):
        ligne = [i, c(f.id, "cyan_vif"), f.nom, f.formule, f.derivee, f.famille, f.sortie,
                 "oui" if f.derivable else c("non", "rouge")]
        if detail:
            ligne.append(f.origine)
        lignes.append(ligne)
    entetes = ["#", "id", "Nom", "f(x)", "f'(x)", "Famille", "Valeurs", "Dérivable"] + (["Origine"] if detail else [])
    return tableau(entetes, lignes, ">" + "<" * (len(entetes) - 1), titre=f"Le tableau des {len(lignes)} fonctions mathématiques",
                   max_largeur_colonne=44)


def courbe_fonction(fid: str, largeur: int = 22, hauteur: int = 6, x_lim=(-4.0, 4.0), titre: str | None = None,
                    y_lim=None) -> str:
    f = obtenir(fid)
    xs = np.linspace(*x_lim, 200)
    with np.errstate(all="ignore"):
        ys, dys = f.f(xs), f.df(xs)
    if y_lim is None:
        bas = float(np.nanmin(np.r_[ys, dys]))
        haut = float(np.nanmax(np.r_[ys, dys]))
        y_lim = (max(bas, -6.0) - 0.1, min(haut, 6.0) + 0.1)
    return tracer_courbes([(xs, ys, "cyan_vif", None), (xs, dys, "jaune_vif", None)], largeur, hauteur,
                          titre or f.id, x_lim, y_lim, legende=False, largeur_etiquettes=6)


def galerie_fonctions(ids: list[str] | None = None) -> str:
    ids = ids or [f.id for f in lister()]
    blocs = [courbe_fonction(fid) for fid in ids]
    legende = c("■ f(x)", "cyan_vif") + "   " + c("■ f'(x) (dérivée)", "jaune_vif") + c("   axe x de -4 à 4", "gris")
    return legende + "\n" + grille(blocs, largeur_terminal(), 2)


# ---------------------------------------------------------------------------
# Les étapes
# ---------------------------------------------------------------------------

def _etape1(tache, o: Options, ctx: dict) -> None:
    print(titre_etape(1, TOTAL, "OBJECTIF ET DONNÉES"))
    print(c(f"Objectif : {tache.objectif}", "gras"))
    print(explication("""
        Tout commence par un TABLEAU : chaque ligne est un exemple, chaque colonne une information (une ENTRÉE),
        et une colonne spéciale, la CIBLE, contient la bonne réponse. Le réseau devra deviner la cible à partir des entrées.
        Les exemples sont mélangés puis séparés en 3 paquets : ENTRAÎNEMENT (le réseau apprend dessus), VALIDATION
        (sert à choisir la fonction, la taille, le moment d'arrêter) et TEST (la note finale, sur des exemples jamais vus).
        Chaque colonne est normalisée (moyenne 0, écart-type 1) pour que toutes aient la même importance au départ."""))
    tache.preparer(o.interactif)
    n = o.nb_exemples if o.nb_exemples is not None else tache.nb_exemples_defaut
    t0 = time.perf_counter()
    jeu = tache.generer_donnees(n, o.graine)
    print(info(f"{jeu.description}  ({(time.perf_counter() - t0) * 1000:.0f} ms)"))
    p = jeu.partitionner(graine=o.graine)
    print(info(f"{format_entier(jeu.nb_exemples)} exemples × {jeu.nb_entrees} entrées → cible « {jeu.nom_sortie} » "
               f"({'classification en ' + str(len(jeu.classes)) + ' classes' if jeu.type_tache == 'classification' else 'régression'})"))
    print(info(f"Partition : {len(p.X_train)} entraînement / {len(p.X_val)} validation / {len(p.X_test)} test"))
    nb_col = min(jeu.nb_entrees, 8)
    lignes = []
    for i in range(min(6, jeu.nb_exemples)):
        cible = jeu.classes[jeu.y[i]] if jeu.type_tache == "classification" else f"{jeu.y[i]:.4g}"
        lignes.append([f"{v:.4g}" for v in jeu.X[i, :nb_col]] + (["…"] if jeu.nb_entrees > nb_col else []) + [c(cible, "vert_vif")])
    entetes = jeu.noms_entrees[:nb_col] + (["…"] if jeu.nb_entrees > nb_col else []) + [c(jeu.nom_sortie, "vert_vif")]
    print(tableau(entetes, lignes, ">" * len(entetes), titre="Aperçu du tableau de données", max_largeur_colonne=14))
    if jeu.nb_entrees <= 12:
        print(tableau(["Colonne", "Min", "Moyenne", "Max", "Écart-type"], jeu.statistiques(), "<>>>>", titre="Statistiques des entrées"))
    if jeu.type_tache == "classification":
        comptes = np.bincount(jeu.y, minlength=len(jeu.classes))
        print(c("Répartition des classes :", "gras"))
        print(barres(jeu.classes, comptes, 40, format_valeur=lambda v: format_entier(v)))
    else:
        print(c(f"Distribution de la cible « {jeu.nom_sortie} » :", "gras"))
        print(histogramme(jeu.y, 8, 40))
    ctx.update({"donnees": jeu, "partition": p})


def _etape2(o: Options) -> None:
    print(titre_etape(2, TOTAL, "LE TABLEAU DES FONCTIONS MATHÉMATIQUES"))
    print(explication("""
        Un neurone calcule une somme pondérée de ses entrées, z = w1·x1 + … + wn·xn + b, puis applique une FONCTION
        D'ACTIVATION f : sortie = f(z). Sans f non linéaire, un réseau, même énorme, ne saurait tracer que des droites.
        Voici le tableau des candidates. Pour chacune : sa formule, sa DÉRIVÉE (indispensable : c'est elle qui transmet
        l'erreur pendant l'apprentissage) et sa courbe. Le banc d'essai va les mettre en concurrence sur TES données."""))
    print(tableau_catalogue())
    if o.galerie:
        print(sous_titre("Les courbes (bleu = f, jaune = dérivée f')"))
        print(galerie_fonctions())


def _etape3(o: Options, ctx: dict, dossier: str) -> None:
    p, jeu = ctx["partition"], ctx["donnees"]
    print(titre_etape(3, TOTAL, "BANC D'ESSAI CHRONOMÉTRÉ DES FONCTIONS"))
    proc = o.processus_effectifs()
    mode = (f"MAX machine pendant {o.duree_max_s:.0f} s" if o.nb_essais is None else f"{format_entier(o.nb_essais)} essais")
    print(explication(f"""
        Chaque ligne ci-dessous est UN essai : une fonction du tableau + des paramètres tirés au hasard (échelle des poids,
        étendue des biais, nombre de neurones sondes n, régularisation λ). L'essai construit une couche de neurones
        « sondes » aux poids aléatoires, puis calcule exactement la meilleure façon de les combiner (moindres carrés) :
        en une fraction de milliseconde, on sait si la FORME de la fonction convient aux données.
        Colonnes : horodatage depuis le départ (ms) | numéro | tour | fonction | paramètres | durée de l'essai (ms) | score
        de validation ({nom_score(jeu.type_tache)}). ★ = nouveau record. Budget : {mode} sur {proc} cœur(s).
        Ctrl+C arrête le banc en gardant les résultats. Tous les essais sont aussi dans journal_essais.csv."""))
    config = ConfigBanc(nb_essais=o.nb_essais, duree_max_s=o.duree_max_s, processus=proc, debit_max_par_s=o.debit_max_par_s,
                        affichage=o.affichage, graine=o.graine, journal_csv=os.path.join(dossier, "journal_essais.csv"))
    banc = lancer_banc(p, jeu.type_tache, config)
    ctx["banc"] = banc

    print(sous_titre("Résultats du banc d'essai"))
    lignes = []
    for d in banc.resume_fonctions():
        st = banc.stats[d["id"]]
        nom = c(d["id"], "cyan_vif") + ("" if d["derivable"] else c(" (non dérivable)", "rouge"))
        lignes.append([d["rang"], nom, format_entier(d["essais"]), d["echecs"], format_score(jeu.type_tache, d["meilleur_score"]),
                       format_score(jeu.type_tache, d["score_robuste"]), format_score(jeu.type_tache, d["score_moyen"]),
                       f"{d['temps_moyen_ms']:.3f}" if d["temps_moyen_ms"] is not None else "-",
                       f"{d['temps_total_ms']:.1f}", sparkline(sorted(s for s in st.scores if math.isfinite(s)), 16)])
    print(tableau(["Rang", "Fonction", "Essais", "Échecs", "Meilleur", "Robuste (top 3)", "Moyen", "ms/essai", "ms total",
                   "Scores (triés)"], lignes, ">"+"<"+">" * 7 + "<", titre="Classement de toutes les fonctions"))
    top = banc.classement[:12]
    vals = [banc.stats[f].score_robuste() for f in top]
    print(c("Score robuste (moyenne des 3 meilleurs essais) :", "gras"))
    print(barres(top, vals, 50, format_valeur=lambda v: format_score(jeu.type_tache, v)))
    print(info(f"{format_entier(banc.nb_essais)} essais en {banc.duree_ms:.1f} ms → débit réel "
               f"{format_entier(banc.debit_reel)} essais/s sur {banc.processus} cœur(s)"
               + (f" (≈ {format_entier(banc.debit_par_coeur)} essais/s par cœur)" if banc.debit_par_coeur else "")))
    gagnante = banc.classement_reseau[0]
    print(sous_titre("Podium : les 3 meilleures fonctions utilisables par le réseau"))
    blocs = []
    for rang, fid in enumerate(banc.classement_reseau[:3], 1):
        f = obtenir(fid)
        blocs.append(courbe_fonction(fid, 30, 9, titre=f"{rang}. {f.nom}"))
    print(c("■ f(x)", "cyan_vif") + "   " + c("■ f'(x)", "jaune_vif"))
    print(grille(blocs, largeur_terminal(), 3))
    f = obtenir(gagnante)
    print(succes(f"Fonction gagnante : {f.nom}  f(x) = {f.formule}"))
    print(c(f"  {f.description}  ({f.origine})", "gris"))


def _etape4(o: Options, ctx: dict) -> None:
    p, jeu, banc = ctx["partition"], ctx["donnees"], ctx["banc"]
    print(titre_etape(4, TOTAL, "RÉGLAGE DES HYPERPARAMÈTRES (entraînements courts)"))
    print(explication("""
        La forme de la fonction est choisie ; reste à savoir COMMENT apprendre. Chaque essai entraîne réellement un petit
        réseau (1 couche cachée) pendant quelques époques avec : un taux d'apprentissage (taille des pas), un optimiseur
        (SGD, Momentum, RMSProp, Adam), une taille de lot, une régularisation L2 et une initialisation des poids
        (« auto » = règle classique, « sonde » = échelle trouvée au banc d'essai). Classement par perte de validation."""))
    top = banc.classement_reseau[:3]
    params = {fid: (banc.stats[fid].meilleur or {}) for fid in top}
    if o.nb_essais_hyper:
        n = o.nb_essais_hyper
    elif o.nb_essais is None:
        n = 48
    else:
        n = 9 if o.nb_essais <= 100 else min(60, max(9, int(math.sqrt(o.nb_essais))))
    proc = o.processus_effectifs() if n >= 12 and not o.debit_max_par_s else 1
    hyper = lancer_hyper(p, jeu.type_tache, top, params,
                         ConfigHyper(nb_essais=n, epoques=o.epoques_hyper, processus=proc,
                                     affichage="tout" if o.affichage != "resume" else "resume", graine=o.graine))
    ctx["hyper"] = hyper
    lignes = [[i + 1, c(r["fonction"], "cyan_vif"), r["optimiseur"], f"{r['taux']:.2e}", r["taille_lot"], r["neurones"],
               f"{r['l2']:.0e}", r["init"], f"{r['perte_val']:.5f}" if math.isfinite(r["perte_val"]) else "diverge",
               format_score(jeu.type_tache, r["score"]), f"{r['duree_ms']:.0f}"] for i, r in enumerate(hyper.essais[:10])]
    print(tableau(["#", "Fonction", "Optimiseur", "Taux", "Lot", "Neurones", "L2", "Init", "Perte val.", "Score", "ms"],
                  lignes, ">" + "<" * 2 + ">" * 4 + "<" + ">" * 3, titre="Top 10 des réglages"))
    m = hyper.meilleur
    print(succes(f"Meilleurs réglages : activation {m['fonction']}, {m['optimiseur']}, taux {m['taux']:.2e}, "
                 f"lot {m['taille_lot']}, L2 {m['l2']:.0e}, init {m['init']}"))


def _etape5(o: Options, ctx: dict) -> None:
    p, jeu, m = ctx["partition"], ctx["donnees"], ctx["hyper"].meilleur
    print(titre_etape(5, TOTAL, "CONSTRUCTION PROGRESSIVE : NEURONES, LIAISONS, POIDS, RÉSEAU"))
    print(explication("""
        On part d'UN seul neurone caché. Chaque neurone possède une LIAISON vers chaque entrée, et chaque liaison a un
        POIDS (un nombre : positif = excite, négatif = inhibe). On entraîne, puis on essaie de faire grandir le réseau :
        ÉLARGIR (doubler les neurones d'une couche) ou APPROFONDIR (ajouter une couche). Les nouveaux neurones sont
        branchés avec des poids sortants presque nuls pour ne pas abîmer ce qui est déjà appris. Pour juger
        honnêtement, un TÉMOIN (la même version sans croissance) est entraîné exactement autant : on ne garde la
        croissance que si elle bat le témoin. On s'arrête après plusieurs échecs : le réseau a alors la taille utile
        pour ces données. Aucune limite fixe : seule la mémoire de la machine borne la taille."""))
    limites = LimitesArchitecture.depuis_mode(o.mode_archi, max_couches=o.max_couches,
                                              max_neurones_par_couche=o.max_neurones, max_parametres=o.max_parametres)
    config = ConfigEntrainement(taux=m["taux"], optimiseur=m["optimiseur"], taille_lot=m["taille_lot"], l2=m["l2"],
                                graine=o.graine)
    print(info(f"Mode « {limites.mode} » : patience {limites.patience} échecs, amélioration minimale "
               f"{limites.tolerance * 100:.2f} %, {limites.epoques_par_etape} époques par étape, limites : couches "
               f"{limites.max_couches or '∞'}, neurones/couche {limites.max_neurones_par_couche or '∞'}, "
               f"paramètres {format_entier(limites.max_parametres) if limites.max_parametres else '∞'}"))
    noms_sorties = jeu.classes if jeu.type_tache == "classification" else [jeu.nom_sortie]
    constructeur = ConstructeurProgressif(m["fonction"], m["init"], m.get("echelle", 1.0), config, limites, o.graine)
    reseau = constructeur.construire(p, jeu.type_tache, jeu.noms_entrees, noms_sorties)
    ctx.update({"reseau": reseau, "journal_croissance": constructeur.journal, "limites": limites, "config": config})
    print(ar.tableau_croissance(constructeur.journal, jeu.type_tache))
    acceptes = [e for e in constructeur.journal if e["accepte"]]
    if len(acceptes) >= 2:
        print(tracer_courbes([(np.log10([e["nb_parametres"] for e in acceptes]), [e["perte_val"] for e in acceptes],
                               "magenta_vif", "versions gardées")], 60, 10,
                             "Perte de validation selon la taille (axe x : log10 du nombre de paramètres)"))
    print(sous_titre("Le réseau construit"))
    print(ar.schema_reseau(reseau, jeu.noms_entrees, noms_sorties))


def _etape6(o: Options, ctx: dict) -> None:
    p, jeu, reseau, config = ctx["partition"], ctx["donnees"], ctx["reseau"], ctx["config"]
    print(titre_etape(6, TOTAL, "ENTRAÎNEMENT FINAL"))
    print(explication(f"""
        Le réseau construit est maintenant entraîné longuement. À chaque ÉPOQUE (un passage sur tous les exemples
        d'entraînement), les exemples sont présentés par lots : propagation avant → perte ({nom_perte(jeu.type_tache)})
        → rétropropagation du gradient → mise à jour des poids par l'optimiseur. Le taux d'apprentissage diminue
        doucement. ARRÊT PRÉCOCE : si la perte de validation ne baisse plus pendant 15 époques, on s'arrête et on
        reprend les meilleurs poids (sinon le réseau apprendrait par cœur). Ctrl+C arrête proprement."""))
    finale = ConfigEntrainement(**{**config.vers_dict(), "epoques": o.epoques_finales, "patience": 15,
                                   "decroissance": 0.01, "graine": o.graine})
    pas = max(1, o.epoques_finales // 30)
    sc = nom_score(jeu.type_tache)

    def rappel(ep, pt, pv, s):
        if ep % pas == 0:
            print(c(f"  époque {ep + 1:4d}", "gris") + f"  perte entraînement {pt:.5f}  perte validation {pv:.5f}  "
                  f"{sc} validation {format_score(jeu.type_tache, s)}", flush=True)

    hist = entrainer(reseau, p.X_train, p.Y_train, p.X_val, p.Y_val, p.y_val, finale, rappel)
    if hist.interrompu:
        print(alerte("Entraînement interrompu : on garde les meilleurs poids."))
    if hist.diverge:
        print(alerte("Les calculs ont divergé : on garde les meilleurs poids obtenus avant."))
    print(succes(f"{len(hist.perte_val)} époques en {hist.duree_s:.1f} s ; meilleure époque : {hist.meilleure_epoque + 1}"))
    if len(hist.perte_val) > 1:
        ep = np.arange(1, len(hist.perte_val) + 1)
        print(tracer_courbes([(ep, hist.perte_train, "cyan_vif", "perte entraînement"),
                              (ep, hist.perte_val, "jaune_vif", "perte validation")], 70, 12, "Courbes d'apprentissage"))
        print(tracer_courbes([(ep, hist.score_val, "vert_vif", f"{sc} validation")], 70, 7, f"{sc} de validation par époque"))
    perte_t, score_t = evaluer(reseau, p.X_test, p.Y_test, p.y_test)
    ctx.update({"historique": hist, "config_finale": finale,
                "metriques": {"perte_test": perte_t, f"{sc}_test": score_t,
                              "perte_validation": hist.meilleure_perte_val, "nb_epoques": len(hist.perte_val)}})
    modele = ModeleComplet(reseau, p.norm_entrees, p.norm_sortie, jeu.type_tache, jeu.classes, jeu.noms_entrees, jeu.nom_sortie)
    ctx["modele"] = modele

    print(sous_titre("Les neurones après apprentissage"))
    print(ar.resume_poids(reseau))
    print(c("Cartes des poids (une ligne = un neurone, une colonne = une liaison entrante ; vert +, rouge −) :", "gras"))
    print(ar.cartes_chaleur(reseau))
    premiere = reseau.couches[0]
    suivante = reseau.couches[1]
    influence = np.abs(suivante.W).sum(axis=1)
    print(c("Les 3 neurones les plus influents de la première couche (plus grands poids sortants) :", "gras"))
    for j in np.argsort(-influence)[:3]:
        print(ar.carte_neurone(reseau, 0, int(j), jeu.noms_entrees))
    print(c("Histogramme de tous les poids de la première couche :", "gras"))
    print(histogramme(premiere.W, 9, 40))


def _etape7(o: Options, ctx: dict, tache) -> None:
    print(titre_etape(7, TOTAL, f"RÉSULTAT : {tache.nom.upper()}"))
    print(explication("""
        Le moment de vérité : le réseau est évalué sur des exemples qu'il n'a JAMAIS vus (jeu de test), puis utilisé
        pour le but réel de la tâche."""))
    ctx["resultat_demo"] = tache.demontrer(ctx["modele"], ctx["donnees"], ctx["partition"], o.interactif)


def _etape8(o: Options, ctx: dict, tache, dossier: str) -> None:
    print(titre_etape(8, TOTAL, "EXPORT POUR UNE IA : PLAN D'ARCHITECTURE + POIDS"))
    print(explication("""
        Tout ce qui a été découvert est sauvegardé dans un format documenté (docs/FORMAT_EXPORT.md) : le classement de
        toutes les fonctions, les réglages, l'architecture, les poids, l'historique, et un PLAN D'EXTENSION qui extrapole
        la loi d'échelle observée pour proposer des architectures 10×, 100×, 1000× et 1 000 000× plus grandes.
        Le fichier PROMPT_POUR_IA.md est prêt à être donné à une IA pour qu'elle construise le système géant."""))
    hist_m = ctx["hyper"].meilleur
    ctx["plan_extension"] = plan_extension(ctx["reseau"], ctx["journal_croissance"], ctx["donnees"].nb_exemples,
                                           ctx["reseau"].activation, hist_m, tache.conseils_extension())
    loi = ctx["plan_extension"]["loi_echelle_observee"]
    if loi:
        print(info(f"Loi d'échelle observée : {loi['formule']} (sur {loi['nb_points']} tailles de réseau)"))
    lignes = [[n["nom"], " → ".join(map(str, n["tailles"])), format_entier(n["nb_parametres"]),
               f"{n['perte_val_extrapolee']:.4g}" if n["perte_val_extrapolee"] else "-", format_entier(n["exemples_conseilles"])]
              for n in ctx["plan_extension"]["niveaux"]]
    print(tableau(["Palier", "Couches", "Paramètres", "Perte extrapolée", "Exemples conseillés"], lignes, "<<>>>",
                  titre="Plan d'extension vers une architecture géante"))
    chemins = exporter(ctx, dossier)
    ctx["chemins_export"] = chemins
    print(succes(f"Export terminé dans {dossier}/"))
    for nom, chemin in chemins.items():
        print(c(f"    {nom:<28}", "cyan_vif") + c(f"{os.path.getsize(chemin) / 1024:8.1f} Ko", "gris"))
    print(c(f"    {'journal_essais.csv':<28}", "cyan_vif") + c("chaque essai du banc", "gris"))
    print(c(f"    {'console.txt':<28}", "cyan_vif") + c("tout l'affichage de cette exécution", "gris"))
    print(info(f"Réutiliser ce modèle : python main.py --charger {dossier}"))


def executer_pipeline(tache, o: Options) -> dict:
    horodatage = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    dossier = os.path.join(o.dossier_export, f"{tache.id}_{horodatage}")
    os.makedirs(dossier, exist_ok=True)
    tee = Tee(sys.stdout, os.path.join(dossier, "console.txt"))
    sys.stdout = tee
    ctx: dict = {"tache": tache, "dossier": dossier}
    debut = time.perf_counter()
    try:
        print(titre_principal(f"MLalgo — {tache.nom}"))
        _etape1(tache, o, ctx)
        _etape2(o)
        _etape3(o, ctx, dossier)
        _etape4(o, ctx)
        _etape5(o, ctx)
        _etape6(o, ctx)
        _etape7(o, ctx, tache)
        _etape8(o, ctx, tache, dossier)
        jeu, modele = ctx["donnees"], ctx["modele"]
        sc = nom_score(jeu.type_tache)
        print(titre_principal("RÉSUMÉ"))
        print(tableau(["Élément", "Valeur"], [
            ["Tâche", tache.nom],
            ["Données", f"{format_entier(jeu.nb_exemples)} exemples, {jeu.nb_entrees} entrées"],
            ["Banc d'essai", f"{format_entier(ctx['banc'].nb_essais)} essais, {format_entier(ctx['banc'].debit_reel)} essais/s"],
            ["Fonction gagnante", f"{ctx['reseau'].activation} : {obtenir(ctx['reseau'].activation).formule}"],
            ["Architecture", " → ".join(map(str, modele.reseau.tailles))],
            ["Paramètres", format_entier(modele.reseau.nb_parametres)],
            [f"{sc} sur le test", format_score(jeu.type_tache, ctx["metriques"][f"{sc}_test"])],
            ["Durée totale", f"{time.perf_counter() - debut:.1f} s"],
            ["Export", dossier],
        ], "<<"))
    finally:
        sys.stdout = tee.flux
        tee.fermer()
    return ctx
