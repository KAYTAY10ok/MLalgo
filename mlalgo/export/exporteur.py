"""
EXPORT POUR UNE AUTRE IA : le « plan d'architecture » (blueprint).

Le but final du programme est de produire une BASE qu'une IA plus puissante
pourra transformer en système neuronal géant. On exporte donc, dans
``exports/<tache>_<date>/`` :

=========================  ===================================================================
Fichier                    Contenu
=========================  ===================================================================
``modele.json``            LE PLAN COMPLET (format MLALGO-BLUEPRINT v1, décrit dans
                           docs/FORMAT_EXPORT.md) : tâche, données, classement de TOUTES les
                           fonctions testées, hyperparamètres, architecture, journal de
                           croissance, historique d'entraînement, métriques, plan
                           d'extension, instructions pour l'IA, données de vérification.
``poids.npz``              Tous les poids et biais (format NumPy, W0, b0, W1, b1…).
``journal_essais.csv``     Chaque essai du banc, horodaté à la milliseconde.
``console.txt``            Tout ce qui s'est affiché pendant l'exécution (sans couleurs).
``PROMPT_POUR_IA.md``      Texte prêt à donner à une IA pour qu'elle passe à l'échelle.
``inference_numpy.py``     Script autonome (NumPy seul) pour utiliser le modèle partout.
``reconstruction_pytorch.py`` Reconstruit le réseau en PyTorch (GPU) + construit les
                           architectures agrandies du plan d'extension.
=========================  ===================================================================
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import platform

import numpy as np

from .. import __version__
from ..donnees.jeu_de_donnees import Normaliseur
from ..fonctions.catalogue import CATALOGUE, obtenir
from ..reseau.modele import ModeleComplet
from ..reseau.reseau import Reseau

FORMAT = "MLALGO-BLUEPRINT"
VERSION_FORMAT = "1.0"
MAX_POIDS_INLINE = 200_000

# Expressions NumPy de chaque fonction (pour le script d'inférence autonome).
NUMPY_EXPR = {
    "identite": "x",
    "heaviside": "(x > 0).astype(float)",
    "sigmoide": "0.5 * (1 + np.tanh(0.5 * x))",
    "tanh": "np.tanh(x)",
    "relu": "np.maximum(0, x)",
    "leaky_relu": "np.where(x > 0, x, 0.01 * x)",
    "relu6": "np.clip(x, 0, 6)",
    "elu": "np.where(x > 0, x, np.expm1(np.minimum(x, 0)))",
    "selu": "1.0507009873554805 * np.where(x > 0, x, 1.6732632423543772 * np.expm1(np.minimum(x, 0)))",
    "softplus": "np.logaddexp(0, x)",
    "gelu": "0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x * x * x)))",
    "swish": "x * 0.5 * (1 + np.tanh(0.5 * x))",
    "mish": "x * np.tanh(np.logaddexp(0, x))",
    "softsign": "x / (1 + np.abs(x))",
    "hard_tanh": "np.clip(x, -1, 1)",
    "arctan": "np.arctan(x)",
    "gaussienne": "np.exp(-x * x)",
    "sinus": "np.sin(x)",
    "cosinus": "np.cos(x)",
    "sinc": "np.sinc(x / np.pi)",
    "snake": "x + np.sin(x) ** 2",
    "carre": "x * x",
    "valeur_absolue": "np.abs(x)",
    "exponentielle": "np.exp(np.clip(x, -30, 30))",
    "symlog": "np.sign(x) * np.log1p(np.abs(x))",
    "bent_identity": "(np.sqrt(x * x + 1) - 1) / 2 + x",
    "lisht": "x * np.tanh(x)",
}


def _propre(obj):
    """Rend un objet sérialisable en JSON (NumPy -> Python, NaN/inf -> None)."""
    if isinstance(obj, dict):
        return {str(k): _propre(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_propre(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _propre(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def instructions_ia(ctx: dict) -> str:
    tache = ctx["tache"]
    return (
        f"Tu reçois le plan d'un réseau de neurones construit automatiquement par MLalgo pour la tâche « {tache.nom} » "
        f"(objectif : {tache.objectif}). Utilise-le comme BASE : (1) recharge les poids pour retrouver exactement le "
        f"comportement actuel (vérifie avec la section « verification ») ; (2) conserve la normalisation des données, la "
        f"fonction d'activation gagnante et les hyperparamètres ; (3) agrandis l'architecture palier par palier en suivant "
        f"« plan_extension » (croissance fonctionnelle de type Net2Net, connexions résiduelles au-delà de 6 couches) ; "
        f"(4) augmente les données en proportion (≈ 10 exemples par paramètre) ; (5) à chaque palier, compare la perte de "
        f"validation à la loi d'échelle extrapolée et arrête d'agrandir si le gain disparaît ; (6) adapte le type de réseau "
        f"à la modalité selon « conseils_specifiques_tache ». Aucune limite de taille n'est imposée : seules les ressources "
        f"de calcul et la qualité des données bornent l'architecture."
    )


def construire_blueprint(ctx: dict, inclure_poids: bool = True) -> dict:
    tache, jeu, p = ctx["tache"], ctx["donnees"], ctx["partition"]
    modele: ModeleComplet = ctx["modele"]
    reseau: Reseau = modele.reseau
    banc, hyper = ctx.get("banc"), ctx.get("hyper")
    archi = reseau.vers_dict(inclure_poids=inclure_poids and reseau.nb_parametres <= MAX_POIDS_INLINE)
    archi.update({"type": "perceptron_multicouche", "nb_parametres": reseau.nb_parametres,
                  "nb_neurones_caches": reseau.nb_neurones_caches, "nb_liaisons": reseau.nb_liaisons,
                  "sortie": "softmax" if jeu.type_tache == "classification" else "identite",
                  "perte": "entropie_croisee" if jeu.type_tache == "classification" else "mse"})
    X_verif = jeu.X[p.indices_test[:5]]
    bp = {
        "format": FORMAT,
        "version_format": VERSION_FORMAT,
        "cree_le": dt.datetime.now().isoformat(timespec="seconds"),
        "programme": {"nom": "MLalgo", "version": __version__, "python": platform.python_version(),
                      "numpy": np.__version__, "machine": platform.machine(), "systeme": platform.system()},
        "tache": {"id": tache.id, "nom": tache.nom, "objectif": tache.objectif, "description": tache.description,
                  "type": jeu.type_tache, "parametres": tache.parametres},
        "donnees": {
            "description": jeu.description, "nb_exemples": jeu.nb_exemples, "noms_entrees": jeu.noms_entrees,
            "nom_sortie": jeu.nom_sortie, "classes": jeu.classes,
            "normalisation_entrees": modele.norm_entrees.vers_dict(),
            "normalisation_sortie": modele.norm_sortie.vers_dict() if modele.norm_sortie else None,
            "partition": {"entrainement": len(p.X_train), "validation": len(p.X_val), "test": len(p.X_test)},
        },
        "banc_essai_fonctions": None if banc is None else {
            "methode": "neurone sonde (machine à apprentissage extrême) + réduction successive en 3 tours",
            "nb_essais": banc.nb_essais, "duree_ms": banc.duree_ms, "debit_essais_par_seconde": banc.debit_reel,
            "processus": banc.processus, "interrompu": banc.interrompu,
            "classement": banc.resume_fonctions(),
            "meilleurs_essais": banc.meilleurs_essais[:10],
        },
        "reglage_hyperparametres": None if hyper is None else {
            "methode": "recherche aléatoire avec entraînements courts", "nb_essais": len(hyper.essais),
            "duree_ms": hyper.duree_ms, "meilleur": hyper.meilleur, "essais": hyper.essais[:30],
        },
        "architecture": archi,
        "construction_progressive": {"limites": ctx["limites"].vers_dict(), "journal": ctx["journal_croissance"]},
        "entrainement": {"config": ctx["config_finale"].vers_dict(), "historique": ctx["historique"].vers_dict()},
        "metriques_test": ctx.get("metriques", {}),
        "resultat_tache": ctx.get("resultat_demo", {}),
        "poids": {"fichier": "poids.npz", "cles": "W{i} (entrées × sorties) et b{i} pour chaque couche i",
                  "inclus_dans_json": "W" in archi["couches"][0]},
        "plan_extension": ctx.get("plan_extension"),
        "verification": {"entrees_brutes": X_verif, "sorties_brutes_reseau": modele.sortie_brute(X_verif)},
        "catalogue_fonctions": {fid: {"nom": f.nom, "formule": f.formule, "derivee": f.derivee, "famille": f.famille,
                                      "pytorch": f.torch, "numpy": NUMPY_EXPR[fid]} for fid, f in CATALOGUE.items()},
        "instructions_ia": instructions_ia(ctx),
    }
    return _propre(bp)


def _script_numpy(activations: list[str], titre: str) -> str:
    defs = "\n".join(f'    "{a}": lambda x: {NUMPY_EXPR[a]},' for a in sorted(set(activations)))
    return f'''#!/usr/bin/env python3
"""
Inférence autonome du modèle « {titre} » exporté par MLalgo.
Seule dépendance : numpy. Les fichiers modele.json et poids.npz doivent être dans le même dossier.

Usage :
    python inference_numpy.py 1.2,3.4,5.6        # une ligne de valeurs (dans l'ordre des entrées)
    python inference_numpy.py lignes.csv         # un CSV de lignes de valeurs (sans la colonne cible)
    python inference_numpy.py --verifier         # vérifie que les calculs sont identiques à l'original
"""
import json
import os
import sys

import numpy as np

ICI = os.path.dirname(os.path.abspath(__file__))
ACTIVATIONS = {{
{defs}
}}


def charger():
    with open(os.path.join(ICI, "modele.json"), encoding="utf-8") as f:
        bp = json.load(f)
    poids = np.load(os.path.join(ICI, "poids.npz"))
    couches = [(poids[f"W{{i}}"], poids[f"b{{i}}"], c["activation"]) for i, c in enumerate(bp["architecture"]["couches"])]
    return bp, couches


def sortie_brute(X, bp, couches):
    norm = bp["donnees"]["normalisation_entrees"]
    A = (np.atleast_2d(np.asarray(X, dtype=float)) - np.array(norm["moyenne"])) / np.array(norm["ecart_type"])
    for W, b, act in couches:
        A = ACTIVATIONS[act](A @ W + b)
    return A


def predire(X, bp, couches):
    S = sortie_brute(X, bp, couches)
    if bp["tache"]["type"] == "classification":
        P = np.exp(S - S.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        classes = bp["donnees"]["classes"]
        return [(classes[int(k)], float(P[i, k])) for i, k in enumerate(P.argmax(axis=1))]
    ns = bp["donnees"]["normalisation_sortie"]
    return list(S[:, 0] * ns["ecart_type"][0] + ns["moyenne"][0])


if __name__ == "__main__":
    bp, couches = charger()
    if len(sys.argv) < 2:
        print(__doc__)
        print("Entrées attendues :", ", ".join(bp["donnees"]["noms_entrees"]))
        sys.exit(0)
    if sys.argv[1] == "--verifier":
        v = bp["verification"]
        ecart = np.abs(sortie_brute(v["entrees_brutes"], bp, couches) - np.array(v["sorties_brutes_reseau"])).max()
        print(f"Écart maximal avec le modèle d'origine : {{ecart:.3e}}", "✔" if ecart < 1e-6 else "✘")
        sys.exit(0 if ecart < 1e-6 else 1)
    if os.path.exists(sys.argv[1]):
        X = np.loadtxt(sys.argv[1], delimiter=",", ndmin=2)
    else:
        X = np.array([[float(v) for v in sys.argv[1].split(",")]])
    for resultat in predire(X, bp, couches):
        print(resultat)
'''


def _script_pytorch(activations: list[str], titre: str) -> str:
    defs = "\n".join(f'    "{a}": lambda x: {obtenir(a).torch},' for a in sorted(set(activations) | {"identite"}))
    return f'''#!/usr/bin/env python3
"""
Reconstruction PyTorch du modèle « {titre} » exporté par MLalgo — pour passer à l'échelle (GPU).

    pip install torch numpy
    python reconstruction_pytorch.py            # recharge le modèle et vérifie qu'il calcule pareil
    python reconstruction_pytorch.py --niveau 2 # construit l'architecture agrandie n°2 du plan d'extension

Les poids NumPy sont rangés (entrées × sorties) ; nn.Linear les range (sorties × entrées) : on transpose.
"""
import argparse
import json
import math
import os

import numpy as np
import torch
from torch import nn

ICI = os.path.dirname(os.path.abspath(__file__))
ACTIVATIONS = {{
{defs}
}}


class Activation(nn.Module):
    def __init__(self, nom):
        super().__init__()
        self.nom = nom
        self.fn = ACTIVATIONS[nom]

    def forward(self, x):
        return self.fn(x)

    def extra_repr(self):
        return self.nom


class ReseauMLalgo(nn.Module):
    """Perceptron multicouche ; ``residuel=True`` ajoute x + f(x) entre couches de même largeur (réseaux profonds)."""

    def __init__(self, tailles, activations, residuel=False, normalisation=False):
        super().__init__()
        self.lineaires = nn.ModuleList(nn.Linear(a, b) for a, b in zip(tailles[:-1], tailles[1:]))
        self.activations = nn.ModuleList(Activation(a) for a in activations)
        self.normes = nn.ModuleList(nn.LayerNorm(b) if normalisation and i < len(tailles) - 2 else nn.Identity()
                                    for i, b in enumerate(tailles[1:]))
        self.residuel = residuel

    def forward(self, x):
        for lin, act, norme in zip(self.lineaires, self.activations, self.normes):
            y = act(norme(lin(x)))
            x = x + y if self.residuel and y.shape == x.shape and act.nom != "identite" else y
        return x


def charger():
    with open(os.path.join(ICI, "modele.json"), encoding="utf-8") as f:
        bp = json.load(f)
    archi = bp["architecture"]
    modele = ReseauMLalgo(archi["tailles"], [c["activation"] for c in archi["couches"]])
    poids = np.load(os.path.join(ICI, "poids.npz"))
    with torch.no_grad():
        for i, lin in enumerate(modele.lineaires):
            lin.weight.copy_(torch.from_numpy(poids[f"W{{i}}"].T.copy()))
            lin.bias.copy_(torch.from_numpy(poids[f"b{{i}}"]))
    return bp, modele


def normaliser(bp, X):
    n = bp["donnees"]["normalisation_entrees"]
    return (torch.as_tensor(X, dtype=torch.float32) - torch.tensor(n["moyenne"], dtype=torch.float32)) / \\
        torch.tensor(n["ecart_type"], dtype=torch.float32)


def niveau_agrandi(bp, indice):
    """Construit (sans l'entraîner) l'architecture n°indice du plan d'extension."""
    niveau = bp["plan_extension"]["niveaux"][indice]
    activation = bp["architecture"]["couches"][0]["activation"]
    tailles = niveau["tailles"]
    return ReseauMLalgo(tailles, [activation] * (len(tailles) - 2) + ["identite"],
                        residuel=niveau["connexions_residuelles"], normalisation=niveau["normalisation"] != "aucune")


if __name__ == "__main__":
    parseur = argparse.ArgumentParser()
    parseur.add_argument("--niveau", type=int, default=None)
    args = parseur.parse_args()
    bp, modele = charger()
    print(modele)
    v = bp["verification"]
    with torch.no_grad():
        sortie = modele(normaliser(bp, v["entrees_brutes"])).numpy()
    ecart = np.abs(sortie - np.array(v["sorties_brutes_reseau"])).max()
    print(f"Vérification : écart maximal {{ecart:.2e}} (float32)", "✔" if ecart < 1e-3 else "✘")
    if args.niveau is not None:
        grand = niveau_agrandi(bp, args.niveau)
        n = sum(p.numel() for p in grand.parameters())
        print(grand)
        print(f"Architecture agrandie : {{n:,}} paramètres — à entraîner sur GPU avec beaucoup plus de données.")
'''


def _prompt(bp: dict, dossier: str) -> str:
    banc = bp.get("banc_essai_fonctions") or {}
    classement = banc.get("classement", [])[:10]
    lignes_banc = "\n".join(
        f"| {f['rang']} | {f['id']} | {f['formule']} | {f['essais']} | {f['score_robuste']} | {f['temps_moyen_ms']} |"
        for f in classement)
    plan = bp.get("plan_extension") or {}
    lignes_plan = "\n".join(f"| {n['nom']} | {n['tailles']} | {n['nb_parametres']:,} | {n['exemples_conseilles']:,} |"
                            for n in plan.get("niveaux", []))
    conseils = "\n".join(f"- {c}" for c in plan.get("conseils_specifiques_tache", []))
    principes = "\n".join(f"- {c}" for c in plan.get("principes", []))
    archi = bp["architecture"]
    return f"""# Mission pour une IA : transformer cette base en système neuronal à grande échelle

## Contexte
Ce dossier a été produit par **MLalgo**, un programme qui (1) teste un tableau de {len(bp['catalogue_fonctions'])} fonctions
mathématiques sur les données, (2) règle les hyperparamètres, (3) fait pousser un réseau de neurones neurone par neurone,
(4) l'entraîne et l'évalue.

- **Tâche** : {bp['tache']['nom']} — {bp['tache']['objectif']}
- **Type** : {bp['tache']['type']}
- **Données** : {bp['donnees']['description']}
- **Architecture obtenue** : tailles {archi['tailles']}, activation `{archi['couches'][0]['activation']}`,
  {archi['nb_parametres']:,} paramètres
- **Métriques sur le test** : `{json.dumps(bp.get('metriques_test', {}), ensure_ascii=False)[:400]}`

## Fichiers
- `modele.json` : plan complet (format {FORMAT} v{VERSION_FORMAT}, voir la documentation du format)
- `poids.npz` : poids `W{{i}}` (entrées × sorties) et biais `b{{i}}`
- `journal_essais.csv` : tous les essais du banc de fonctions (horodatés en ms)
- `inference_numpy.py` : inférence autonome ; `reconstruction_pytorch.py` : version PyTorch + architectures agrandies

## Classement des fonctions (banc d'essai, top 10)
| Rang | Fonction | Formule | Essais | Score robuste | Temps moyen (ms) |
|---|---|---|---|---|---|
{lignes_banc}

## Plan d'extension proposé
Loi d'échelle observée : `{(plan.get('loi_echelle_observee') or {}).get('formule', 'non estimable (trop peu de points)')}`

| Palier | Tailles des couches | Paramètres | Exemples conseillés |
|---|---|---|---|
{lignes_plan}

### Principes
{principes}

### Conseils propres à cette tâche
{conseils}

## Ce que tu dois faire
{bp['instructions_ia']}

Étapes concrètes :
1. Lis `modele.json`, recharge les poids et vérifie que tu retrouves `verification.sorties_brutes_reseau`.
2. Reproduis la normalisation des entrées (`donnees.normalisation_entrees`) à l'identique.
3. Construis le palier ×10, initialise-le à partir des poids actuels (croissance fonctionnelle), entraîne, mesure.
4. Continue palier par palier tant que la perte de validation baisse comme prévu ; sinon, travaille d'abord les données.
5. Documente chaque palier dans le même format (journal de croissance) pour garder la traçabilité.
"""


def exporter(ctx: dict, dossier: str) -> dict:
    """Écrit tous les fichiers d'export et renvoie leurs chemins."""
    os.makedirs(dossier, exist_ok=True)
    modele: ModeleComplet = ctx["modele"]
    reseau = modele.reseau
    bp = construire_blueprint(ctx)
    chemins = {}
    chemins["modele.json"] = os.path.join(dossier, "modele.json")
    with open(chemins["modele.json"], "w", encoding="utf-8") as f:
        json.dump(bp, f, ensure_ascii=False, indent=1)
    chemins["poids.npz"] = os.path.join(dossier, "poids.npz")
    np.savez_compressed(chemins["poids.npz"], **{f"W{i}": c.W for i, c in enumerate(reseau.couches)},
                        **{f"b{i}": c.b for i, c in enumerate(reseau.couches)})
    activations = [c.activation for c in reseau.couches]
    titre = ctx["tache"].nom
    for nom, contenu in (("inference_numpy.py", _script_numpy(activations, titre)),
                         ("reconstruction_pytorch.py", _script_pytorch(activations, titre)),
                         ("PROMPT_POUR_IA.md", _prompt(bp, dossier))):
        chemins[nom] = os.path.join(dossier, nom)
        with open(chemins[nom], "w", encoding="utf-8") as f:
            f.write(contenu)
    return chemins


def charger_modele(chemin: str) -> tuple[ModeleComplet, dict]:
    """Recharge un modèle exporté (chemin vers modele.json ou vers son dossier)."""
    if os.path.isdir(chemin):
        chemin = os.path.join(chemin, "modele.json")
    with open(chemin, encoding="utf-8") as f:
        bp = json.load(f)
    if bp.get("format") != FORMAT:
        raise ValueError("Ce fichier n'est pas un plan MLalgo.")
    poids = np.load(os.path.join(os.path.dirname(chemin), "poids.npz"))
    couches = bp["architecture"]["couches"]
    reseau = Reseau.depuis_poids([c["activation"] for c in couches],
                                 [(poids[f"W{i}"], poids[f"b{i}"]) for i in range(len(couches))], bp["tache"]["type"])
    d = bp["donnees"]
    modele = ModeleComplet(reseau, Normaliseur.depuis_dict(d["normalisation_entrees"]),
                           Normaliseur.depuis_dict(d["normalisation_sortie"]) if d["normalisation_sortie"] else None,
                           bp["tache"]["type"], d["classes"], d["noms_entrees"], d["nom_sortie"])
    return modele, bp
