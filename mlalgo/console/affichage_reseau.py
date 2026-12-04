"""
Visualisation du réseau dans la console : schéma des couches, fiches des
neurones, liaisons, poids (cartes de chaleur et histogrammes).
"""
from __future__ import annotations

import numpy as np

from ..fonctions.catalogue import obtenir
from .graphiques import carte_chaleur, juxtaposer, sparkline
from .style import ajuster, c, car, format_entier, format_nombre, largeur_terminal
from .tableau import tableau


def _colonne_neurones(titre: str, n: int, symbole: str, couleur: str, max_affiches: int, etiquettes=None) -> list[str]:
    lignes = [c(titre, "gras"), c(f"({format_entier(n)})", "gris")]
    affiches = min(n, max_affiches)
    for j in range(affiches):
        if affiches < n and j == affiches - 1:
            lignes.append(c(car("⋮", ":") + f" +{format_entier(n - affiches + 1)}", "gris"))
            break
        etiquette = f" {etiquettes[j]}" if etiquettes and j < len(etiquettes) else ""
        lignes.append(c(symbole, couleur) + c(etiquette[:14], "gris"))
    return lignes


def schema_reseau(reseau, noms_entrees=None, noms_sorties=None, max_affiches: int = 9) -> str:
    """Schéma en colonnes : entrées ─► couches cachées ─► sorties, avec le nombre de liaisons."""
    colonnes = [_colonne_neurones("Entrées", reseau.tailles[0], car("●", "o"), "jaune_vif", max_affiches, noms_entrees)]
    for i, couche in enumerate(reseau.couches):
        fleche = ["", "", "", c(car("══►", "==>"), "gris"),
                  c(format_entier(couche.W.size), "cyan"), c("liaisons", "gris")]
        colonnes.append("\n".join(fleche))
        if i < len(reseau.couches) - 1:
            colonnes.append("\n".join(_colonne_neurones(f"Couche {i + 1}", couche.n_sorties, car("◯", "O"), "cyan_vif",
                                                        max_affiches) + [c(couche.activation, "magenta_vif")]))
        else:
            sortie = "softmax" if reseau.type_tache == "classification" else "identité"
            colonnes.append("\n".join(_colonne_neurones("Sortie", couche.n_sorties, car("◉", "@"), "vert_vif",
                                                        max_affiches, noms_sorties) + [c(sortie, "magenta_vif")]))
    blocs = [col if isinstance(col, str) else "\n".join(col) for col in colonnes]
    texte = juxtaposer(blocs, espace=2)
    pied = (f"{c('Total', 'gras')} : {format_entier(reseau.nb_neurones_caches)} neurones cachés, "
            f"{format_entier(reseau.nb_liaisons)} liaisons (poids), {format_entier(reseau.nb_parametres)} paramètres "
            f"(poids + biais), {reseau.nb_couches_cachees} couche(s) cachée(s)")
    return texte + "\n" + pied


def carte_neurone(reseau, indice_couche: int, j: int, noms_entrees=None, titre: str | None = None) -> str:
    """Fiche détaillée d'un neurone : activation, biais, liaisons entrantes et sortantes."""
    info = reseau.neurone(indice_couche, j)
    w = info["poids_entrants"]
    fn = obtenir(info["activation"])
    plus_fort = int(np.argmax(np.abs(w)))
    nom_fort = noms_entrees[plus_fort] if (indice_couche == 0 and noms_entrees and plus_fort < len(noms_entrees)) \
        else f"neurone {plus_fort + 1} de la couche {indice_couche}" if indice_couche > 0 else f"entrée {plus_fort + 1}"
    entete = titre or f"Neurone C{indice_couche + 1}·N{j + 1}"
    lignes = [
        c(car("✚ ", "+ ") + entete, "vert_vif", "gras")
        + c(f"  │ activation {fn.nom} │ biais {info['biais']:+.4f} │ {len(w)} liaisons entrantes", "gris"),
        f"    poids entrants  {c(sparkline(w, 48), 'cyan_vif')}  min {format_nombre(w.min(), 3)}  "
        f"max {format_nombre(w.max(), 3)}  plus forte : {nom_fort} ({w[plus_fort]:+.3f})",
    ]
    if info["poids_sortants"] is not None:
        ws = info["poids_sortants"]
        lignes.append(f"    poids sortants  {c(sparkline(ws, 48), 'magenta_vif')}  {len(ws)} liaisons, "
                      f"|moyenne| {np.abs(ws).mean():.2e}")
    return "\n".join(lignes)


def resume_poids(reseau) -> str:
    """Tableau : une ligne par couche avec les statistiques de ses poids."""
    lignes = []
    for i, couche in enumerate(reseau.couches):
        W = couche.W
        role = f"cachée {i + 1}" if i < len(reseau.couches) - 1 else "sortie"
        lignes.append([role, f"{couche.n_entrees}×{couche.n_sorties}", couche.activation, format_entier(W.size),
                       f"{W.min():+.3f}", f"{W.max():+.3f}", f"{W.mean():+.4f}", f"{W.std():.4f}",
                       sparkline(np.histogram(W, bins=16)[0])])
    return tableau(["Couche", "Forme", "Activation", "Liaisons", "Min", "Max", "Moyenne", "Écart-type", "Distribution"],
                   lignes, "<<<>>>>>< ", titre="Poids de chaque couche")


def cartes_chaleur(reseau, max_couches: int = 4) -> str:
    """Matrices de poids en couleur (vert = positif, rouge = négatif)."""
    largeur = largeur_terminal()
    blocs = []
    for i, couche in enumerate(reseau.couches[:max_couches]):
        titre = c(f"W{i + 1} ({couche.n_entrees}×{couche.n_sorties})", "gras")
        # Affiché transposé : une ligne par neurone, une colonne par liaison entrante.
        blocs.append(titre + "\n" + carte_chaleur(couche.W.T, max_lignes=10, max_colonnes=min(40, largeur // 3)))
    return juxtaposer(blocs, espace=4)


def tableau_croissance(journal: list[dict], type_tache: str) -> str:
    from ..reseau.metriques import format_score
    lignes = []
    for e in journal:
        etat = c("gardé ✔", "vert_vif") if e["accepte"] else c("rejeté ✘", "rouge")
        lignes.append([e["etape"], e["action"], " → ".join(map(str, e["tailles"][1:-1])), format_entier(e["nb_parametres"]),
                       f"{e['perte_val']:.5f}", format_score(type_tache, e["score_val"]), f"{e['duree_ms']:.0f}", etat])
    return tableau(["Étape", "Action", "Couches cachées", "Paramètres", "Perte val.", "Score val.", "Durée (ms)", "Décision"],
                   lignes, "><<>>>><", titre="Journal de la construction progressive")


def ligne_architecture(reseau) -> str:
    return ajuster(c(reseau.description(), "cyan"), largeur_terminal())
