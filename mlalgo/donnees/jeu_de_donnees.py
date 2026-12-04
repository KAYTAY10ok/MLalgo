"""
Les DONNÉES : le « tableau » à partir duquel tout est appris.

VOCABULAIRE
-----------
* Un **exemple** = une ligne du tableau (une annonce, une image, un état du jeu…).
* Les **entrées** (ou caractéristiques, *features*) = les colonnes qu'on donne au
  réseau : X, une matrice de forme (nombre_d_exemples, nombre_d_entrees).
* La **cible** (*target*) = la colonne à prédire : y.
* **Régression** : la cible est un nombre continu (un prix, un score, f(x)).
* **Classification** : la cible est une catégorie (un chiffre 0-9, sauter/attendre).

LES TROIS PARTIES DES DONNÉES
-----------------------------
On découpe toujours les exemples en trois paquets disjoints :

* **entraînement** (~70 %) : le réseau apprend dessus ;
* **validation** (~15 %) : sert à choisir la fonction, les hyperparamètres,
  la taille du réseau et le moment d'arrêter (sans jamais apprendre dessus) ;
* **test** (~15 %) : n'est regardé qu'à la toute fin, pour une note honnête.

Si on évaluait sur les exemples d'entraînement, un réseau qui apprend par cœur
aurait 100 % sans rien comprendre : c'est le **surapprentissage**.

NORMALISATION
-------------
Les entrées ont des échelles très différentes (un prix en euros ~ 1000, une
note ~ 4). On les ramène toutes à moyenne 0 et écart-type 1 :
``x_norm = (x - moyenne) / ecart_type``. Les moyennes et écarts-types sont
calculés UNIQUEMENT sur l'entraînement (sinon on « triche » en regardant le test).
"""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Normaliseur:
    """Centre-réduit des colonnes : (x - moyenne) / écart-type."""

    moyenne: np.ndarray | None = None
    ecart_type: np.ndarray | None = None

    def ajuster(self, X: np.ndarray) -> "Normaliseur":
        X = np.asarray(X, dtype=float)
        self.moyenne = X.mean(axis=0)
        ecart = X.std(axis=0)
        # Une colonne constante a un écart-type nul : on évite la division par 0.
        self.ecart_type = np.where(ecart < 1e-12, 1.0, ecart)
        return self

    def transformer(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=float) - self.moyenne) / self.ecart_type

    def inverse(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=float) * self.ecart_type + self.moyenne

    def vers_dict(self) -> dict:
        return {"moyenne": np.atleast_1d(self.moyenne).tolist(), "ecart_type": np.atleast_1d(self.ecart_type).tolist()}

    @classmethod
    def depuis_dict(cls, d: dict) -> "Normaliseur":
        return cls(np.asarray(d["moyenne"], dtype=float), np.asarray(d["ecart_type"], dtype=float))


@dataclass
class Partition:
    """Les trois paquets d'exemples, déjà normalisés et prêts pour le réseau."""

    X_train: np.ndarray
    Y_train: np.ndarray       # cible au format réseau : one-hot (classification) ou colonne normalisée
    y_train: np.ndarray       # cible « lisible » : indices de classes ou valeurs normalisées
    X_val: np.ndarray
    Y_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    Y_test: np.ndarray
    y_test: np.ndarray
    norm_entrees: Normaliseur
    norm_sortie: Normaliseur | None
    indices_test: np.ndarray  # positions des exemples de test dans le jeu d'origine

    @property
    def n_entrees(self) -> int:
        return self.X_train.shape[1]

    @property
    def n_sorties(self) -> int:
        return self.Y_train.shape[1]


@dataclass
class JeuDeDonnees:
    """Un tableau de données complet + sa description."""

    nom: str
    X: np.ndarray
    y: np.ndarray
    type_tache: str                      # "regression" ou "classification"
    noms_entrees: list[str]
    nom_sortie: str
    classes: list[str] | None = None     # noms des catégories (classification)
    description: str = ""
    meta: dict = field(default_factory=dict)  # informations propres à la tâche

    def __post_init__(self):
        self.X = np.asarray(self.X, dtype=float)
        if self.X.ndim == 1:
            self.X = self.X[:, None]
        if self.type_tache == "classification":
            self.y = np.asarray(self.y).astype(int)
            if self.classes is None:
                self.classes = [str(k) for k in range(int(self.y.max()) + 1)]
        else:
            self.y = np.asarray(self.y, dtype=float)
        if len(self.noms_entrees) != self.X.shape[1]:
            self.noms_entrees = [f"x{i + 1}" for i in range(self.X.shape[1])]

    @property
    def nb_exemples(self) -> int:
        return self.X.shape[0]

    @property
    def nb_entrees(self) -> int:
        return self.X.shape[1]

    @property
    def nb_sorties(self) -> int:
        return len(self.classes) if self.type_tache == "classification" else 1

    def partitionner(self, fractions=(0.7, 0.15, 0.15), graine: int = 0) -> Partition:
        """Mélange les exemples puis les répartit en entraînement / validation / test."""
        rng = np.random.default_rng(graine)
        n = self.nb_exemples
        ordre = rng.permutation(n)
        n_tr = max(1, int(round(fractions[0] * n)))
        n_va = max(1, int(round(fractions[1] * n)))
        i_tr, i_va, i_te = ordre[:n_tr], ordre[n_tr:n_tr + n_va], ordre[n_tr + n_va:]
        if len(i_te) == 0:  # très petit tableau : on réutilise la validation pour le test
            i_te = i_va
        norm_x = Normaliseur().ajuster(self.X[i_tr])
        Xn = norm_x.transformer(self.X)
        if self.type_tache == "classification":
            k = len(self.classes)
            Y = np.eye(k)[self.y]          # encodage « one-hot » : la classe 3 devient [0,0,0,1,0,...]
            yl = self.y
            norm_y = None
        else:
            norm_y = Normaliseur().ajuster(self.y[i_tr, None])
            Y = norm_y.transformer(self.y[:, None])
            yl = Y[:, 0]
        return Partition(Xn[i_tr], Y[i_tr], yl[i_tr], Xn[i_va], Y[i_va], yl[i_va], Xn[i_te], Y[i_te], yl[i_te],
                         norm_x, norm_y, i_te)

    def statistiques(self) -> list[list[str]]:
        """Résumé colonne par colonne (min, moyenne, max, écart-type)."""
        lignes = []
        for j, nom in enumerate(self.noms_entrees):
            col = self.X[:, j]
            lignes.append([nom, f"{col.min():.4g}", f"{col.mean():.4g}", f"{col.max():.4g}", f"{col.std():.4g}"])
        return lignes


def detecter_type(y: np.ndarray, max_classes: int = 30) -> str:
    """Devine si une colonne cible est une classification ou une régression.

    Règle simple : des valeurs toutes entières et peu nombreuses => classification.
    """
    y = np.asarray(y, dtype=float)
    valeurs = np.unique(y)
    if np.allclose(valeurs, np.round(valeurs)) and len(valeurs) <= max_classes and len(valeurs) < max(3, len(y) // 3):
        return "classification"
    return "regression"


def _est_nombre(texte: str) -> bool:
    try:
        float(texte.replace(",", "."))
        return True
    except ValueError:
        return False


def lire_tableau_texte(contenu: str, colonne_cible: str | int = -1, nom: str = "tableau",
                       type_force: str | None = None) -> JeuDeDonnees:
    """Transforme un texte au format CSV (virgule, point-virgule ou tabulation) en JeuDeDonnees.

    * La première ligne est un en-tête si elle contient du texte non numérique.
    * Les colonnes non numériques des ENTRÉES sont encodées en « one-hot »
      (une colonne 0/1 par valeur possible).
    * Si la colonne cible n'est pas numérique, c'est une classification.
    """
    echantillon = contenu[:4096]
    try:
        dialecte = csv.Sniffer().sniff(echantillon, delimiters=",;\t")
        separateur = dialecte.delimiter
    except csv.Error:
        separateur = ";" if echantillon.count(";") > echantillon.count(",") else ","
    lignes = [l for l in csv.reader(io.StringIO(contenu), delimiter=separateur) if any(c.strip() for c in l)]
    if not lignes:
        raise ValueError("Le tableau est vide.")
    if not all(_est_nombre(c) for c in lignes[0] if c.strip()):
        entetes, lignes = [c.strip() for c in lignes[0]], lignes[1:]
    else:
        entetes = [f"col{i + 1}" for i in range(len(lignes[0]))]
    n_col = len(entetes)
    lignes = [l + [""] * (n_col - len(l)) for l in lignes]
    if isinstance(colonne_cible, str) and not colonne_cible.lstrip("-").isdigit():
        if colonne_cible not in entetes:
            raise ValueError(f"Colonne cible « {colonne_cible} » introuvable. Colonnes : {entetes}")
        j_cible = entetes.index(colonne_cible)
    else:
        j_cible = int(colonne_cible) % n_col

    colonnes_x, noms_x = [], []
    for j in range(n_col):
        if j == j_cible:
            continue
        valeurs = [l[j].strip() for l in lignes]
        if all(_est_nombre(v) for v in valeurs if v):
            num = np.array([float(v.replace(",", ".")) if v else np.nan for v in valeurs])
            moyenne = np.nanmean(num) if np.isfinite(num).any() else 0.0
            colonnes_x.append(np.where(np.isfinite(num), num, moyenne))  # trou => moyenne
            noms_x.append(entetes[j])
        else:
            for modalite in sorted(set(valeurs)):
                colonnes_x.append(np.array([1.0 if v == modalite else 0.0 for v in valeurs]))
                noms_x.append(f"{entetes[j]}={modalite}")
    X = np.column_stack(colonnes_x) if colonnes_x else np.zeros((len(lignes), 1))

    brut_y = [l[j_cible].strip() for l in lignes]
    if all(_est_nombre(v) for v in brut_y):
        y_num = np.array([float(v.replace(",", ".")) for v in brut_y])
        type_tache = type_force or detecter_type(y_num)
        if type_tache == "classification":
            valeurs = sorted(set(y_num.tolist()))
            classes = [f"{v:g}" for v in valeurs]
            y = np.array([valeurs.index(v) for v in y_num])
        else:
            classes, y = None, y_num
    else:
        type_tache = "classification"
        classes = sorted(set(brut_y))
        y = np.array([classes.index(v) for v in brut_y])
    return JeuDeDonnees(nom, X, y, type_tache, noms_x, entetes[j_cible], classes,
                        description=f"Tableau importé ({len(lignes)} lignes, {X.shape[1]} entrées).")


def charger_csv(chemin: str, colonne_cible: str | int = -1, type_force: str | None = None) -> JeuDeDonnees:
    with open(chemin, encoding="utf-8-sig") as f:
        contenu = f.read()
    import os
    return lire_tableau_texte(contenu, colonne_cible, nom=os.path.basename(chemin), type_force=type_force)
