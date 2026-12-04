# Format d'export `MLALGO-BLUEPRINT` — version 1.0

Ce document décrit précisément ce que MLalgo écrit dans `exports/<tâche>_<AAAAMMJJ_HHMMSS>/`, pour qu'un humain **ou une IA** puisse recharger le réseau à l'identique, comprendre comment il a été obtenu, puis l'agrandir.

Code de référence : `mlalgo/export/exporteur.py` (écriture et rechargement) et `mlalgo/export/plan_extension.py` (plan d'extension).

## Fichiers du dossier

| Fichier | Format | Rôle |
|---|---|---|
| `modele.json` | JSON UTF-8 | Le plan complet, décrit ci-dessous |
| `poids.npz` | NumPy compressé | Les poids : `W0, b0, W1, b1, …` (source de vérité pour les poids) |
| `journal_essais.csv` | CSV | Une ligne par essai du banc de fonctions |
| `console.txt` | Texte | Tout l'affichage de l'exécution, sans codes couleur |
| `PROMPT_POUR_IA.md` | Markdown | Mission rédigée pour une IA, générée à partir de `modele.json` |
| `inference_numpy.py` | Python | Inférence autonome (NumPy seul) |
| `reconstruction_pytorch.py` | Python | Reconstruction PyTorch + architectures agrandies |

## Le calcul que décrit le plan

Pour une ligne d'entrée brute `x` (valeurs dans l'ordre de `donnees.noms_entrees`) :

```
a₀ = (x - normalisation_entrees.moyenne) / normalisation_entrees.ecart_type
pour chaque couche i = 0 … n-1 :
    aᵢ₊₁ = activationᵢ( aᵢ · Wᵢ + bᵢ )        Wᵢ a la forme (entrées × sorties)
sortie brute s = aₙ
```

- **Classification** (`tache.type = "classification"`) : la dernière couche a l'activation `identite` ; les probabilités sont `softmax(s)` et la classe prédite est `donnees.classes[argmax(s)]`. Perte : entropie croisée.
- **Régression** (`"regression"`) : une seule sortie ; la valeur prédite est `s · normalisation_sortie.ecart_type + normalisation_sortie.moyenne`. Perte : erreur quadratique moyenne sur la cible normalisée.

Les colonnes texte d'un CSV ont été encodées en indicatrices (one-hot) **avant** la normalisation : `noms_entrees` contient alors des noms de la forme `colonne=valeur`.

Attention : PyTorch range les poids d'une couche `nn.Linear` en (sorties × entrées). Il faut donc transposer `Wᵢ` (le script `reconstruction_pytorch.py` le fait).

## `modele.json` : les sections

Les nombres non finis (NaN, infini) sont écrits `null`. Les clés sont en français, sans accents dans les noms de clés (sauf les métriques, voir plus bas).

### En-tête

| Clé | Type | Description |
|---|---|---|
| `format` | chaîne | Toujours `"MLALGO-BLUEPRINT"` (sert à reconnaître le fichier) |
| `version_format` | chaîne | `"1.0"` |
| `cree_le` | chaîne | Date ISO 8601 locale, à la seconde |
| `programme` | objet | `nom`, `version`, versions de `python` et `numpy`, `machine`, `systeme` |

### `tache`

| Clé | Description |
|---|---|
| `id` | `sauteur`, `annonces`, `maths`, `manuscrit`, `csv` ou `tableau` |
| `nom`, `objectif`, `description` | Textes lisibles |
| `type` | `"classification"` ou `"regression"` |
| `parametres` | Réglages propres à la tâche (expression et domaine pour `maths`, chemin et colonne cible pour `csv`, contenu du tableau pour `tableau`…) |

### `donnees`

| Clé | Description |
|---|---|
| `description`, `nb_exemples` | Origine et taille du jeu de données |
| `noms_entrees` | Liste ordonnée des colonnes d'entrée |
| `nom_sortie` | Nom de la colonne cible |
| `classes` | Liste des classes (indice = numéro de sortie), ou `null` en régression |
| `normalisation_entrees` | `{"moyenne": [...], "ecart_type": [...]}`, une valeur par entrée, calculées **sur l'entraînement seulement** (un écart-type nul est remplacé par 1) |
| `normalisation_sortie` | Même forme avec une valeur, ou `null` en classification |
| `partition` | Nombre d'exemples en `entrainement`, `validation`, `test` (70 / 15 / 15 %) |

### `banc_essai_fonctions` (ou `null`)

Le concours entre les fonctions du catalogue (étape 3).

| Clé | Description |
|---|---|
| `methode` | Rappel de la méthode (neurone sonde + réduction successive en 3 tours) |
| `nb_essais`, `duree_ms`, `debit_essais_par_seconde`, `processus`, `interrompu` | Bilan d'exécution |
| `classement` | **Toutes** les fonctions testées, de la meilleure à la moins bonne |
| `meilleurs_essais` | Les 10 meilleurs essais individuels |

Chaque entrée de `classement` :

| Clé | Description |
|---|---|
| `rang`, `id`, `nom`, `formule`, `derivable` | Identité de la fonction |
| `essais`, `echecs` | Nombre d'essais, et d'essais ayant échoué (calcul non fini) |
| `score_robuste` | Moyenne des 3 meilleurs essais : **critère du classement** |
| `meilleur_score`, `score_moyen`, `score_median` | Autres statistiques des scores |
| `temps_moyen_ms`, `temps_total_ms` | Coût de calcul |
| `meilleurs_parametres` | Les paramètres du meilleur essai de cette fonction |

Le **score** d'un essai est l'exactitude de validation (classification, entre 0 et 1) ou le R² de validation (régression, borné en bas à -10).

Chaque entrée de `meilleurs_essais` : `num` (numéro d'essai), `tour` (1, 2 ou 3), `fonction`, `echelle` (multiplicateur des poids aléatoires), `biais` (amplitude des biais aléatoires), `neurones` (taille de la couche sonde), `lambda` (régularisation de la régression ridge), `graine`, `score`, `duree_ms` (durée de l'essai), `t_ms` (instant de fin depuis le début du banc).

### `reglage_hyperparametres` (ou `null`)

| Clé | Description |
|---|---|
| `methode`, `nb_essais`, `duree_ms` | Recherche aléatoire avec entraînements courts |
| `meilleur` | L'essai retenu (plus petite perte de validation) |
| `essais` | Les 30 meilleurs essais, triés |

Champs d'un essai : `fonction`, `optimiseur` (`sgd`, `momentum`, `rmsprop`, `adam`), `taux` (taux d'apprentissage), `taille_lot`, `neurones`, `l2`, `init` (`auto` = méthode conseillée par le catalogue, `sonde` = échelle trouvée par le banc), `echelle`, `graine`, `perte_val`, `score`, `diverge`, `epoques_faites`, `duree_ms`, `num`, `t_ms`.

### `architecture`

| Clé | Description |
|---|---|
| `type` | `"perceptron_multicouche"` |
| `type_tache` | Comme `tache.type` |
| `tailles` | Nombre de neurones par couche, entrée et sortie comprises, par exemple `[42, 16, 16, 2]` |
| `nb_parametres`, `nb_neurones_caches`, `nb_liaisons` | Comptes (une liaison = un poids entre deux neurones) |
| `sortie` | `"softmax"` ou `"identite"` (transformation appliquée à la sortie brute) |
| `perte` | `"entropie_croisee"` ou `"mse"` |
| `couches` | Liste ordonnée des couches |

Chaque couche : `indice`, `type` (`"dense"`), `entrees`, `sorties`, `activation` (identifiant du catalogue), `activation_formule`, `init`, `nb_parametres`, `role` (`"cachee"` ou `"sortie"`), et `W` (liste de listes, entrées × sorties) et `b` (liste) **si** le réseau a au plus 200 000 paramètres. Au-delà, les poids ne sont que dans `poids.npz` (`poids.inclus_dans_json` vaut alors `false`).

### `construction_progressive`

| Clé | Description |
|---|---|
| `limites` | Réglages de croissance : `mode` (`auto`, `rapide`, `geant`, `personnalise`), `max_couches`, `max_neurones_par_couche`, `max_parametres` (`null` = pas de limite), `patience`, `tolerance`, `fraction_ram`, `epoques_par_etape`, `max_neurones_detailles` |
| `journal` | Une entrée par tentative de croissance |

Entrée du journal : `etape`, `action` (par exemple `"création (1 neurone)"`, `"élargir C1 +2"`, `"nouvelle couche C2"`), `tailles`, `nb_parametres`, `perte_val`, `score_val`, `accepte` (la croissance a-t-elle battu le témoin ?), `duree_ms`.

### `entrainement`

| Clé | Description |
|---|---|
| `config` | `taux`, `optimiseur`, `taille_lot`, `epoques`, `l2`, `patience` (arrêt précoce), `ecretage` (norme maximale du gradient), `decroissance` (le taux est multiplié par 1 - decroissance à chaque époque), `graine` |
| `historique` | Listes `perte_train`, `perte_val`, `score_val` (une valeur par époque), `meilleure_epoque` (à partir de 0), `meilleure_perte_val`, `duree_s`, `interrompu`, `diverge` |

Les poids exportés sont ceux de la **meilleure époque** de validation.

### `metriques_test` et `resultat_tache`

`metriques_test` : `perte_test`, `perte_validation`, `nb_epoques`, et le score principal sous le nom `exactitude_test` (classification) ou `R²_test` (régression).

`resultat_tache` : ce que la démonstration de l'étape 7 a mesuré, différent selon la tâche, par exemple `exactitude`, `f1_macro`, `matrice_confusion` (lignes = vraie classe, colonnes = classe prédite), `r2`, `mae`, `rmse`, ou des résultats propres (parties gagnées au jeu, corrélation de classement des annonces, lecture de page…).

### `poids`

`fichier` (`"poids.npz"`), `cles` (rappel du nommage), `inclus_dans_json` (booléen).

### `plan_extension`

| Clé | Description |
|---|---|
| `loi_echelle_observee` | `{"alpha", "a", "nb_points", "formule"}` : ajustement `perte ≈ a · P^(-alpha)` sur les étapes acceptées de la construction, ou `null` s'il y a moins de deux tailles différentes |
| `base` | `tailles`, `nb_parametres`, `activation`, `nb_exemples` du réseau exporté |
| `niveaux` | Les paliers ×10, ×100, ×1 000 et géant ×1 000 000 |
| `principes` | Règles générales pour passer à l'échelle |
| `conseils_specifiques_tache` | Conseils propres à la tâche (par exemple : vision par pixels et réseau convolutif pour le jeu) |

Chaque niveau : `nom`, `tailles` (la largeur est choisie pour que le **vrai** nombre de paramètres soit le plus proche du facteur visé ; au-delà de 64 neurones, multiples de 64), `nb_parametres`, `perte_val_extrapolee` (prédiction de la loi d'échelle, ou `null`), `exemples_conseilles` (10 par paramètre), `taux_apprentissage_conseille` (taux actuel × √(largeur actuelle / nouvelle largeur)), `connexions_residuelles` et `normalisation` (`"LayerNorm"` au-delà de 6 couches cachées), `memoire_poids_float32` (octets).

### `verification`

`entrees_brutes` : 5 lignes du jeu de test, **non normalisées**. `sorties_brutes_reseau` : la sortie brute `s` du réseau d'origine pour chacune. Toute réimplémentation doit retrouver ces valeurs (écart inférieur à 1e-6 en float64, à 1e-3 en float32).

### `catalogue_fonctions`

Pour chacune des 27 fonctions du catalogue : `nom`, `formule`, `derivee`, `famille`, `pytorch` (expression en fonction du tenseur `x`) et `numpy` (expression en fonction du tableau `x`, avec `np`). Cela permet de réimplémenter n'importe quelle activation sans le code de MLalgo.

### `instructions_ia`

Un paragraphe de consignes destiné à l'IA qui reprendra le modèle (le même texte, détaillé, est dans `PROMPT_POUR_IA.md`).

## `poids.npz`

Archive `numpy.savez_compressed` contenant, pour chaque couche `i` : `W{i}` de forme `(entrées, sorties)` et `b{i}` de forme `(sorties,)`, en float64.

```python
import json, numpy as np
bp = json.load(open("modele.json", encoding="utf-8"))
poids = np.load("poids.npz")
couches = [(poids[f"W{i}"], poids[f"b{i}"], c["activation"]) for i, c in enumerate(bp["architecture"]["couches"])]
```

## `journal_essais.csv`

Séparateur virgule, une ligne d'en-tête :

```
num,tour,horodatage_ms,fonction,echelle,biais,neurones,lambda,graine,score,duree_ms
```

`horodatage_ms` est l'instant où le résultat est arrivé, en millisecondes depuis le début du banc ; `duree_ms` est le temps de calcul de l'essai lui-même. En mode parallèle, les lignes sont dans l'ordre d'arrivée (pas forcément dans l'ordre des numéros).

## Recharger un export

- Dans MLalgo : `python main.py --charger exports/<dossier>` (ou `mlalgo.export.exporteur.charger_modele(chemin)`, qui renvoie le modèle utilisable et le plan).
- Sans MLalgo : `python inference_numpy.py --verifier`, puis `python inference_numpy.py 1.2,3.4,...`.
- En PyTorch : `python reconstruction_pytorch.py` (vérification incluse) ; `--niveau 0` à `--niveau 3` construit en plus le palier correspondant du plan d'extension (non entraîné).

## Compatibilité

Une version `1.x` ne fera qu'**ajouter** des clés. Un lecteur doit ignorer les clés inconnues et vérifier `format == "MLALGO-BLUEPRINT"` et que `version_format` commence par `1.`.
