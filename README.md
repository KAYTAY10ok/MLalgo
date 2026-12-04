# MLalgo — laboratoire de réseaux de neurones en console

MLalgo est un programme Python **ultra-documenté** (commentaires en français, encadrés « Pour apprendre » à chaque étape) qui :

1. prend un **tableau de données** (généré pour un objectif concret ou fourni par toi) ;
2. met en concurrence un **tableau de 27 fonctions mathématiques** sur ces données, en affichant **chaque essai exécuté, horodaté et chronométré à la milliseconde**, avec un **débit réglable** (100, 1 000, 10 000, 100 000, 1 000 000 d'essais… ou le **maximum supportable par la machine** sur tous ses cœurs) ;
3. règle les **hyperparamètres** (taux d'apprentissage, optimiseur, lots, régularisation, initialisation) ;
4. **fabrique le réseau petit à petit** : neurone par neurone, liaison par liaison, poids par poids, couche par couche, en affichant chaque création ;
5. l'entraîne, puis montre le **résultat concret** : jouer à un jeu de saut d'obstacles, trouver les meilleures annonces qualité/prix, répondre à des expressions mathématiques, lire des pages manuscrites… ;
6. **exporte tout pour une autre IA** : un plan d'architecture complet (JSON documenté), les poids, un prompt prêt à l'emploi et un **plan d'extension vers une architecture géante sans limite fixe**.

Seule dépendance : **NumPy**. Tout le reste (réseau, rétropropagation, optimiseurs, graphiques, parseur mathématique, jeu, chiffres manuscrits) est écrit à la main pour être lu et compris.

---

## Installation

```bash
pip install -r requirements.txt
```

Python 3.10 ou plus récent est requis. Le programme fonctionne sur Linux, macOS et Windows 10+ (terminal compatible UTF-8 conseillé ; sinon `--ascii`).

## Démarrage rapide

Le menu interactif :

```bash
python main.py
```

Lancer une tâche directement, sans aucune question :

```bash
python main.py --tache sauteur --essais 1000 --auto
```

Utiliser tous les cœurs de la machine pendant 30 secondes (mode MAX) :

```bash
python main.py --tache manuscrit --max --duree 30 --auto
```

Apprendre une expression mathématique de ton choix :

```bash
python main.py --tache maths --expression "x^3 - 2*x + cos(3*x)" --domaine -2 2
```

Tes propres données (dernière colonne = cible par défaut) :

```bash
python main.py --tache csv --csv mes_donnees.csv --cible prix
```

Réutiliser un modèle exporté :

```bash
python main.py --charger exports/sauteur_20261204_141500
```

Autres commandes : `python main.py --catalogue` (le tableau des fonctions et leurs courbes), `python main.py --apprendre` (un neurone pas à pas), `python main.py --tests` (autotests), `python main.py --help` (toutes les options).

---

## Ce que fait le programme, étape par étape

| Étape | Ce qui s'affiche | Fichier principal |
|---|---|---|
| **1. Objectif et données** | Aperçu du tableau, statistiques de chaque colonne, répartition de la cible, découpage entraînement / validation / test | `mlalgo/taches/*.py`, `mlalgo/donnees/jeu_de_donnees.py` |
| **2. Tableau des fonctions** | Les 27 fonctions : formule, dérivée, famille, valeurs possibles, et la **galerie de leurs courbes** (f en bleu, f′ en jaune) | `mlalgo/fonctions/catalogue.py` |
| **3. Banc d'essai chronométré** | **Une ligne par essai** : horodatage en ms, n°, tour, fonction, paramètres, durée de l'essai en ms, score, ★ record. Puis le classement complet, un diagramme en barres et le podium avec les courbes | `mlalgo/banc/` |
| **4. Hyperparamètres** | Une ligne par entraînement court (optimiseur, taux, lot, neurones, L2, initialisation, durée, perte, score) et le top 10 | `mlalgo/banc/recherche_hyper.py` |
| **5. Construction progressive** | La **fiche de chaque neurone créé** (activation, biais, ses liaisons entrantes et sortantes en mini-graphique, sa liaison la plus forte), chaque élargissement ou nouvelle couche, la décision gardé/rejeté face à un témoin, le journal de croissance et le **schéma du réseau** | `mlalgo/reseau/constructeur.py` |
| **6. Entraînement final** | La progression époque par époque, les courbes d'apprentissage, les statistiques des poids de chaque couche, les **cartes de chaleur des poids**, les neurones les plus influents | `mlalgo/reseau/entraineur.py` |
| **7. Résultat** | La métrique sur le test, la matrice de confusion ou le nuage vrai/prédit, puis la démonstration propre à la tâche (voir ci-dessous) | `mlalgo/taches/*.py` |
| **8. Export pour une IA** | La loi d'échelle observée, le plan d'extension (×10, ×100, ×1 000, ×1 000 000) et la liste des fichiers écrits | `mlalgo/export/` |

Tout l'affichage est aussi enregistré (sans couleurs) dans `console.txt` du dossier d'export, et **chaque essai du banc** dans `journal_essais.csv`.

### Le débit du banc d'essai

| Choix | Signification |
|---|---|
| 100 / 1 000 / 10 000 / 100 000 / 1 000 000 / personnalisé | Nombre total de fonctions (avec leurs paramètres) testées et chronométrées |
| **MAX** | Le programme **mesure d'abord la vitesse d'un cœur** (calibration), puis lance des essais sur **tous les cœurs** pendant la durée choisie : c'est le maximum supportable par ta machine. Le débit réel (essais/s) est affiché |
| `--debit N` | Limite la vitesse à N essais par seconde (pour regarder défiler les fonctions) |
| `--affichage tout/records/resume` | Toutes les lignes (par défaut), seulement les records + une ligne d'état en direct, ou seulement la ligne d'état. Afficher des centaines de milliers de lignes ralentit le terminal : le mode MAX utilise `records` par défaut, mais **tous** les essais restent dans `journal_essais.csv` |

La recherche se fait en **trois tours** (réduction successive) : T1 *Exploration* (toutes les fonctions à parts égales, 40 % du budget), T2 *Sélection* (la meilleure moitié, 35 %), T3 *Affinage* (le top 3, 25 %, petites variations autour des meilleurs paramètres).

Chaque essai est évalué par un **neurone sonde** : une couche de neurones aux poids aléatoires utilisant la fonction testée, combinés au mieux par les moindres carrés (machine à apprentissage extrême). C'est très rapide (dixièmes de milliseconde) et révèle si la *forme* de la fonction convient aux données. Les détails sont dans [`docs/APPRENDRE.md`](docs/APPRENDRE.md).

### Une architecture sans limite fixe

Aucune taille maximale n'est codée en dur. Quatre modes de croissance :

| Mode | Comportement |
|---|---|
| `auto` (défaut) | Grandit tant que la validation s'améliore d'au moins 0,5 % face au témoin (4 échecs consécutifs = arrêt) |
| `rapide` | Croissance courte, pour tester |
| `geant` | Patience 10, toute amélioration est gardée, utilise jusqu'à 70 % de la RAM libre : grandit jusqu'à la limite de la mémoire ou jusqu'à Ctrl+C |
| `personnalise` | Tu fixes un maximum de couches, de neurones par couche, de paramètres |

Le seul garde-fou est **physique** : avant chaque croissance, la mémoire nécessaire est estimée et comparée à la RAM libre.

---

## Les objectifs (tâches)

| Tâche | But | Données | Démonstration |
|---|---|---|---|
| `sauteur` | Jouer seul à un **jeu de saut d'obstacles** original (runner) | 15 000 situations de jeu : le réseau « voit » les 14 colonnes devant lui (42 cases) ; un professeur parfait (programmation dynamique) donne la bonne décision | L'IA joue 40 niveaux jamais vus, comparée à « toujours attendre », « au hasard » et au professeur ; dessin de sa trajectoire ; animation en direct |
| `annonces` | Trouver les **meilleures affaires qualité/prix** | 6 000 annonces d'occasion simulées (11 colonnes) avec un score d'affaire caché | Classement de 40 nouvelles annonces, corrélation de classement, saisie de ta propre annonce |
| `maths` | Apprendre une **expression mathématique complexe** et y répondre | Des points tirés au hasard + la valeur exacte calculée par un **parseur sûr** (sans `eval`) | Courbe exacte et courbe apprise, erreur dans et hors du domaine, questions-réponses (`f(1.5)`, `x=0.3, y=2`), calculatrice exacte |
| `manuscrit` | **Lire des chiffres manuscrits puis des pages entières** | 6 000 chiffres 16×16 dessinés « à la main » (tracés déformés aléatoirement), ou MNIST si tu fournis le CSV | Chiffres de test, ce que « regardent » les neurones, **lecture d'une page de 32 chiffres**, dessin de ton propre chiffre, lecture de ta page au format PGM |
| `csv` | Ton propre tableau | N'importe quel CSV (texte encodé automatiquement, classification/régression détectée) | Métriques, matrice de confusion ou nuage vrai/prédit |
| `tableau` | Un tableau tapé à la main dans la console | Ou le tableau d'exemple « ventes de glaces selon la météo » | Idem, plus la courbe apprise s'il n'y a qu'une entrée |

Résultats obtenus pendant le développement (machine à 4 cœurs, réglages par défaut, budget de 300 à 500 essais) :

| Tâche | Résultat |
|---|---|
| sauteur | 98,8 % de bonnes décisions sur le test ; **37 niveaux finis sur 40** jamais vus (« toujours attendre » : 0/40) |
| annonces | R² 0,90 à 0,94 ; 8 à 9 des 10 vraies meilleures affaires dans le top 10 de l'IA |
| maths | R² 0,9999 sur `sin(x)*x^2/(1+abs(x))` ; erreur moyenne 0,006 dans le domaine |
| manuscrit | 98,1 % sur le test ; page de 32 chiffres lue à 100 % |

Ces chiffres varient d'une exécution à l'autre (hasard, budget, graine).

---

## L'export pour une IA

Chaque exécution crée `exports/<tâche>_<date>/` :

| Fichier | Contenu |
|---|---|
| `modele.json` | **Le plan complet** au format `MLALGO-BLUEPRINT` v1 (spécification : [`docs/FORMAT_EXPORT.md`](docs/FORMAT_EXPORT.md)) : tâche, données et normalisation, classement de **toutes** les fonctions testées, hyperparamètres, architecture, journal de croissance, historique d'entraînement, métriques, plan d'extension, instructions pour l'IA, données de vérification |
| `poids.npz` | Tous les poids `W0, b0, W1, b1…` |
| `PROMPT_POUR_IA.md` | Texte prêt à donner à une IA pour qu'elle transforme cette base en système neuronal géant |
| `inference_numpy.py` | Script autonome (NumPy seul) : `python inference_numpy.py 1.2,3.4,...` ou `--verifier` |
| `reconstruction_pytorch.py` | Reconstruit le réseau en PyTorch (vérifié identique) et construit les architectures agrandies du plan : `python reconstruction_pytorch.py --niveau 2` |
| `journal_essais.csv` | Chaque essai du banc, horodaté à la milliseconde |
| `console.txt` | Tout l'affichage de l'exécution |

Le **plan d'extension** ajuste une loi d'échelle `perte ≈ a·P^(-α)` sur les réseaux de tailles croissantes construits à l'étape 5, puis propose des paliers ×10, ×100, ×1 000 et ×1 000 000 de paramètres (largeur et profondeur), avec le volume de données conseillé, le taux d'apprentissage adapté, et l'usage de connexions résiduelles + normalisation pour les réseaux profonds. C'est une **extrapolation indicative**, pas une garantie.

---

## Organisation du code

```
main.py                      point d'entrée : options de la ligne de commande
mlalgo/
  pipeline.py                les 8 étapes, dans l'ordre
  menu.py                    menus interactifs (débit, architecture, catalogue, mode apprendre…)
  console/
    style.py                 couleurs ANSI, titres, encadrés pédagogiques, copie vers console.txt
    graphiques.py            courbes en braille, barres, histogrammes, cartes de chaleur, images
    tableau.py               tableaux encadrés
    saisie.py                questions à l'utilisateur (avec valeurs par défaut, mode automatique)
    affichage_reseau.py      schéma du réseau, fiches des neurones, poids
  fonctions/catalogue.py     LE TABLEAU DES 27 FONCTIONS (f, f', formules, histoire, PyTorch)
  donnees/jeu_de_donnees.py  tableau de données, normalisation, découpage, lecture CSV
  banc/
    sonde.py                 l'essai unitaire chronométré (neurone sonde) et l'essai d'hyperparamètres
    executeur.py             exécution séquentielle / parallèle (tous les cœurs), limiteur de débit, calibration
    recherche_fonctions.py   les 3 tours du banc d'essai, affichage en direct, journal CSV
    recherche_hyper.py       recherche aléatoire d'hyperparamètres
  reseau/
    neurone.py               UN neurone en Python pur, pas à pas (pédagogique)
    couche.py                couche dense : propagation et rétropropagation
    reseau.py                le réseau : empilement, élargissement, approfondissement, sauvegarde
    initialisation.py        Xavier, He, LeCun, « sonde »
    pertes.py                MSE, softmax + entropie croisée
    optimiseurs.py           SGD, Momentum, RMSProp, Adam (+ L2, écrêtage)
    entraineur.py            boucle d'entraînement, lots, arrêt précoce
    constructeur.py          construction progressive avec témoin et garde-fou mémoire
    metriques.py             R², MAE, RMSE, exactitude, F1, confusion, Spearman
    modele.py                réseau + normalisation = modèle utilisable sur des données brutes
  taches/
    base.py                  ce qu'est une tâche (et comment en ajouter une)
    sauteur.py               le jeu de saut d'obstacles + professeur parfait
    annonces.py              marché d'annonces d'occasion simulé
    maths.py, expression.py  expressions mathématiques + parseur sûr (gare de triage)
    manuscrit.py             chiffres manuscrits, MNIST, lecture de pages, PGM
    donnees_perso.py         CSV et tableau saisi à la main
  export/
    exporteur.py             plan JSON, poids, scripts NumPy/PyTorch, prompt, rechargement
    plan_extension.py        loi d'échelle et paliers d'architecture géante
tests/                       39 autotests (dérivées, gradients, croissance, banc, parseur, export…)
docs/
  APPRENDRE.md               le cours : du neurone à l'architecture géante
  FORMAT_EXPORT.md           la spécification du format d'export
```

### Parcours de lecture conseillé pour apprendre

1. `mlalgo/reseau/neurone.py` puis `python main.py --apprendre` : un neurone, avec de vrais nombres.
2. `mlalgo/fonctions/catalogue.py` puis `python main.py --catalogue` : les fonctions et leurs dérivées.
3. `mlalgo/reseau/couche.py`, `pertes.py`, `reseau.py`, `entraineur.py` : un réseau complet en ~300 lignes.
4. `mlalgo/banc/sonde.py` et `recherche_fonctions.py` : comment comparer des milliers de fonctions vite.
5. `mlalgo/reseau/constructeur.py` : faire pousser un réseau.
6. Une tâche, par exemple `mlalgo/taches/sauteur.py`.
7. [`docs/APPRENDRE.md`](docs/APPRENDRE.md) pour la théorie, avec les formules.

### Étendre le programme

- **Ajouter une fonction** : une entrée `FonctionMath(...)` dans `catalogue.py` (f, f′, formules, expression PyTorch), et son expression NumPy dans `NUMPY_EXPR` de `exporteur.py`. Les tests vérifient automatiquement que ta dérivée est juste.
- **Ajouter un objectif** : une classe héritant de `Tache` (voir `taches/base.py`) avec `generer_donnees`, `demontrer`, `utiliser`, `conseils_extension`, puis l'ajouter dans `taches/__init__.py`.

## Tests

```bash
python -m unittest discover -s tests -v
```

Ils vérifient notamment les 27 dérivées par différences finies, la rétropropagation complète par gradient numérique, l'apprentissage de XOR, la croissance qui préserve la sortie du réseau, le parseur, le jeu, la lecture de page, un pipeline complet avec export, rechargement et script d'inférence autonome.

## Limites (honnêtement)

- Les réseaux sont des **perceptrons multicouches** sur CPU : parfaits pour apprendre et pour des tableaux de taille raisonnable, pas pour des millions d'images. Pour passer à l'échelle, l'export fournit la reconstruction PyTorch et le plan d'extension.
- Les données des tâches `annonces` et `manuscrit` sont **simulées** (pas d'accès internet) : branche tes vraies données via `csv` ou MNIST.
- Le jeu `sauteur` est un jeu de saut original et simplifié (grille, physique fixe), pas la copie d'un jeu existant.
- Un réseau donne des **approximations** : la tâche `maths` le montre (erreur hors du domaine) et garde une calculatrice exacte à côté.
- La loi d'échelle est estimée sur de petits réseaux : c'est une indication, à vérifier palier par palier.
