# Apprendre avec MLalgo : du neurone à l'architecture géante

Ce cours suit l'ordre du programme. Chaque partie renvoie au fichier où l'idée est codée : lis le texte, puis le code, puis lance la commande indiquée pour voir l'idée fonctionner.

Notations : `x` une entrée, `y` la bonne réponse, `ŷ` la réponse du réseau, `W` une matrice de poids, `b` un vecteur de biais, `f` une fonction d'activation, `f′` sa dérivée.

---

## 1. Le neurone

> Code : `mlalgo/reseau/neurone.py` — Commande : `python main.py --apprendre`

Un neurone fait trois choses.

1. **Somme pondérée** : `z = w₁·x₁ + w₂·x₂ + … + wₙ·xₙ + b`. Chaque poids `wᵢ` est la force d'une **liaison** : positif, il excite ; négatif, il inhibe ; proche de zéro, la liaison ne sert à rien. Le biais `b` décale le seuil à partir duquel le neurone réagit.
2. **Activation** : `a = f(z)`. Sans `f`, empiler des neurones ne servirait à rien : une suite d'opérations linéaires reste linéaire. C'est la **non-linéarité** de `f` qui permet de représenter des courbes, des frontières tordues, des décisions.
3. **Apprentissage** : si on connaît la bonne réponse `y`, on mesure l'erreur et on corrige chaque poids un tout petit peu dans le sens qui la réduit.

Le mode `--apprendre` montre chaque multiplication, chaque addition, la dérivée et la correction de chaque poids, puis entraîne un seul neurone sur la porte logique ET.

**À essayer** : dans le mode apprendre, choisis `gaussienne` ou `identite` pour la porte ET. Le neurone échoue : toutes les fonctions ne conviennent pas à tous les problèmes. C'est exactement pour ça que le programme organise un concours entre les fonctions.

## 2. Les fonctions d'activation

> Code : `mlalgo/fonctions/catalogue.py` — Commande : `python main.py --catalogue`

Le catalogue contient 27 fonctions, chacune avec sa formule, sa dérivée et son histoire. Les grandes familles :

| Famille | Exemples | À retenir |
|---|---|---|
| En S (saturantes) | sigmoïde, tanh, softsign, arctan | Bornées. Leur dérivée tend vers 0 aux extrémités : le gradient « s'évanouit » dans les réseaux profonds |
| Rectifiées | ReLU, Leaky ReLU, ReLU6, ELU, SELU | Calcul très rapide, gradient 1 pour les valeurs positives : le standard des réseaux profonds. Une ReLU peut « mourir » (toujours 0) ; Leaky ReLU et ELU évitent ça |
| Lisses modernes | GELU, Swish, Mish, Softplus | Versions arrondies de ReLU, utilisées dans les grands modèles (GELU dans les Transformers) |
| Périodiques | sinus, cosinus, snake, sinc | Bonnes pour les signaux répétitifs ; snake garde une tendance linéaire en plus de l'oscillation |
| Locales | gaussienne | Réagit seulement autour de 0 : chaque neurone devient un « détecteur de zone » |
| Autres | identité, carré, valeur absolue, exponentielle, symlog, bent identity, LiSHT, Heaviside | Utiles pour comprendre ; Heaviside (marche d'escalier) n'a pas de dérivée utile et ne peut pas apprendre par gradient |

Pourquoi la dérivée compte autant que la fonction : l'apprentissage multiplie les dérivées de couche en couche (section 4). Si `f′` est souvent proche de 0, le signal d'apprentissage disparaît ; si elle est grande, il explose.

Les tests (`tests/test_catalogue.py`) comparent chaque dérivée écrite à la main à une dérivée numérique `(f(x+h) - f(x-h)) / 2h`. C'est la méthode à utiliser chaque fois que tu écris une dérivée.

## 3. Mesurer l'erreur : les fonctions de perte

> Code : `mlalgo/reseau/pertes.py`, `mlalgo/reseau/metriques.py`

- **Régression** (prédire un nombre) : erreur quadratique moyenne `MSE = moyenne((ŷ - y)²)`. Elle punit fortement les grosses erreurs.
- **Classification** (choisir une catégorie) : la dernière couche donne un score par classe, transformé en probabilités par **softmax** `pₖ = e^{sₖ} / Σⱼ e^{sⱼ}`, puis l'**entropie croisée** `-log(p_bonne_classe)`. Être sûr de soi et se tromper coûte très cher.

Belle propriété : pour softmax + entropie croisée, le gradient par rapport aux scores est simplement `p - y` (probabilités moins réponse codée en 0/1).

La perte sert à **apprendre**. Pour **juger** le résultat, on utilise des métriques plus parlantes : exactitude (pourcentage de bonnes réponses), F1, matrice de confusion pour la classification ; R² (1 = parfait, 0 = pas mieux que la moyenne), erreur moyenne absolue (MAE) pour la régression.

## 4. Le réseau et la rétropropagation

> Code : `mlalgo/reseau/couche.py`, `mlalgo/reseau/reseau.py` — Test : `tests/test_reseau.py`

Une **couche** calcule tous ses neurones d'un coup, pour tout un lot d'exemples : `A_sortie = f(A_entrée · W + b)`. `W` a une ligne par neurone d'entrée et une colonne par neurone de sortie : `W[i, j]` est la liaison du neurone `i` vers le neurone `j`. Un **réseau** est une suite de couches.

**Rétropropagation** : pour corriger un poids, il faut savoir comment la perte varie quand ce poids bouge (`∂L/∂W`). La règle de dérivation en chaîne permet de le calculer pour tous les poids en un seul passage en arrière :

```
δ_sortie = ∂L/∂z_sortie                     (p - y pour softmax + entropie croisée)
pour chaque couche, de la dernière à la première :
    ∂L/∂W = Aᵀ_entrée · δ                     (moyenne sur le lot)
    ∂L/∂b = somme de δ sur le lot
    δ_précédent = (δ · Wᵀ) ⊙ f′(z_précédent)  (⊙ = multiplication case par case)
```

Le test `test_gradients_regression_et_classification` vérifie ce calcul en le comparant, poids par poids, à `(L(w+h) - L(w-h)) / 2h`. Le test XOR montre qu'une couche cachée suffit à résoudre un problème impossible pour un neurone seul.

## 5. Initialiser les poids

> Code : `mlalgo/reseau/initialisation.py`

Si tous les poids partaient de 0, tous les neurones d'une couche resteraient identiques à jamais. On tire donc les poids au hasard, avec un écart-type choisi pour que le signal ne s'éteigne ni n'explose en traversant les couches :

| Méthode | Écart-type | Pour |
|---|---|---|
| Xavier / Glorot | √(2 / (n_entrées + n_sorties)) | tanh, sigmoïde |
| He | √(2 / n_entrées) | ReLU et cousines |
| LeCun | √(1 / n_entrées) | SELU |
| sonde | échelle / √(n_entrées) | l'échelle qui a gagné au banc d'essai (section 8) |

Chaque fonction du catalogue indique l'initialisation qui lui convient (`init_conseillee`).

## 6. Descendre le gradient : les optimiseurs

> Code : `mlalgo/reseau/optimiseurs.py`, `mlalgo/reseau/entraineur.py`

L'idée de base (**SGD**) : `w ← w - taux · ∂L/∂w`, calculé sur un petit **lot** d'exemples tirés au hasard (plus rapide qu'avec toutes les données, et le bruit aide à sortir des mauvais creux). Une **époque** = un passage sur toutes les données d'entraînement.

| Optimiseur | Idée |
|---|---|
| SGD | Le pas est proportionnel au gradient |
| Momentum | Une « vitesse » accumule les gradients passés (β = 0,9) : on traverse les vallées plates et on amortit les zigzags |
| RMSProp | Chaque poids a son propre pas, divisé par la moyenne récente de ses gradients au carré : les poids aux gradients énormes ralentissent, les autres accélèrent |
| Adam | Momentum + RMSProp, avec une correction du démarrage (β₁ = 0,9, β₂ = 0,999). Le choix par défaut de la plupart des réseaux modernes |

Le **taux d'apprentissage** est le réglage le plus important : trop petit, on n'avance pas ; trop grand, la perte oscille ou explose (le programme détecte la divergence et le signale). Deux protections sont codées : l'**écrêtage** (si la norme du gradient dépasse 5, on le réduit) et la **décroissance** (le taux baisse un peu à chaque époque).

## 7. Généraliser plutôt que mémoriser

> Code : `mlalgo/donnees/jeu_de_donnees.py`, `mlalgo/reseau/entraineur.py`

Un réseau assez grand peut apprendre par cœur ses exemples sans rien comprendre (**surapprentissage**). Les protections :

- **Trois jeux séparés** : entraînement (70 %, pour apprendre), validation (15 %, pour choisir les réglages et arrêter l'entraînement), test (15 %, regardé **une seule fois** à la fin pour annoncer un résultat honnête).
- **Normalisation calculée sur l'entraînement seulement** : chaque colonne est ramenée à moyenne 0 et écart-type 1. Utiliser les données de test pour la calculer serait de la triche (fuite d'information).
- **Arrêt précoce** : on garde les poids de la meilleure époque de validation et on arrête après 15 époques sans progrès.
- **Régularisation L2** : on ajoute `λ·Σw²` à la perte, ce qui pousse les poids inutiles vers 0.

Dans les courbes de l'étape 6, une perte d'entraînement qui baisse pendant que la perte de validation remonte est le signe du surapprentissage.

## 8. Comparer des milliers de fonctions : le banc d'essai

> Code : `mlalgo/banc/sonde.py`, `mlalgo/banc/recherche_fonctions.py`, `mlalgo/banc/executeur.py`

Entraîner un vrai réseau pour chaque fonction et chaque réglage prendrait des heures. Le programme utilise un **neurone sonde** (machine à apprentissage extrême, Huang et al. 2006) :

```
H = f(X · W + b)        W et b tirés au hasard (amplitude : « echelle » et « biais »)
A = (HᵀH + λI)⁻¹ Hᵀ Y   meilleure combinaison des neurones, calculée exactement (régression ridge)
score = qualité de H_validation · A
```

Pas d'itérations : un essai prend une fraction de milliseconde. Si même des neurones **aléatoires** utilisant `f` expliquent bien la cible, alors la forme de `f` convient aux données.

Le budget d'essais est réparti en **réduction successive** (successive halving) : on donne une chance égale à toutes les fonctions, on garde la meilleure moitié, puis le top 3 qu'on affine autour de ses meilleurs paramètres. Le classement utilise le **score robuste** (moyenne des 3 meilleurs essais) plutôt que le meilleur essai seul, pour ne pas récompenser un coup de chance.

**Parallélisme** : en mode MAX, chaque cœur du processeur reçoit une copie des données et exécute des essais en même temps (`multiprocessing`). Détail important : chaque processus est limité à un seul fil de calcul pour l'algèbre linéaire, sinon 4 processus × 4 fils se disputent 4 cœurs et tout ralentit.

**À essayer** : `python main.py --tache maths --expression "sin(5*x)" --essais 1000` puis `--expression "abs(x)"` : regarde quelles familles de fonctions gagnent.

## 9. Régler les hyperparamètres

> Code : `mlalgo/banc/recherche_hyper.py`

Les hyperparamètres sont les réglages qu'on ne peut pas apprendre par gradient : taux d'apprentissage, optimiseur, taille de lot, L2, initialisation. Le programme utilise la **recherche aléatoire** (Bergstra & Bengio 2012) : tirer des combinaisons au hasard est plus efficace qu'une grille régulière, parce que seuls quelques réglages comptent vraiment et que le hasard en essaie plus de valeurs différentes. Le taux et L2 sont tirés sur une échelle logarithmique (1e-4, 1e-3, 1e-2 sont aussi probables). Chaque combinaison est jugée par un court entraînement réel, sur la perte de validation.

## 10. Faire pousser le réseau

> Code : `mlalgo/reseau/constructeur.py`, `Reseau.elargir` et `Reseau.approfondir` dans `mlalgo/reseau/reseau.py` — Tests : `test_elargir_preserve_presque_la_sortie`, `test_approfondir_relu_preserve_exactement_la_sortie`

Plutôt que de deviner la taille du réseau, le programme part d'**un seul neurone caché** et le fait grandir :

- **Élargir** : on double le nombre de neurones de la couche active. Les nouveaux neurones reçoivent des liaisons entrantes aléatoires et des liaisons **sortantes presque nulles** : au moment de leur naissance, ils ne changent rien à la réponse du réseau, puis l'entraînement leur donne un rôle.
- **Approfondir** : on insère une nouvelle couche initialisée **presque à l'identité** (le signal la traverse sans être déformé).

Ces deux opérations préservent la fonction calculée (idée de Net2Net, Chen et al. 2016) : on ne repart jamais de zéro.

**Le témoin** : après chaque croissance, le réseau agrandi est entraîné un peu. Mais s'il s'améliore, est-ce grâce à la taille ou juste grâce à l'entraînement supplémentaire ? Pour le savoir, une copie du réseau **non agrandi** (le témoin) est entraînée exactement autant, avec le même hasard. La croissance n'est gardée que si elle bat le témoin d'au moins la tolérance (0,5 % en mode auto). C'est le principe d'une expérience contrôlée.

L'arrêt : après plusieurs échecs consécutifs (la patience), ou si la mémoire libre ne suffit plus. Il n'y a pas de taille maximale codée en dur : c'est **la donnée** qui décide de la taille utile.

## 11. Les lois d'échelle et l'architecture géante

> Code : `mlalgo/export/plan_extension.py` — Test : `tests/test_plan_extension.py`

Pour beaucoup de problèmes, la perte baisse comme une puissance du nombre de paramètres `P` : `perte ≈ a · P^(-α)`. En échelle logarithmique, c'est une droite (graphique de l'étape 8). Les grands modèles de langage suivent ce type de loi (Kaplan et al. 2020 ; Hoffmann et al. 2022, qui montrent qu'il faut augmenter les données en même temps que le modèle).

Le programme mesure `α` sur les réseaux de la croissance, puis propose des paliers ×10 à ×1 000 000. Règles appliquées :

- grandir en largeur **et** en profondeur ;
- au-delà de ~6 couches : **connexions résiduelles** (`x + f(x)`, He et al. 2016) et **normalisation de couche**, sans quoi le gradient ne traverse plus le réseau ;
- réduire le taux d'apprentissage quand la largeur augmente ;
- environ 10 exemples par paramètre, sinon le grand réseau apprend par cœur.

Limite honnête : `α` est estimé sur de tout petits réseaux. C'est une boussole, pas une promesse ; il faut vérifier à chaque palier.

## 12. Les tâches : comment un réseau joue, juge, calcule et lit

> Code : `mlalgo/taches/`

- **Jouer** (`sauteur.py`) : un **professeur parfait** calcule, par programmation dynamique, si le joueur peut encore survivre depuis chaque position, puis choisit de sauter au milieu de la fenêtre sûre. Le réseau apprend à **l'imiter** à partir de ce qu'il « voit » (les 14 colonnes devant lui, 3 informations par colonne : 42 nombres). Pour qu'il sache se rattraper après une erreur, on fait jouer un joueur un peu maladroit et on demande au professeur la bonne décision dans ces situations imparfaites (idée de DAgger, Ross et al. 2011).
- **Juger des annonces** (`annonces.py`) : régression d'un score qualité/prix, puis classement. La corrélation de Spearman mesure si l'ordre est bon, ce qui compte plus que la valeur exacte.
- **Calculer** (`maths.py`, `expression.py`) : un parseur transforme le texte en notation polonaise inverse (algorithme de la gare de triage de Dijkstra), puis l'évalue avec une pile, sans jamais utiliser `eval`. Le réseau apprend la fonction sur un domaine : regarde l'erreur **hors** du domaine, elle montre qu'un réseau interpole bien mais extrapole mal.
- **Lire** (`manuscrit.py`) : les chiffres sont dessinés par des tracés déformés au hasard. Pour lire une page, on la découpe en lignes puis en caractères grâce aux **projections** (sommes des pixels par ligne et par colonne : les creux sont des espaces), puis chaque caractère est recadré, redimensionné en 16×16 et donné au réseau. Les cartes de chaleur montrent ce que « regardent » les neurones.

**Ajouter ta propre tâche** : copie le modèle de `taches/base.py` et implémente `generer_donnees` (renvoyer un `JeuDeDonnees`), `demontrer` et `utiliser`.

## 13. Pour aller plus loin

- Lire `journal_essais.csv` d'un export dans un tableur et tracer le score en fonction de `echelle` pour chaque fonction.
- Comparer les modes `auto` et `geant` sur la même tâche : la taille finale change-t-elle le score de test ?
- Ouvrir `modele.json` et retrouver à la main la sortie d'un exemple de `verification` (le calcul est écrit dans `docs/FORMAT_EXPORT.md`).
- Remplacer la vision symbolique du jeu par des pixels et un réseau convolutif (CNN), à partir de `reconstruction_pytorch.py`.

### Références

- Rumelhart, Hinton, Williams (1986), *Learning representations by back-propagating errors* : la rétropropagation.
- Glorot & Bengio (2010) ; He et al. (2015) : l'initialisation.
- Kingma & Ba (2015), *Adam*.
- Huang, Zhu, Siew (2006), *Extreme Learning Machine*.
- Bergstra & Bengio (2012), *Random Search for Hyper-Parameter Optimization*.
- Jamieson & Talwalkar (2016) ; Li et al. (2018, *Hyperband*) : la réduction successive.
- Chen, Goodfellow, Shlens (2016), *Net2Net*.
- He et al. (2016), *Deep Residual Learning*.
- Kaplan et al. (2020) ; Hoffmann et al. (2022) : les lois d'échelle.
- Ross, Gordon, Bagnell (2011), *DAgger*.
