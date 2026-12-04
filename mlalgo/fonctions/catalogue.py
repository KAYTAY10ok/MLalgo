"""
LE TABLEAU DES FONCTIONS MATHÉMATIQUES
======================================

C'est le cœur de la « recherche de la meilleure fonction ». Chaque entrée décrit
une fonction d'activation candidate : la transformation non linéaire qu'un
neurone applique à la somme pondérée de ses entrées.

    sortie_du_neurone = f( w1·x1 + w2·x2 + ... + wn·xn + b )
                        ^
                        └── c'est CETTE fonction f qu'on cherche à choisir.

POURQUOI LE CHOIX DE f COMPTE-T-IL ?
------------------------------------
* Sans fonction non linéaire, empiler des couches ne sert à rien : une
  composition de fonctions linéaires reste linéaire (une droite, un plan).
* La forme de f décide de ce que le réseau apprend facilement :
  - fonctions « en S » (sigmoïde, tanh) : décisions douces oui/non ;
  - fonctions rectifiées (ReLU…) : rapides, idéales pour les réseaux profonds ;
  - fonctions périodiques (sinus…) : parfaites pour des signaux qui se répètent ;
  - fonctions radiales (gaussienne) : détectent « est-on proche d'un point ? ».
* Sa DÉRIVÉE f' est indispensable : la rétropropagation (l'apprentissage) multiplie
  les erreurs par f'(z). Si f' vaut presque toujours 0, le neurone n'apprend plus
  (« gradient évanescent »).

Pour chaque fonction on stocke donc : f, sa dérivée f', leurs formules, son
histoire, la famille, l'initialisation des poids conseillée, et son équivalent
PyTorch (utilisé à l'export pour qu'une autre IA puisse reconstruire le réseau
à grande échelle).

Toutes les fonctions acceptent des tableaux NumPy et calculent élément par
élément (« vectorisation ») : c'est des centaines de fois plus rapide qu'une
boucle Python.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

Tableau = np.ndarray


@dataclass(frozen=True)
class FonctionMath:
    """Une ligne du tableau des fonctions."""

    id: str                       # identifiant court utilisé dans le code et les exports
    nom: str                      # nom lisible
    formule: str                  # f(x) écrite en texte
    derivee: str                  # f'(x) écrite en texte
    f: Callable[[Tableau], Tableau]
    df: Callable[[Tableau], Tableau]
    famille: str
    origine: str                  # d'où vient la fonction (histoire)
    description: str              # explication pédagogique
    sortie: str                   # ensemble des valeurs possibles
    torch: str                    # expression PyTorch équivalente (variable x)
    init_conseillee: str = "xavier"
    derivable: bool = True        # False => inutilisable pour la rétropropagation
    tags: tuple = field(default_factory=tuple)

    def __call__(self, x):
        return self.f(np.asarray(x, dtype=float))


# ---------------------------------------------------------------------------
# Petites fonctions utilitaires numériquement stables
# ---------------------------------------------------------------------------

def _sigmoide(x):
    # 1/(1+e^-x) déborde pour x très négatif (e^1000 = inf). La forme
    # 0.5·(1 + tanh(x/2)) est mathématiquement identique et toujours stable.
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def _softplus(x):
    # ln(1 + e^x) calculé sans débordement grâce à logaddexp(0, x).
    return np.logaddexp(0.0, x)


_SQ2PI = np.sqrt(2.0 / np.pi)
_SELU_L, _SELU_A = 1.0507009873554805, 1.6732632423543772


def _gelu(x):
    # Remarque performance : x*x*x est ~40 fois plus rapide que x**3 avec NumPy.
    return 0.5 * x * (1.0 + np.tanh(_SQ2PI * (x + 0.044715 * x * x * x)))


def _dgelu(x):
    t = np.tanh(_SQ2PI * (x + 0.044715 * x * x * x))
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * _SQ2PI * (1.0 + 3 * 0.044715 * x * x)


def _mish(x):
    return x * np.tanh(_softplus(x))


def _dmish(x):
    t = np.tanh(_softplus(x))
    return t + x * (1.0 - t * t) * _sigmoide(x)


def _sinc(x):
    petit = np.abs(x) < 1e-6
    sur = np.where(petit, 1.0, x)
    return np.where(petit, 1.0, np.sin(sur) / sur)


def _dsinc(x):
    petit = np.abs(x) < 1e-6
    sur = np.where(petit, 1.0, x)
    return np.where(petit, 0.0, (sur * np.cos(sur) - np.sin(sur)) / (sur * sur))


def _exp_bornee(x):
    return np.exp(np.clip(x, -30.0, 30.0))


def _dexp_bornee(x):
    return np.where(np.abs(x) <= 30.0, np.exp(np.clip(x, -30.0, 30.0)), 0.0)


# ---------------------------------------------------------------------------
# LE TABLEAU
# ---------------------------------------------------------------------------

_LISTE = [
    FonctionMath(
        "identite", "Identité (linéaire)", "x", "1",
        lambda x: x, lambda x: np.ones_like(x),
        "linéaire", "Régression linéaire (Legendre 1805, Gauss 1809)",
        "Ne transforme rien. Un réseau qui n'utilise qu'elle ne sait tracer que des droites/plans : "
        "c'est la référence (baseline) à battre.",
        "]-∞ ; +∞[", "x", "xavier"),
    FonctionMath(
        "heaviside", "Échelon de Heaviside", "1 si x > 0 sinon 0", "0 partout (indéfinie en 0)",
        lambda x: (x > 0).astype(float), lambda x: np.zeros_like(x),
        "historique", "Neurone de McCulloch & Pitts (1943), Perceptron de Rosenblatt (1958)",
        "Le tout premier neurone artificiel : il s'allume ou non. Sa dérivée est nulle, donc la "
        "rétropropagation ne peut pas l'entraîner : elle est testée par curiosité mais exclue du réseau.",
        "{0 ; 1}", "(x > 0).to(x.dtype)", "xavier", derivable=False),
    FonctionMath(
        "sigmoide", "Sigmoïde (logistique)", "1 / (1 + e^(-x))", "σ(x)·(1 - σ(x))",
        _sigmoide, lambda x: _sigmoide(x) * (1.0 - _sigmoide(x)),
        "classique (en S)", "Popularisée par la rétropropagation (Rumelhart, Hinton & Williams, 1986)",
        "Écrase tout entre 0 et 1, comme une probabilité. Sa dérivée ne dépasse pas 0,25 : dans un "
        "réseau profond les gradients rétrécissent à chaque couche (gradient évanescent).",
        "]0 ; 1[", "torch.sigmoid(x)", "xavier"),
    FonctionMath(
        "tanh", "Tangente hyperbolique", "tanh(x) = (e^x - e^-x)/(e^x + e^-x)", "1 - tanh²(x)",
        np.tanh, lambda x: 1.0 - np.tanh(x) ** 2,
        "classique (en S)", "LeCun et al. (1989, 1998)",
        "Comme la sigmoïde mais centrée sur 0 (sorties entre -1 et 1), ce qui accélère l'apprentissage.",
        "]-1 ; 1[", "torch.tanh(x)", "xavier"),
    FonctionMath(
        "relu", "ReLU (unité linéaire rectifiée)", "max(0, x)", "1 si x > 0 sinon 0",
        lambda x: np.maximum(0.0, x), lambda x: (x > 0).astype(float),
        "rectifiée", "Nair & Hinton (2010), rendue célèbre par AlexNet (2012)",
        "Ultra simple et rapide, le gradient passe intact quand x > 0. Défaut : un neurone dont "
        "l'entrée reste négative ne reçoit plus de gradient (« neurone mort »).",
        "[0 ; +∞[", "torch.relu(x)", "he"),
    FonctionMath(
        "leaky_relu", "Leaky ReLU", "x si x > 0 sinon 0,01·x", "1 si x > 0 sinon 0,01",
        lambda x: np.where(x > 0, x, 0.01 * x), lambda x: np.where(x > 0, 1.0, 0.01),
        "rectifiée", "Maas, Hannun & Ng (2013)",
        "ReLU avec une petite pente côté négatif : les neurones ne meurent plus.",
        "]-∞ ; +∞[", "torch.nn.functional.leaky_relu(x, 0.01)", "he"),
    FonctionMath(
        "relu6", "ReLU6", "min(max(0, x), 6)", "1 si 0 < x < 6 sinon 0",
        lambda x: np.clip(x, 0.0, 6.0), lambda x: ((x > 0) & (x < 6)).astype(float),
        "rectifiée", "MobileNet (Howard et al., 2017)",
        "ReLU plafonnée à 6 : utile quand on veut des valeurs bornées (calcul basse précision).",
        "[0 ; 6]", "torch.nn.functional.relu6(x)", "he"),
    FonctionMath(
        "elu", "ELU", "x si x > 0 sinon e^x - 1", "1 si x > 0 sinon e^x",
        lambda x: np.where(x > 0, x, np.expm1(np.minimum(x, 0.0))),
        lambda x: np.where(x > 0, 1.0, np.exp(np.minimum(x, 0.0))),
        "rectifiée lisse", "Clevert, Unterthiner & Hochreiter (2015)",
        "ReLU arrondie côté négatif : sorties moyennes proches de 0, apprentissage souvent plus rapide.",
        "]-1 ; +∞[", "torch.nn.functional.elu(x)", "he"),
    FonctionMath(
        "selu", "SELU (auto-normalisante)", "λ·x si x > 0 sinon λ·α·(e^x - 1)", "λ si x > 0 sinon λ·α·e^x",
        lambda x: _SELU_L * np.where(x > 0, x, _SELU_A * np.expm1(np.minimum(x, 0.0))),
        lambda x: _SELU_L * np.where(x > 0, 1.0, _SELU_A * np.exp(np.minimum(x, 0.0))),
        "auto-normalisante", "Klambauer et al. (2017)",
        "Constantes λ≈1,0507 et α≈1,6733 choisies pour que les activations gardent moyenne 0 et "
        "variance 1 de couche en couche, sans normalisation explicite.",
        "]-1,76 ; +∞[", "torch.nn.functional.selu(x)", "lecun"),
    FonctionMath(
        "softplus", "Softplus", "ln(1 + e^x)", "σ(x) (la sigmoïde !)",
        _softplus, _sigmoide,
        "lisse", "Dugas et al. (2001)",
        "Version douce et partout dérivable de ReLU. Curiosité : sa dérivée est exactement la sigmoïde.",
        "]0 ; +∞[", "torch.nn.functional.softplus(x)", "he"),
    FonctionMath(
        "gelu", "GELU", "0,5·x·(1 + tanh(√(2/π)·(x + 0,044715·x³)))", "(formule longue, voir code)",
        _gelu, _dgelu,
        "moderne (Transformers)", "Hendrycks & Gimpel (2016) ; utilisée par BERT et GPT",
        "Multiplie x par la probabilité qu'une gaussienne soit inférieure à x : une ReLU « probabiliste » "
        "et lisse. Standard des grands modèles de langage.",
        "[-0,17 ; +∞[", "torch.nn.functional.gelu(x, approximate='tanh')", "he"),
    FonctionMath(
        "swish", "Swish / SiLU", "x·σ(x)", "σ(x) + x·σ(x)·(1 - σ(x))",
        lambda x: x * _sigmoide(x), lambda x: _sigmoide(x) + x * _sigmoide(x) * (1.0 - _sigmoide(x)),
        "moderne", "Ramachandran, Zoph & Le (2017), trouvée par recherche automatique",
        "Découverte par une IA qui cherchait la meilleure activation — exactement ce que fait ce programme !",
        "[-0,28 ; +∞[", "torch.nn.functional.silu(x)", "he"),
    FonctionMath(
        "mish", "Mish", "x·tanh(ln(1 + e^x))", "tanh(sp) + x·(1 - tanh²(sp))·σ(x)",
        _mish, _dmish,
        "moderne", "Misra (2019), utilisée dans YOLOv4",
        "Très proche de Swish, un peu plus lisse ; souvent excellente en vision.",
        "[-0,31 ; +∞[", "x * torch.tanh(torch.nn.functional.softplus(x))", "he"),
    FonctionMath(
        "softsign", "Softsign", "x / (1 + |x|)", "1 / (1 + |x|)²",
        lambda x: x / (1.0 + np.abs(x)), lambda x: 1.0 / (1.0 + np.abs(x)) ** 2,
        "classique (en S)", "Bergstra et al. (2009)",
        "Une tanh « paresseuse » qui sature plus lentement (décroissance polynomiale).",
        "]-1 ; 1[", "torch.nn.functional.softsign(x)", "xavier"),
    FonctionMath(
        "hard_tanh", "Hard tanh", "min(max(x, -1), 1)", "1 si |x| < 1 sinon 0",
        lambda x: np.clip(x, -1.0, 1.0), lambda x: (np.abs(x) < 1).astype(float),
        "rectifiée", "Collobert (2004)",
        "Approximation par morceaux de tanh, très rapide à calculer.",
        "[-1 ; 1]", "torch.nn.functional.hardtanh(x)", "xavier"),
    FonctionMath(
        "arctan", "Arc tangente", "arctan(x)", "1 / (1 + x²)",
        np.arctan, lambda x: 1.0 / (1.0 + x * x),
        "classique (en S)", "Fonction trigonométrique classique",
        "Une courbe en S qui sature lentement, avec un gradient qui reste longtemps non nul.",
        "]-π/2 ; π/2[", "torch.atan(x)", "xavier"),
    FonctionMath(
        "gaussienne", "Gaussienne (RBF)", "e^(-x²)", "-2x·e^(-x²)",
        lambda x: np.exp(-x * x), lambda x: -2.0 * x * np.exp(-x * x),
        "radiale", "Réseaux à fonctions de base radiale (Broomhead & Lowe, 1988)",
        "Vaut 1 en 0 et retombe vite : le neurone répond « je suis proche de mon point préféré ».",
        "]0 ; 1]", "torch.exp(-x * x)", "xavier"),
    FonctionMath(
        "sinus", "Sinus", "sin(x)", "cos(x)",
        np.sin, np.cos,
        "périodique", "Réseaux SIREN (Sitzmann et al., 2020)",
        "Idéale pour les phénomènes qui se répètent (ondes, sons, motifs) et les fonctions très détaillées.",
        "[-1 ; 1]", "torch.sin(x)", "xavier"),
    FonctionMath(
        "cosinus", "Cosinus", "cos(x)", "-sin(x)",
        np.cos, lambda x: -np.sin(x),
        "périodique", "Caractéristiques de Fourier aléatoires (Rahimi & Recht, 2007)",
        "Comme le sinus mais décalé ; base des transformées de Fourier.",
        "[-1 ; 1]", "torch.cos(x)", "xavier"),
    FonctionMath(
        "sinc", "Sinus cardinal", "sin(x) / x (1 en x = 0)", "(x·cos x - sin x) / x²",
        _sinc, _dsinc,
        "périodique", "Théorie de l'échantillonnage (Shannon, 1949)",
        "Une vague qui s'amortit : réagit fortement près de 0 puis oscille.",
        "[-0,22 ; 1]", "torch.sinc(x / math.pi)", "xavier"),
    FonctionMath(
        "snake", "Snake", "x + sin²(x)", "1 + sin(2x)",
        lambda x: x + np.sin(x) ** 2, lambda x: 1.0 + np.sin(2.0 * x),
        "périodique", "Liu Ziyin, Hartwig & Ueda (2020)",
        "Mélange d'une droite et d'une oscillation : capable d'extrapoler des motifs périodiques.",
        "]-∞ ; +∞[", "x + torch.sin(x) ** 2", "xavier"),
    FonctionMath(
        "carre", "Carré", "x²", "2x",
        lambda x: x * x, lambda x: 2.0 * x,
        "polynomiale", "Réseaux polynomiaux / quadratiques",
        "Crée des interactions multiplicatives (x1·x2) entre les entrées ; peut exploser si x devient grand.",
        "[0 ; +∞[", "x * x", "xavier"),
    FonctionMath(
        "valeur_absolue", "Valeur absolue", "|x|", "signe(x)",
        np.abs, np.sign,
        "rectifiée", "Vision par ordinateur (Jarrett et al., 2009)",
        "Symétrique : réagit à l'intensité d'un signal quel que soit son sens.",
        "[0 ; +∞[", "torch.abs(x)", "he"),
    FonctionMath(
        "exponentielle", "Exponentielle (bornée)", "e^x (x limité à ±30)", "e^x",
        _exp_bornee, _dexp_bornee,
        "croissante", "Fonction exponentielle",
        "Croissance explosive ; utile pour modéliser des phénomènes multiplicatifs, mais instable.",
        "]0 ; +∞[", "torch.exp(torch.clamp(x, -30, 30))", "xavier"),
    FonctionMath(
        "symlog", "Logarithme symétrique", "signe(x)·ln(1 + |x|)", "1 / (1 + |x|)",
        lambda x: np.sign(x) * np.log1p(np.abs(x)), lambda x: 1.0 / (1.0 + np.abs(x)),
        "logarithmique", "Compression de dynamique (audio, finance)",
        "Écrase les grandes valeurs sans jamais saturer complètement : robuste aux valeurs extrêmes.",
        "]-∞ ; +∞[", "torch.sign(x) * torch.log1p(torch.abs(x))", "xavier"),
    FonctionMath(
        "bent_identity", "Identité courbée", "(√(x² + 1) - 1)/2 + x", "x / (2√(x² + 1)) + 1",
        lambda x: (np.sqrt(x * x + 1.0) - 1.0) / 2.0 + x, lambda x: x / (2.0 * np.sqrt(x * x + 1.0)) + 1.0,
        "lisse", "Variante lisse de la Leaky ReLU",
        "Presque linéaire mais légèrement courbée : non linéaire sans jamais bloquer le gradient.",
        "]-∞ ; +∞[", "(torch.sqrt(x * x + 1) - 1) / 2 + x", "xavier"),
    FonctionMath(
        "lisht", "LiSHT", "x·tanh(x)", "tanh(x) + x·(1 - tanh²(x))",
        lambda x: x * np.tanh(x), lambda x: np.tanh(x) + x * (1.0 - np.tanh(x) ** 2),
        "lisse", "Roy et al. (2019)",
        "Symétrique et non bornée, en forme de U arrondi.",
        "[0 ; +∞[", "x * torch.tanh(x)", "xavier"),
]

CATALOGUE: dict[str, FonctionMath] = {f.id: f for f in _LISTE}


def obtenir(identifiant: str) -> FonctionMath:
    """Renvoie la fonction du catalogue portant cet identifiant (erreur claire sinon)."""
    try:
        return CATALOGUE[identifiant]
    except KeyError as exc:
        connues = ", ".join(CATALOGUE)
        raise KeyError(f"Fonction inconnue « {identifiant} ». Fonctions disponibles : {connues}") from exc


def lister(derivables_seulement: bool = False) -> list[FonctionMath]:
    return [f for f in _LISTE if f.derivable or not derivables_seulement]


def derivee_numerique(fonction: FonctionMath, x: Tableau, h: float = 1e-5) -> Tableau:
    """Dérivée approchée par différence centrée : (f(x+h) - f(x-h)) / 2h.

    Sert à VÉRIFIER que les dérivées écrites à la main sont justes (voir les tests).
    """
    return (fonction.f(x + h) - fonction.f(x - h)) / (2 * h)
