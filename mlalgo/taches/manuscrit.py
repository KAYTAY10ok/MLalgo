"""
TÂCHE « MANUSCRIT » : lire des chiffres écrits à la main, puis des pages entières.

D'OÙ VIENNENT LES IMAGES ?
--------------------------
Sans connexion internet, le programme FABRIQUE des chiffres manuscrits :
chaque chiffre est décrit par des traits (comme un tracé de stylo), puis
déformé aléatoirement comme le ferait une main humaine :
    rotation, inclinaison (écriture penchée), taille, position, tremblement du
    tracé, épaisseur du stylo, bruit du papier.
Chaque image fait 16 × 16 pixels = 256 entrées pour le réseau.

Tu peux aussi utiliser le célèbre jeu de données MNIST (70 000 vrais chiffres
manuscrits) si tu as le fichier CSV (``label,pixel1,…,pixel784``) : le
programme le réduit automatiquement en 16 × 16.

LIRE UNE PAGE
-------------
1. Découper la page en LIGNES : on cherche les rangées de pixels sans encre
   (profil de projection horizontale).
2. Découper chaque ligne en CARACTÈRES : colonnes sans encre (projection verticale).
3. Recentrer chaque caractère dans une case 16 × 16.
4. Le réseau reconnaît chaque case ; on recolle le texte.
C'est le principe des premiers systèmes de reconnaissance optique (OCR).
Une page à toi peut être lue au format PGM (convertis ton scan avec GIMP ou
``convert page.jpg page.pgm``), en sachant que des chiffres synthétiques
préparent mal à une vraie écriture : utilise MNIST pour de meilleurs résultats.
"""
from __future__ import annotations

import os

import numpy as np

from ..console import saisie
from ..console.graphiques import carte_chaleur, image_demi_blocs, image_niveaux_gris, juxtaposer
from ..console.style import alerte, c, info, sous_titre, succes
from ..donnees.jeu_de_donnees import JeuDeDonnees
from .base import Tache

TAILLE = 16


def _arc(cx, cy, rx, ry, a0, a1, n=14):
    t = np.radians(np.linspace(a0, a1, n))
    return [(cx + rx * np.cos(a), cy + ry * np.sin(a)) for a in t]


# Tracés de référence de chaque chiffre (x vers la droite, y vers le BAS, dans un carré [0,1]²).
TRAITS = {
    0: [_arc(0.5, 0.5, 0.25, 0.37, 0, 360, 22)],
    1: [[(0.36, 0.26), (0.53, 0.1), (0.53, 0.9)]],
    2: [_arc(0.5, 0.31, 0.22, 0.2, 190, 390, 10) + [(0.25, 0.9), (0.79, 0.9)]],
    3: [_arc(0.48, 0.3, 0.21, 0.19, 200, 450, 10), _arc(0.48, 0.69, 0.25, 0.21, 270, 520, 12)],
    4: [[(0.63, 0.9), (0.63, 0.1), (0.2, 0.64), (0.8, 0.64)]],
    5: [[(0.74, 0.1), (0.33, 0.1), (0.3, 0.46)] + _arc(0.5, 0.65, 0.24, 0.24, 220, 520, 14)],
    6: [[(0.7, 0.12), (0.46, 0.26), (0.31, 0.5)] + _arc(0.5, 0.68, 0.21, 0.21, 180, 540, 18)],
    7: [[(0.2, 0.12), (0.8, 0.12), (0.43, 0.9)]],
    8: [_arc(0.5, 0.3, 0.19, 0.18, 0, 360, 16), _arc(0.5, 0.7, 0.23, 0.2, 0, 360, 18)],
    9: [_arc(0.5, 0.33, 0.21, 0.21, 0, 360, 16), [(0.71, 0.36), (0.62, 0.9)]],
}

_GRILLE = np.stack(np.meshgrid((np.arange(TAILLE) + 0.5) / TAILLE, (np.arange(TAILLE) + 0.5) / TAILLE), -1).reshape(-1, 2)


def dessiner_chiffre(chiffre: int, rng: np.random.Generator) -> np.ndarray:
    """Image 16×16 (valeurs 0 = papier, 1 = encre) d'un chiffre « écrit à la main »."""
    angle = np.radians(rng.normal(0, 9))
    inclinaison = rng.uniform(-0.3, 0.25)
    echelle = rng.uniform(0.78, 1.08)
    ex, ey = echelle * rng.uniform(0.85, 1.1), echelle * rng.uniform(0.92, 1.05)
    dx, dy = rng.uniform(-0.07, 0.07, 2)
    R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    S = np.array([[1.0, inclinaison], [0.0, 1.0]]) @ np.diag([ex, ey])
    M = R @ S
    segments = []
    for trait in TRAITS[chiffre]:
        P = np.array(trait) + rng.normal(0, 0.018, (len(trait), 2))     # tremblement de la main
        P = (P - 0.5) @ M.T + 0.5 + [dx, dy]
        segments.extend(zip(P[:-1], P[1:]))
    A = np.array([s[0] for s in segments])
    B = np.array([s[1] for s in segments])
    AB = B - A
    AP = _GRILLE[:, None, :] - A[None, :, :]
    t = np.clip((AP * AB).sum(-1) / np.maximum((AB * AB).sum(-1), 1e-12), 0, 1)
    proche = A[None] + t[..., None] * AB[None]
    d = np.sqrt(((_GRILLE[:, None, :] - proche) ** 2).sum(-1)).min(1)
    epaisseur = rng.uniform(0.04, 0.085)
    img = np.clip(1 - (d - epaisseur) / (0.75 / TAILLE), 0, 1) * rng.uniform(0.75, 1.0)
    img = np.clip(img + rng.normal(0, 0.04, img.shape), 0, 1)
    return img.reshape(TAILLE, TAILLE)


def redimensionner(img: np.ndarray, hauteur: int, largeur: int) -> np.ndarray:
    """Redimensionnement bilinéaire (moyenne pondérée des 4 pixels voisins)."""
    h, w = img.shape
    ys = np.clip((np.arange(hauteur) + 0.5) * h / hauteur - 0.5, 0, h - 1)
    xs = np.clip((np.arange(largeur) + 0.5) * w / largeur - 0.5, 0, w - 1)
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    fy, fx = (ys - y0)[:, None], (xs - x0)[None, :]
    haut = img[y0][:, x0] * (1 - fx) + img[y0][:, x1] * fx
    bas = img[y1][:, x0] * (1 - fx) + img[y1][:, x1] * fx
    return haut * (1 - fy) + bas * fy


def charger_mnist_csv(chemin: str, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Lit un CSV MNIST (label + 784 pixels 0-255) et réduit chaque image en 16×16."""
    X, y = [], []
    with open(chemin, encoding="utf-8") as f:
        for ligne in f:
            morceaux = ligne.strip().split(",")
            if len(morceaux) != 785 or not morceaux[0].isdigit():
                continue  # en-tête ou ligne invalide
            img = np.array(morceaux[1:], dtype=float).reshape(28, 28) / 255.0
            X.append(redimensionner(img, TAILLE, TAILLE).ravel())
            y.append(int(morceaux[0]))
            if len(y) >= n:
                break
    return np.array(X), np.array(y)


def composer_page(lignes_texte: list[str], rng: np.random.Generator) -> np.ndarray:
    """Écrit plusieurs lignes de chiffres sur une « page » (une grande image)."""
    largeur = max(len(t) for t in lignes_texte) * (TAILLE + 5) + 8
    hauteur = len(lignes_texte) * (TAILLE + 6) + 6
    page = np.zeros((hauteur, largeur))
    for i, texte in enumerate(lignes_texte):
        y = 4 + i * (TAILLE + 6) + int(rng.integers(0, 3))
        x = 4
        for ch in texte:
            if ch == " ":
                x += TAILLE // 2
                continue
            page[y:y + TAILLE, x:x + TAILLE] = np.maximum(page[y:y + TAILLE, x:x + TAILLE], dessiner_chiffre(int(ch), rng))
            x += TAILLE + int(rng.integers(2, 6))
    return page


def _plages(profil: np.ndarray, seuil: float) -> list[tuple[int, int]]:
    """Intervalles consécutifs où le profil dépasse le seuil (zones avec de l'encre)."""
    actif = profil > seuil
    plages, debut = [], None
    for i, a in enumerate(actif):
        if a and debut is None:
            debut = i
        elif not a and debut is not None:
            plages.append((debut, i))
            debut = None
    if debut is not None:
        plages.append((debut, len(actif)))
    return plages


def _case(bande: np.ndarray, x0: int, x1: int) -> np.ndarray:
    """Recentre le caractère (colonnes x0..x1 de la bande) dans une case 16×16."""
    morceau = bande[:, x0:x1]
    lignes = np.where(morceau.max(1) > 0.3)[0]
    if lignes.size:
        morceau = morceau[lignes[0]:lignes[-1] + 1]
    h, w = morceau.shape
    if h > TAILLE or w > TAILLE:  # trop grand : on réduit en gardant les proportions
        f = TAILLE / max(h, w)
        morceau = redimensionner(morceau, max(1, int(h * f)), max(1, int(w * f)))
        h, w = morceau.shape
    case = np.zeros((TAILLE, TAILLE))
    y0, x0c = (TAILLE - h) // 2, (TAILLE - w) // 2
    case[y0:y0 + h, x0c:x0c + w] = morceau
    return case


def segmenter_page(page: np.ndarray) -> list[list[np.ndarray]]:
    """Découpe la page en lignes puis en caractères (cases 16×16)."""
    resultat = []
    for y0, y1 in _plages(page.max(axis=1), 0.3):
        if y1 - y0 < 4:
            continue
        bande = page[y0:y1]
        if y1 - y0 > TAILLE + 4:  # ligne trop haute (scan) : on la ramène à ~14 pixels
            f = 14 / (y1 - y0)
            bande = redimensionner(bande, 14, max(1, int(bande.shape[1] * f)))
        cases = []
        for x0, x1 in _plages(bande.max(axis=0), 0.3):
            largeur = x1 - x0
            n = max(1, int(round(largeur / (TAILLE * 0.85)))) if largeur > TAILLE * 1.3 else 1
            for k in range(n):  # caractères collés : on coupe en parts égales
                a = x0 + k * largeur // n
                b = x0 + (k + 1) * largeur // n
                cases.append(_case(bande, a, b))
        resultat.append(cases)
    return resultat


def lire_pgm(chemin: str) -> np.ndarray:
    """Lit une image PGM (P2 texte ou P5 binaire) -> tableau 0 (papier) à 1 (encre)."""
    with open(chemin, "rb") as f:
        donnees = f.read()
    entete, mots, pos = [], [], 0
    while len(mots) < 4:
        fin = donnees.index(b"\n", pos)
        ligne = donnees[pos:fin].split(b"#")[0]
        mots += ligne.split()
        pos = fin + 1
    magique, w, h, maxi = mots[0], int(mots[1]), int(mots[2]), int(mots[3])
    if magique == b"P5":
        dtype = np.uint8 if maxi < 256 else ">u2"
        img = np.frombuffer(donnees[pos:], dtype=dtype, count=w * h).reshape(h, w).astype(float)
    elif magique == b"P2":
        img = np.array(donnees[pos:].split()[: w * h], dtype=float).reshape(h, w)
    else:
        raise ValueError("Format non reconnu : seuls les PGM P2/P5 sont acceptés.")
    img /= maxi
    if img.mean() > 0.5:  # fond clair (papier blanc) : on inverse pour que l'encre vaille 1
        img = 1 - img
    return np.clip((img - 0.15) / 0.7, 0, 1)


class TacheManuscrit(Tache):
    id = "manuscrit"
    nom = "Manuscrit — lire des chiffres et des pages écrites à la main"
    objectif = "Reconnaître des chiffres manuscrits (images 16×16) puis lire des pages entières."
    description = "256 entrées (pixels) par image, 10 classes (0 à 9)."
    nb_exemples_defaut = 6000

    def preparer(self, interactif: bool) -> None:
        self.parametres.setdefault("source", "synthetique")
        if interactif and not self.parametres.get("fixe") and saisie.oui_non("As-tu un fichier MNIST au format CSV à utiliser ?", False):
            chemin = saisie.texte("Chemin du fichier CSV MNIST", "mnist_train.csv")
            if os.path.exists(chemin):
                self.parametres.update({"source": "mnist", "chemin": chemin})
            else:
                print(alerte("Fichier introuvable : on utilise les chiffres synthétiques."))

    def generer_donnees(self, n: int, graine: int) -> JeuDeDonnees:
        rng = np.random.default_rng(graine)
        if self.parametres.get("source") == "mnist":
            X, y = charger_mnist_csv(self.parametres["chemin"], n)
            description = f"{len(y)} vrais chiffres MNIST réduits en 16×16."
        else:
            y = np.arange(n) % 10
            rng.shuffle(y)
            X = np.array([dessiner_chiffre(int(k), rng).ravel() for k in y])
            description = f"{n} chiffres manuscrits synthétiques 16×16 (rotation, inclinaison, épaisseur, bruit aléatoires)."
        noms = [f"px_{i // TAILLE}_{i % TAILLE}" for i in range(TAILLE * TAILLE)]
        return JeuDeDonnees("manuscrit", X, y, "classification", noms, "chiffre", [str(k) for k in range(10)],
                            description=description)

    def lire_page(self, modele, page: np.ndarray) -> list[str]:
        lignes = []
        for cases in segmenter_page(page):
            if not cases:
                continue
            X = np.array([cc.ravel() for cc in cases])
            pred = modele.predire(X)
            lignes.append("".join(modele.classes[p] for p in pred))
        return lignes

    def demontrer(self, modele, donnees, partition, interactif: bool) -> dict:
        from .base import demonstration_generique
        resultat = demonstration_generique(modele, donnees, partition, n_lignes=0)
        print(sous_titre("Quelques chiffres du test et la lecture du réseau"))
        idx = partition.indices_test[:8]
        proba = modele.probabilites(donnees.X[idx])
        blocs = []
        for k, i in enumerate(idx):
            p = int(proba[k].argmax())
            ok = p == donnees.y[i]
            img = image_niveaux_gris(donnees.X[i].reshape(TAILLE, TAILLE), double_largeur=False)
            blocs.append(img + "\n" + c(f"lu : {p} ({proba[k, p] * 100:.0f}%)", "vert_vif" if ok else "rouge_vif"))
        print(juxtaposer(blocs, 2))

        print(sous_titre("Ce que « regardent » les 6 neurones les plus influents (leurs 256 poids entrants en image 16×16)"))
        print(c("vert = ce pixel allumé EXCITE le neurone, rouge = il l'INHIBE", "gris"))
        reseau = modele.reseau
        influence = np.abs(reseau.couches[1].W).sum(axis=1)
        blocs = []
        for j in np.argsort(-influence)[:6]:
            poids = reseau.couches[0].W[:, j].reshape(TAILLE, TAILLE)
            blocs.append(c(f"neurone C1·N{j + 1}", "gras") + "\n" + carte_chaleur(np.repeat(poids, 2, axis=1), TAILLE, 2 * TAILLE))
        print(juxtaposer(blocs, 2))

        print(sous_titre("Lecture d'une page manuscrite complète (jamais vue)"))
        rng = np.random.default_rng(99)
        texte = ["".join(str(d) for d in rng.integers(0, 10, 8)) for _ in range(4)]
        page = composer_page(texte, rng)
        print("\n".join(image_demi_blocs(page)))
        lu = self.lire_page(modele, page)
        bons = total = 0
        for vrai, l in zip(texte, lu):
            marque = "".join(c(a, "vert_vif") if a == b else c(a, "rouge_vif") for a, b in zip(l, vrai))
            print(f"  écrit : {vrai}   lu par l'IA : {marque}")
            bons += sum(a == b for a, b in zip(l, vrai))
            total += len(vrai)
        taux = bons / max(total, 1)
        print(succes(f"Page lue à {taux * 100:.1f} % ({bons}/{total} chiffres)"))
        resultat["lecture_page"] = taux
        if interactif and saisie.oui_non("Dessiner ton propre chiffre dans la console ?", False):
            self.dessin_console(modele)
        return resultat

    def dessin_console(self, modele) -> None:
        print(info("Dessine sur 8 lignes de 8 caractères : « # » = encre, « . » = papier. Exemple pour un 1 :"))
        print(c("...##...\n..###...\n...##...\n...##...\n...##...\n...##...\n...##...\n..####..", "gris"))
        lignes = []
        while len(lignes) < 8:
            l = saisie.texte(f"ligne {len(lignes) + 1}", "........")
            lignes.append((l + "........")[:8])
        img = np.array([[1.0 if ch not in ". " else 0.0 for ch in l] for l in lignes])
        img16 = redimensionner(img, TAILLE, TAILLE)
        proba = modele.probabilites(img16.ravel()[None, :])[0]
        ordre = np.argsort(-proba)[:3]
        print(c(f"  → Je lis : {ordre[0]} ({proba[ordre[0]] * 100:.1f} %)", "vert_vif", "gras")
              + c(f"   puis {ordre[1]} ({proba[ordre[1]] * 100:.1f} %), {ordre[2]} ({proba[ordre[2]] * 100:.1f} %)", "gris"))

    def utiliser(self, modele) -> None:
        while True:
            choix = saisie.choisir("Que faire ?", [("page", "Lire une page générée au hasard"),
                                                  ("pgm", "Lire une page à moi (image .pgm)"),
                                                  ("dessin", "Dessiner un chiffre"), ("q", "Quitter")], "page")
            if choix == "q":
                return
            if choix == "dessin":
                self.dessin_console(modele)
                continue
            if choix == "pgm":
                chemin = saisie.texte("Chemin de l'image PGM", "page.pgm")
                try:
                    page = lire_pgm(chemin)
                except (OSError, ValueError) as exc:
                    print(alerte(str(exc)))
                    continue
            else:
                rng = np.random.default_rng()
                page = composer_page(["".join(str(d) for d in rng.integers(0, 10, 8)) for _ in range(3)], rng)
            print("\n".join(image_demi_blocs(page[:, :160])))
            for l in self.lire_page(modele, page):
                print(c("  lu : " + l, "vert_vif"))

    def conseils_extension(self) -> list[str]:
        return [
            "Remplacer le perceptron par un réseau convolutif (CNN : LeNet-5, puis ResNet) qui exploite la structure 2D.",
            "S'entraîner sur de vraies écritures (MNIST, EMNIST pour les lettres, IAM pour des lignes manuscrites).",
            "Pour des pages entières : détection de lignes + reconnaissance de séquences (CRNN + perte CTC) ou un "
            "Transformer vision-texte (TrOCR) qui lit une ligne sans segmentation caractère par caractère.",
            "Augmentation de données : déformations élastiques, flou, variations de contraste.",
        ]
