"""
CONSTRUCTION PROGRESSIVE DU RÉSEAU (« fabriquer petit à petit les neurones »).

Au lieu de deviner la taille du réseau à l'avance, on le fait POUSSER :

1. On part du plus petit réseau possible : les entrées, UN seul neurone caché,
   et les sorties.
2. On l'entraîne et on mesure sa perte sur la validation.
3. On essaie de le faire grandir :
     * ÉLARGIR  : doubler le nombre de neurones de la couche active ;
     * APPROFONDIR : ajouter une nouvelle couche cachée.
   Les nouveaux neurones sont branchés sans casser ce qui a été appris
   (voir ``Reseau.elargir`` / ``Reseau.approfondir``).
4. Pour juger honnêtement, on entraîne EN MÊME TEMPS un « témoin » : la
   version actuelle SANS croissance, avec exactement le même entraînement
   (mêmes époques, même ordre des exemples). C'est le principe du groupe
   témoin en science : sans lui, on croirait que la croissance aide alors que
   c'est simplement l'entraînement supplémentaire.
   Si la version agrandie bat le témoin d'au moins ``tolerance`` (1 % par
   défaut), on la GARDE. Sinon on la JETTE (le témoin devient la base) et on
   essaie l'autre type de croissance.
5. On s'arrête après ``patience`` échecs consécutifs (le réseau a atteint la
   taille utile pour ces données), ou si la mémoire de la machine deviendrait
   insuffisante, ou si l'utilisateur appuie sur Ctrl+C.

Il n'y a aucune limite fixe : en mode « géant », la patience est grande et la
tolérance minuscule, le réseau grandit tant que la mémoire le permet.
C'est une version simple des « réseaux constructifs » (Cascade-Correlation,
Fahlman & Lebiere 1990 ; Net2Net, Chen et al. 2015).
"""
from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass

import numpy as np

from ..console import affichage_reseau as ar
from ..console.style import alerte, c, format_entier, format_octets, info, succes
from ..reseau.metriques import format_score, nom_score
from .entraineur import ConfigEntrainement, entrainer
from .reseau import Reseau


@dataclass
class LimitesArchitecture:
    mode: str = "auto"                       # auto | geant | personnalise
    max_couches: int | None = None           # None = pas de limite
    max_neurones_par_couche: int | None = None
    max_parametres: int | None = None
    patience: int = 4                        # échecs consécutifs avant l'arrêt
    tolerance: float = 0.005                 # amélioration relative minimale pour garder une croissance
    fraction_ram: float = 0.5                # part de la RAM libre qu'on s'autorise à utiliser
    epoques_par_etape: int = 30
    max_neurones_detailles: int = 4          # fiches de neurones affichées à chaque ajout

    @classmethod
    def depuis_mode(cls, mode: str, **kw) -> "LimitesArchitecture":
        if mode == "geant":
            base = dict(patience=10, tolerance=0.0, epoques_par_etape=40, fraction_ram=0.7)
        elif mode == "rapide":
            base = dict(patience=2, tolerance=0.02, epoques_par_etape=12)
        else:
            base = {}
        base.update({k: v for k, v in kw.items() if v is not None})
        return cls(mode=mode, **base)

    def vers_dict(self) -> dict:
        return asdict(self)


def memoire_disponible() -> int | None:
    """Mémoire vive libre en octets (Linux : /proc/meminfo ; sinon sysconf ; sinon inconnue)."""
    try:
        with open("/proc/meminfo") as f:
            for ligne in f:
                if ligne.startswith("MemAvailable"):
                    return int(ligne.split()[1]) * 1024
    except OSError:
        pass
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        return None


def memoire_estimee(reseau: Reseau, taille_lot: int, n_exemples: int) -> int:
    """Estimation grossière (octets) de la mémoire nécessaire pour entraîner ce réseau.

    Paramètres ×6 : poids, gradients, 2 moments d'Adam, copie « meilleure version », copie de sécurité.
    Plus les activations d'un lot et d'un paquet de prédiction.
    """
    largeur_max = max(reseau.tailles)
    return 8 * (6 * reseau.nb_parametres + 3 * taille_lot * sum(reseau.tailles) + min(n_exemples, 4096) * largeur_max * 2)


class ConstructeurProgressif:
    def __init__(self, activation: str, init: str, echelle: float, config: ConfigEntrainement,
                 limites: LimitesArchitecture, graine: int = 0, verbeux: bool = True):
        self.activation = activation
        self.init = init
        self.echelle = echelle
        self.config = config
        self.limites = limites
        self.rng = np.random.default_rng(graine)
        self.verbeux = verbeux
        self.journal: list[dict] = []

    def _dire(self, texte: str = "") -> None:
        if self.verbeux:
            print(texte, flush=True)

    def _entrainer(self, reseau: Reseau, p, graine: int | None = None) -> tuple[float, float, bool, float]:
        graine = int(self.rng.integers(1 << 30)) if graine is None else graine
        cfg = ConfigEntrainement(**{**self.config.vers_dict(), "epoques": self.limites.epoques_par_etape,
                                    "patience": max(4, self.limites.epoques_par_etape // 4), "graine": graine})
        t0 = time.perf_counter()
        hist = entrainer(reseau, p.X_train, p.Y_train, p.X_val, p.Y_val, p.y_val, cfg)
        duree = (time.perf_counter() - t0) * 1000
        if not hist.perte_val:
            return float("inf"), float("nan"), hist.interrompu, duree
        i = hist.meilleure_epoque
        return hist.meilleure_perte_val, hist.score_val[i], hist.interrompu, duree

    def _verifier_ressources(self, reseau: Reseau, n_exemples: int) -> str | None:
        """Renvoie un message si le réseau dépasse une limite, sinon None."""
        L = self.limites
        if L.max_parametres and reseau.nb_parametres > L.max_parametres:
            return f"limite de {format_entier(L.max_parametres)} paramètres atteinte"
        libre = memoire_disponible()
        besoin = memoire_estimee(reseau, self.config.taille_lot, n_exemples)
        if libre is not None and besoin > L.fraction_ram * libre:
            return f"mémoire insuffisante (besoin ≈ {format_octets(besoin)}, libre {format_octets(libre)})"
        return None

    def _noter(self, etape, action, reseau, perte, score, accepte, duree_ms):
        self.journal.append({"etape": etape, "action": action, "tailles": reseau.tailles,
                             "nb_parametres": reseau.nb_parametres, "perte_val": float(perte),
                             "score_val": float(score), "accepte": bool(accepte), "duree_ms": float(duree_ms)})

    def construire(self, p, type_tache: str, noms_entrees=None, noms_sorties=None) -> Reseau:
        """Fait pousser le réseau sur la partition ``p`` et renvoie la meilleure version."""
        L = self.limites
        sc_nom = nom_score(type_tache)

        # --- Étape 0 : le plus petit réseau possible ------------------------
        reseau = Reseau.creer(p.n_entrees, [1], p.n_sorties, self.activation, type_tache, self.init, self.rng, self.echelle)
        self._dire(info(f"Création de {format_entier(p.n_entrees)} neurones d'ENTRÉE (un par colonne du tableau de données)."))
        self._dire(ar.carte_neurone(reseau, 0, 0, noms_entrees, "Neurone C1·N1 — le tout premier neurone caché"))
        self._dire(info(f"Création de {p.n_sorties} neurone(s) de SORTIE, reliés au neurone C1·N1 par "
                        f"{reseau.couches[-1].W.size} liaison(s)."))
        perte, score, interrompu, duree = self._entrainer(reseau, p)
        self._noter(0, "création (1 neurone)", reseau, perte, score, True, duree)
        self._dire(succes(f"Étape 0 : 1 neurone → perte val. {perte:.5f}, {sc_nom} {format_score(type_tache, score)} "
                          f"({duree:.0f} ms)"))
        meilleur, meilleure_perte = reseau, perte

        couche_active = 0
        echecs = 0
        derniere = ("creation", True)
        bloque = {"elargir": False, "approfondir": False}
        etape = 0
        try:
            while echecs < L.patience and not interrompu:
                etape += 1
                largeur = meilleur.couches[couche_active].n_sorties
                peut_elargir = not bloque["elargir"] and (L.max_neurones_par_couche is None or largeur < L.max_neurones_par_couche)
                peut_approfondir = not bloque["approfondir"] and (L.max_couches is None or meilleur.nb_couches_cachees < L.max_couches)
                if derniere == ("elargir", False) and peut_approfondir:
                    action = "approfondir"
                elif peut_elargir:
                    action = "elargir"
                elif peut_approfondir:
                    action = "approfondir"
                else:
                    self._dire(info("Plus aucune croissance possible dans les limites fixées."))
                    break

                candidat = meilleur.copier()
                if action == "elargir":
                    # Après un approfondissement raté, on pousse plus fort (×4 au lieu de ×2).
                    k = largeur * (3 if derniere == ("approfondir", False) else 1)
                    if L.max_neurones_par_couche:
                        k = min(k, L.max_neurones_par_couche - largeur)
                    nouveaux = candidat.elargir(couche_active, max(1, k), self.rng)
                    libelle = f"élargir C{couche_active + 1} +{len(nouveaux)}"
                else:
                    position = candidat.nb_couches_cachees - 1
                    nouvelle = candidat.approfondir(position, self.rng)
                    libelle = f"nouvelle couche C{nouvelle + 1}"

                probleme = self._verifier_ressources(candidat, len(p.X_train))
                if probleme:
                    self._dire(alerte(f"Croissance « {action} » impossible : {probleme}."))
                    bloque[action] = True
                    etape -= 1
                    continue

                self._dire(c(f"\n── Étape {etape} : {libelle} ──", "gras", "cyan_vif"))
                if action == "elargir":
                    for j in nouveaux[: L.max_neurones_detailles]:
                        self._dire(ar.carte_neurone(candidat, couche_active, j, noms_entrees))
                    if len(nouveaux) > L.max_neurones_detailles:
                        reste = len(nouveaux) - L.max_neurones_detailles
                        self._dire(c(f"    … et {format_entier(reste)} autre(s) neurone(s) créé(s) de la même façon "
                                     f"({format_entier(reste * candidat.couches[couche_active].n_entrees)} liaisons entrantes).", "gris"))
                else:
                    w = candidat.couches[nouvelle].n_sorties
                    self._dire(info(f"Insertion de la couche C{nouvelle + 1} : {w} neurones, {format_entier(w * w)} "
                                    f"liaisons initialisées ≈ identité (le signal traverse sans être déformé)."))
                self._dire(c("    " + candidat.description(), "gris"))

                # TÉMOIN : la version actuelle, entraînée exactement autant mais SANS croissance.
                # Sans lui, on attribuerait à la croissance un progrès dû simplement à plus d'entraînement.
                graine = int(self.rng.integers(1 << 30))
                temoin = meilleur.copier()
                perte_t, score_t, interrompu, duree_t = self._entrainer(temoin, p, graine)
                perte, score, interrompu2, duree = self._entrainer(candidat, p, graine)
                interrompu = interrompu or interrompu2
                if np.isfinite(perte_t) and perte_t < meilleure_perte:
                    meilleur, meilleure_perte = temoin, perte_t   # le témoin a progressé : on le garde comme base
                amelioration = (meilleure_perte - perte) / max(abs(meilleure_perte), 1e-12)
                accepte = bool(np.isfinite(perte) and amelioration > L.tolerance)
                self._noter(etape, libelle, candidat, perte, score, accepte, duree + duree_t)
                resume = (f"perte val. {perte:.5f} contre {meilleure_perte:.5f} sans croissance (témoin : {perte_t:.5f}) "
                          f"→ {amelioration * 100:+.2f} %, {sc_nom} {format_score(type_tache, score)}, {duree + duree_t:.0f} ms")
                if accepte:
                    meilleur, meilleure_perte = candidat, perte
                    if action == "approfondir":
                        couche_active = nouvelle
                    echecs = 0
                    self._dire(succes(f"Gardé : {resume}"))
                else:
                    echecs += 1
                    self._dire(alerte(f"Rejeté (amélioration < {L.tolerance * 100:.2f} %) : {resume} — "
                                      f"on garde la version sans croissance ({echecs}/{L.patience} échecs)"))
                derniere = (action, accepte)
        except KeyboardInterrupt:
            interrompu = True
        if interrompu:
            self._dire(alerte("Construction interrompue (Ctrl+C) : on garde la meilleure version trouvée."))
        return meilleur
