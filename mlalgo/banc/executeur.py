"""
EXÉCUTEUR D'ESSAIS : lance les essais un par un ou sur tous les cœurs du processeur.

* Mode séquentiel (1 processus) : simple, permet de limiter le DÉBIT
  (ex. 100 essais par seconde) pour regarder défiler les fonctions.
* Mode parallèle (N processus) : chaque cœur du processeur exécute des essais
  en même temps -> débit maximal de la machine. On utilise ``multiprocessing``
  avec la méthode « spawn » (identique sur Linux, macOS et Windows).

Le résultat de chaque essai est transmis à une fonction ``rappel`` dès qu'il
arrive, ce qui permet l'affichage en direct.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from typing import Callable, Iterable

from . import sonde


_VARIABLES_FILS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


def nb_coeurs() -> int:
    return os.cpu_count() or 1


class Executeur:
    def __init__(self, donnees: dict, processus: int = 1, debit_max_par_s: float = 0.0):
        self.donnees = donnees
        self.debit = float(debit_max_par_s or 0.0)
        # Limiter le débit n'a de sens qu'en séquentiel.
        self.processus = 1 if self.debit > 0 else max(1, int(processus))
        self.pool = None
        self._prochain = None

    def __enter__(self) -> "Executeur":
        if self.processus > 1:
            # Chaque processus doit utiliser UN seul fil de calcul pour l'algèbre linéaire (BLAS) :
            # sinon 4 processus × 4 fils se battraient pour 4 cœurs. Les processus « spawn » lisent
            # ces variables d'environnement au démarrage.
            anciens = {v: os.environ.get(v) for v in _VARIABLES_FILS}
            os.environ.update({v: "1" for v in _VARIABLES_FILS})
            try:
                ctx = mp.get_context("spawn")
                self.pool = ctx.Pool(self.processus, initializer=sonde.initialiser_processus, initargs=(self.donnees,))
            finally:
                for v, val in anciens.items():
                    if val is None:
                        os.environ.pop(v, None)
                    else:
                        os.environ[v] = val
        else:
            sonde.initialiser_travailleur(self.donnees)
        return self

    def __exit__(self, type_exc, exc, tb) -> None:
        if self.pool is not None:
            if type_exc is None:
                self.pool.close()
            else:
                self.pool.terminate()
            self.pool.join()
            self.pool = None

    def executer(self, fonction: Callable[[dict], dict], essais: list[dict], rappel: Callable[[dict], None]) -> None:
        """Exécute ``essais`` et appelle ``rappel(resultat)`` pour chacun (dans l'ordre d'arrivée)."""
        if not essais:
            return
        if self.pool is None:
            for essai in essais:
                if self.debit > 0:
                    self._attendre()
                rappel(fonction(essai))
        else:
            # Paquets assez gros pour limiter les échanges entre processus,
            # assez petits pour garder un affichage fluide.
            paquet = max(1, min(256, len(essais) // (self.processus * 8)))
            for resultat in self.pool.imap_unordered(fonction, essais, chunksize=paquet):
                rappel(resultat)

    def _attendre(self) -> None:
        """Régulateur de débit : dort juste ce qu'il faut pour ne pas dépasser N essais/seconde."""
        maintenant = time.perf_counter()
        if self._prochain is None:
            self._prochain = maintenant
        if self._prochain > maintenant:
            time.sleep(self._prochain - maintenant)
        self._prochain = max(self._prochain, maintenant) + 1.0 / self.debit


def calibrer(donnees: dict, generateur: Callable[[int], Iterable[dict]], duree_s: float = 0.5) -> tuple[float, float]:
    """Mesure combien d'essais par seconde UN cœur peut exécuter.

    Renvoie (essais_par_seconde_par_coeur, duree_moyenne_ms).
    """
    sonde.initialiser_travailleur(donnees)
    debut = time.perf_counter()
    n = 0
    total_ms = 0.0
    while time.perf_counter() - debut < duree_s:
        for essai in generateur(8):
            total_ms += sonde.evaluer_sonde(essai)["duree_ms"]
            n += 1
    ecoule = time.perf_counter() - debut
    return n / ecoule, total_ms / max(n, 1)
