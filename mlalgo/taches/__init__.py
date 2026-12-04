"""
Registre des tâches (les BUTS concrets). Pour ajouter un objectif, crée une
classe héritant de :class:`~mlalgo.taches.base.Tache` et ajoute-la ici.
"""
from .annonces import TacheAnnonces
from .base import Tache
from .donnees_perso import TacheCSV, TacheTableau
from .manuscrit import TacheManuscrit
from .maths import TacheMaths
from .sauteur import TacheSauteur

CLASSES_TACHES = {cls.id: cls for cls in (TacheSauteur, TacheAnnonces, TacheMaths, TacheManuscrit, TacheCSV, TacheTableau)}


def creer_tache(identifiant: str) -> Tache:
    try:
        return CLASSES_TACHES[identifiant]()
    except KeyError as exc:
        raise KeyError(f"Tâche inconnue « {identifiant} ». Disponibles : {', '.join(CLASSES_TACHES)}") from exc
