"""Le banc d'essai : sonde, recherche en 3 tours, exécution parallèle."""
import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout

import numpy as np

from mlalgo.banc import sonde
from mlalgo.banc.executeur import Executeur
from mlalgo.banc.recherche_fonctions import ConfigBanc, lancer_banc
from mlalgo.banc.recherche_hyper import ConfigHyper, lancer_hyper
from mlalgo.donnees.jeu_de_donnees import JeuDeDonnees


def jeu_sinus(n=400):
    rng = np.random.default_rng(0)
    x = rng.uniform(-3, 3, n)
    return JeuDeDonnees("sinus", x[:, None], np.sin(2 * x), "regression", ["x"], "y")


class TestSonde(unittest.TestCase):
    def test_identite_parfaite_sur_donnees_lineaires(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(300, 3))
        jeu = JeuDeDonnees("lin", X, X @ np.array([1.0, -2.0, 0.5]), "regression", ["a", "b", "c"], "y")
        sonde.initialiser_travailleur(sonde.preparer_donnees(jeu.partitionner(), "regression"))
        self.assertGreater(sonde.score_sonde("identite", 1.0, 0.5, 8, 1e-6, 0), 0.999)

    def test_essai_chronometre(self):
        sonde.initialiser_travailleur(sonde.preparer_donnees(jeu_sinus().partitionner(), "regression"))
        r = sonde.evaluer_sonde({"num": 1, "tour": 1, "fonction": "sinus", "echelle": 2.0, "biais": 1.0,
                                 "neurones": 16, "lambda": 1e-4, "graine": 0})
        self.assertGreater(r["score"], 0.9)
        self.assertGreater(r["duree_ms"], 0.0)


class TestRecherche(unittest.TestCase):
    def test_banc_complet_et_journal(self):
        p = jeu_sinus().partitionner()
        with tempfile.TemporaryDirectory() as d:
            journal = os.path.join(d, "journal.csv")
            with redirect_stdout(io.StringIO()):
                res = lancer_banc(p, "regression", ConfigBanc(nb_essais=120, affichage="resume", journal_csv=journal))
            with open(journal, encoding="utf-8") as f:
                self.assertEqual(len(f.readlines()), 121)  # en-tête + 120 essais
        self.assertEqual(res.nb_essais, 120)
        self.assertEqual(len(res.classement), 27)
        self.assertNotIn("heaviside", res.classement_reseau)
        # Sur une sinusoïde, une fonction lisse/périodique doit battre l'identité.
        self.assertLess(res.classement.index(res.classement_reseau[0]), res.classement.index("identite"))

    def test_execution_parallele(self):
        p = jeu_sinus(200).partitionner()
        donnees = sonde.preparer_donnees(p, "regression")
        essais = [{"num": i, "tour": 1, "fonction": "tanh", "echelle": 1.0, "biais": 1.0, "neurones": 8,
                   "lambda": 1e-3, "graine": i} for i in range(40)]
        recus = []
        with Executeur(donnees, processus=2) as ex:
            ex.executer(sonde.evaluer_sonde, essais, recus.append)
        self.assertEqual(sorted(r["num"] for r in recus), list(range(40)))

    def test_hyperparametres(self):
        p = jeu_sinus().partitionner()
        with redirect_stdout(io.StringIO()):
            res = lancer_hyper(p, "regression", ["tanh", "sinus"], {}, ConfigHyper(nb_essais=4, epoques=3, affichage="resume"))
        self.assertEqual(len(res.essais), 4)
        self.assertIn(res.meilleur["fonction"], ("tanh", "sinus"))


if __name__ == "__main__":
    unittest.main()
