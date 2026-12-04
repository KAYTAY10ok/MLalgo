"""Le réseau : rétropropagation vérifiée numériquement, apprentissage, croissance."""
import unittest

import numpy as np

from mlalgo.reseau.entraineur import ConfigEntrainement, entrainer, evaluer
from mlalgo.reseau.neurone import Neurone
from mlalgo.reseau.optimiseurs import OPTIMISEURS, creer_optimiseur
from mlalgo.reseau.pertes import perte_et_gradient
from mlalgo.reseau.reseau import Reseau


def gradient_numerique(reseau, X, Y, i_couche, nom, h=1e-6):
    param = getattr(reseau.couches[i_couche], nom)
    grad = np.zeros_like(param)
    it = np.nditer(param, flags=["multi_index"])
    for _ in it:
        idx = it.multi_index
        ancien = param[idx]
        param[idx] = ancien + h
        p_plus, _ = perte_et_gradient(reseau.propager(X), Y, reseau.type_tache)
        param[idx] = ancien - h
        p_moins, _ = perte_et_gradient(reseau.propager(X), Y, reseau.type_tache)
        param[idx] = ancien
        grad[idx] = (p_plus - p_moins) / (2 * h)
    return grad


class TestRetropropagation(unittest.TestCase):
    def verifier(self, type_tache, activation):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(7, 4))
        if type_tache == "classification":
            Y = np.eye(3)[rng.integers(0, 3, 7)]
            n_sorties = 3
        else:
            Y = rng.normal(size=(7, 1))
            n_sorties = 1
        reseau = Reseau.creer(4, [5, 3], n_sorties, activation, type_tache, rng=rng)
        _, grad = perte_et_gradient(reseau.propager(X), Y, type_tache)
        reseau.retropropager(grad)
        for i in range(len(reseau.couches)):
            for nom, analytique in (("W", reseau.couches[i].dW), ("b", reseau.couches[i].db)):
                numerique = gradient_numerique(reseau, X, Y, i, nom)
                np.testing.assert_allclose(analytique, numerique, rtol=1e-4, atol=1e-7,
                                           err_msg=f"{type_tache}/{activation} couche {i} {nom}")

    def test_gradients_regression_et_classification(self):
        for activation in ("tanh", "gelu", "sigmoide", "sinus", "softplus", "mish"):
            for type_tache in ("regression", "classification"):
                with self.subTest(activation=activation, type=type_tache):
                    self.verifier(type_tache, activation)


class TestApprentissage(unittest.TestCase):
    def test_xor_appris_avec_une_couche_cachee(self):
        X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
        y = np.array([0, 1, 1, 0])
        Y = np.eye(2)[y]
        reseau = Reseau.creer(2, [8], 2, "tanh", "classification", rng=np.random.default_rng(1))
        entrainer(reseau, X, Y, X, Y, y, ConfigEntrainement(taux=0.05, epoques=600, taille_lot=4, patience=600))
        _, score = evaluer(reseau, X, Y, y)
        self.assertEqual(score, 1.0)

    def test_tous_les_optimiseurs_font_baisser_la_perte(self):
        rng = np.random.default_rng(2)
        X = rng.normal(size=(200, 3))
        Y = (X @ np.array([[1.0], [-2.0], [0.5]])) + 0.3
        for nom in OPTIMISEURS:
            with self.subTest(optimiseur=nom):
                reseau = Reseau.creer(3, [8], 1, "relu", "regression", rng=np.random.default_rng(3))
                avant, _ = evaluer(reseau, X, Y, Y[:, 0])
                taux = {"sgd": 0.05, "momentum": 0.01, "rmsprop": 0.003, "adam": 0.01}[nom]
                entrainer(reseau, X, Y, X, Y, Y[:, 0], ConfigEntrainement(taux=taux, optimiseur=nom, epoques=30))
                apres, _ = evaluer(reseau, X, Y, Y[:, 0])
                self.assertLess(apres, avant * 0.5)

    def test_l2_reduit_les_poids(self):
        rng = np.random.default_rng(4)
        reseau = Reseau.creer(3, [4], 1, "relu", "regression", rng=rng)
        for c in reseau.couches:
            c.dW, c.db = np.zeros_like(c.W), np.zeros_like(c.b)
        norme = np.abs(reseau.couches[0].W).sum()
        creer_optimiseur("sgd", 0.1, l2=0.5).pas(reseau)
        self.assertLess(np.abs(reseau.couches[0].W).sum(), norme)


class TestCroissance(unittest.TestCase):
    def test_elargir_preserve_presque_la_sortie(self):
        rng = np.random.default_rng(5)
        reseau = Reseau.creer(4, [3], 2, "gelu", "classification", rng=rng)
        X = rng.normal(size=(20, 4))
        avant = reseau.predire_brut(X)
        nouveaux = reseau.elargir(0, 5, rng, echelle_sortie=0.0)
        self.assertEqual(nouveaux, [3, 4, 5, 6, 7])
        self.assertEqual(reseau.tailles, [4, 8, 2])
        np.testing.assert_allclose(reseau.predire_brut(X), avant, atol=1e-12)

    def test_approfondir_relu_preserve_exactement_la_sortie(self):
        rng = np.random.default_rng(6)
        reseau = Reseau.creer(4, [6], 1, "relu", "regression", rng=rng)
        X = rng.normal(size=(20, 4))
        avant = reseau.predire_brut(X)
        reseau.approfondir(0, rng, bruit=0.0)
        self.assertEqual(reseau.tailles, [4, 6, 6, 1])
        np.testing.assert_allclose(reseau.predire_brut(X), avant, atol=1e-12)

    def test_copie_independante(self):
        reseau = Reseau.creer(3, [4], 1, "tanh", "regression", rng=np.random.default_rng(7))
        copie = reseau.copier()
        copie.couches[0].W += 1.0
        self.assertFalse(np.allclose(copie.couches[0].W, reseau.couches[0].W))


class TestNeuronePedagogique(unittest.TestCase):
    def test_calcul_a_la_main(self):
        n = Neurone([0.5, -1.0], 0.25, "identite")
        z, a, lignes = n.calculer([2.0, 1.0])
        self.assertAlmostEqual(z, 0.25)
        self.assertAlmostEqual(a, 0.25)
        self.assertTrue(lignes)

    def test_un_pas_fait_baisser_la_perte(self):
        n = Neurone([0.8, -0.4, 0.3], 0.1, "sigmoide")
        perte_avant, _ = n.apprendre([1.0, 2.0, -1.5], 1.0, 0.5)
        _, a, _ = n.calculer([1.0, 2.0, -1.5])
        self.assertLess((a - 1.0) ** 2, perte_avant)


if __name__ == "__main__":
    unittest.main()
