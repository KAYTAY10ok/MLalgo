"""Le tableau des fonctions : chaque dérivée écrite à la main doit être juste."""
import unittest

import numpy as np

from mlalgo.export.exporteur import NUMPY_EXPR
from mlalgo.fonctions.catalogue import CATALOGUE, derivee_numerique, lister, obtenir


class TestCatalogue(unittest.TestCase):
    def test_au_moins_25_fonctions(self):
        self.assertGreaterEqual(len(CATALOGUE), 25)

    def test_derivees_analytiques_egales_aux_derivees_numeriques(self):
        # On évite les points où certaines fonctions ont un angle (0 pour ReLU, ±1 pour hard tanh, 6 pour ReLU6…).
        x = np.linspace(-4.3, 4.3, 301)
        x = x[np.min(np.abs(x[:, None] - np.array([0.0, 1.0, -1.0, 6.0])[None, :]), axis=1) > 1e-2]
        for f in lister(derivables_seulement=True):
            with self.subTest(fonction=f.id):
                analytique = f.df(x)
                numerique = derivee_numerique(f, x)
                np.testing.assert_allclose(analytique, numerique, rtol=1e-4, atol=1e-4)

    def test_valeurs_finies_meme_pour_de_grandes_entrees(self):
        x = np.array([-1e4, -50.0, -1.0, 0.0, 1.0, 50.0])
        for f in lister():
            if f.id in ("carre", "lisht", "bent_identity", "valeur_absolue", "identite", "leaky_relu", "selu", "elu",
                        "relu", "snake", "softplus", "gelu", "swish", "mish", "symlog"):
                continue  # non bornées : de grandes valeurs sont normales
            with self.subTest(fonction=f.id):
                self.assertTrue(np.all(np.isfinite(f.f(x))))
                self.assertTrue(np.all(np.isfinite(f.df(x))))

    def test_sigmoide_stable(self):
        s = obtenir("sigmoide").f(np.array([-1000.0, 0.0, 1000.0]))
        np.testing.assert_allclose(s, [0.0, 0.5, 1.0])

    def test_expressions_numpy_de_l_export_identiques(self):
        x = np.linspace(-6, 6, 501)
        for fid, f in CATALOGUE.items():
            with self.subTest(fonction=fid):
                np.testing.assert_allclose(eval(NUMPY_EXPR[fid], {"np": np, "x": x}), f.f(x), atol=1e-12)

    def test_fonction_inconnue(self):
        with self.assertRaises(KeyError):
            obtenir("nexiste_pas")


if __name__ == "__main__":
    unittest.main()
