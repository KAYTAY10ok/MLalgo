"""L'analyseur d'expressions : juste, et impossible à détourner."""
import math
import unittest

import numpy as np

from mlalgo.taches.expression import ErreurExpression, Expression, evaluer


class TestExpression(unittest.TestCase):
    def test_priorites_et_associativite(self):
        cas = {"2+3*4": 14, "(2+3)*4": 20, "2^3^2": 512, "-2^2": -4, "2*-3": -6, "3-2-1": 0, "8/4/2": 1,
               "2**10": 1024, "10%3": 1, "-(-3)": 3, "1e-3*1000": 1, ".5*4": 2}
        for texte, attendu in cas.items():
            with self.subTest(texte=texte):
                self.assertAlmostEqual(evaluer(texte), attendu)

    def test_fonctions_et_constantes(self):
        self.assertAlmostEqual(evaluer("sin(pi/2) + cos(0) + exp(0) + ln(e)"), 4)
        self.assertAlmostEqual(evaluer("max(2, 5) - min(1, 3) + pow(2, 3) + sqrt(16)"), 16)

    def test_variables_vectorisees(self):
        e = Expression("x^2 + y")
        self.assertEqual(e.variables, ["x", "y"])
        np.testing.assert_allclose(e(x=np.array([1.0, 2.0]), y=np.array([10.0, 20.0])), [11.0, 24.0])

    def test_erreurs_claires(self):
        for mauvais in ["2+", "(2", "2)", "foo(2)", "__import__('os')", "2 3", "x y"]:
            with self.subTest(texte=mauvais), self.assertRaises(ErreurExpression):
                evaluer(mauvais, {"x": 1.0, "y": 2.0})

    def test_notation_polonaise(self):
        self.assertEqual(Expression("2*sin(x)^2").notation_polonaise(), "2 x sin 2 ^ *")

    def test_pas_d_eval_python(self):
        # Les noms Python dangereux ne sont jamais exécutés : ce sont juste des variables inconnues.
        with self.assertRaises(ErreurExpression):
            evaluer("os")
        self.assertTrue(math.isnan(evaluer("sqrt(-1)")))


if __name__ == "__main__":
    unittest.main()
