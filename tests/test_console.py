"""L'affichage console : graphiques et tableaux bien formés."""
import unittest

import numpy as np

from mlalgo.console.graphiques import barres, carte_chaleur, histogramme, sparkline, tracer_courbes
from mlalgo.console.style import activer_unicode, longueur_visible
from mlalgo.console.tableau import tableau


class TestConsole(unittest.TestCase):
    def test_tableau_aligne(self):
        t = tableau(["a", "bbb"], [["1", "2"], ["333", "\x1b[32mvert\x1b[0m"]])
        largeurs = {longueur_visible(l) for l in t.split("\n")}
        self.assertEqual(len(largeurs), 1)

    def test_courbes_braille_et_ascii(self):
        x = np.linspace(-3, 3, 100)
        for unicode in (True, False):
            activer_unicode(unicode)
            g = tracer_courbes([(x, np.sin(x), "cyan", "sin"), (x, np.cos(x), None, "cos")], 40, 8, "test")
            self.assertIn("sin", g)
        activer_unicode(True)

    def test_autres_graphiques(self):
        v = np.random.default_rng(0).normal(size=100)
        self.assertEqual(len(sparkline(v, 20)), 20)
        self.assertTrue(histogramme(v, 5))
        self.assertTrue(barres(["a", "b"], [1.0, -0.5]))
        self.assertTrue(carte_chaleur(np.eye(5)))
        self.assertTrue(tracer_courbes([([0, 1], [float("nan"), 1.0], None, None)]))


if __name__ == "__main__":
    unittest.main()
