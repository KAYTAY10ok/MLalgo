"""Le plan d'extension doit proposer des paliers proches du facteur annoncé (×10, ×100…)."""
import math
import unittest

import numpy as np

from mlalgo.export.plan_extension import ajuster_loi_echelle, nb_parametres_mlp, plan_extension
from mlalgo.reseau.reseau import Reseau


class TestPlanExtension(unittest.TestCase):
    def test_paliers_proches_du_facteur(self):
        rng = np.random.default_rng(0)
        for tailles in ([3, 4, 1], [42, 16, 2], [11, 16, 16, 16, 1]):
            r = Reseau.creer(tailles[0], tailles[1:-1], tailles[-1], "relu", "regression", rng=rng)
            plan = plan_extension(r, [], 1000, "relu", {"taux": 1e-3, "optimiseur": "adam"}, [])
            for niveau, facteur in zip(plan["niveaux"], (10, 100, 1000, 1_000_000)):
                self.assertEqual(niveau["nb_parametres"], nb_parametres_mlp(niveau["tailles"]))
                rapport = niveau["nb_parametres"] / r.nb_parametres
                # À un facteur 1,6 près (les largeurs sont entières, puis multiples de 64 au-delà de 64).
                self.assertLess(abs(math.log(rapport / facteur)), math.log(1.6), (tailles, niveau["nom"], rapport))

    def test_loi_echelle_retrouve_l_exposant(self):
        journal = [{"nb_parametres": p, "perte_val": 3.0 * p ** -0.5, "accepte": True} for p in (10, 100, 1000)]
        loi = ajuster_loi_echelle(journal)
        self.assertAlmostEqual(loi["alpha"], 0.5, places=6)
        self.assertAlmostEqual(loi["a"], 3.0, places=6)


if __name__ == "__main__":
    unittest.main()
