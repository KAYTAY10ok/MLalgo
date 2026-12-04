"""Le programme complet de bout en bout, puis l'export et son rechargement."""
import io
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

import numpy as np

from mlalgo.console import saisie
from mlalgo.export.exporteur import charger_modele
from mlalgo.pipeline import Options, executer_pipeline
from mlalgo.taches import creer_tache


class TestPipeline(unittest.TestCase):
    def test_pipeline_complet_export_et_rechargement(self):
        saisie.ModeSaisie.automatique = True
        with tempfile.TemporaryDirectory() as d:
            o = Options(nb_essais=60, nb_essais_hyper=3, epoques_hyper=3, epoques_finales=10, mode_archi="rapide",
                        interactif=False, galerie=False, dossier_export=d, affichage="resume")
            with redirect_stdout(io.StringIO()) as sortie:
                ctx = executer_pipeline(creer_tache("tableau"), o)
            texte = sortie.getvalue()
            for etape in range(1, 9):
                self.assertIn(f"ÉTAPE {etape}/8", texte)
            dossier = ctx["dossier"]
            for nom in ("modele.json", "poids.npz", "journal_essais.csv", "console.txt", "PROMPT_POUR_IA.md",
                        "inference_numpy.py", "reconstruction_pytorch.py"):
                self.assertTrue(os.path.exists(os.path.join(dossier, nom)), nom)
            modele, bp = charger_modele(dossier)
            X = ctx["donnees"].X[:10]
            np.testing.assert_allclose(modele.predire(X), ctx["modele"].predire(X), rtol=1e-12)
            self.assertEqual(bp["format"], "MLALGO-BLUEPRINT")
            self.assertEqual(len(bp["banc_essai_fonctions"]["classement"]), 27)
            self.assertIn("niveaux", bp["plan_extension"])
            code = subprocess.call([sys.executable, os.path.join(dossier, "inference_numpy.py"), "--verifier"],
                                   stdout=subprocess.DEVNULL)
            self.assertEqual(code, 0)


if __name__ == "__main__":
    unittest.main()
