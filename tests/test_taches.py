"""Les tâches : données cohérentes, jeu faisable, lecture de page."""
import io
import unittest
from contextlib import redirect_stdout

import numpy as np

from mlalgo.taches import CLASSES_TACHES, creer_tache
from mlalgo.taches.manuscrit import composer_page, dessiner_chiffre, segmenter_page
from mlalgo.taches.sauteur import DEPART, generer_niveau, jouer


class TestTaches(unittest.TestCase):
    def test_toutes_les_taches_generent_des_donnees(self):
        for tid in CLASSES_TACHES:
            if tid == "csv":
                continue  # nécessite un fichier
            with self.subTest(tache=tid):
                with redirect_stdout(io.StringIO()):
                    jeu = creer_tache(tid).generer_donnees(300, 0)
                self.assertEqual(len(jeu.X), len(jeu.y))
                self.assertEqual(jeu.X.shape[1], len(jeu.noms_entrees))
                self.assertTrue(np.all(np.isfinite(jeu.X)))
                p = jeu.partitionner()
                self.assertEqual(len(p.X_train) + len(p.X_val) + len(p.X_test), jeu.nb_exemples)

    def test_professeur_du_jeu_gagne_toujours(self):
        rng = np.random.default_rng(3)
        for _ in range(30):
            niveau = generer_niveau(rng)
            self.assertTrue(niveau.G[DEPART])
            _, gagne, _, _ = jouer(niveau, niveau.decision_professeur)
            self.assertTrue(gagne)

    def test_toujours_attendre_perd(self):
        niveau = generer_niveau(np.random.default_rng(4))
        _, gagne, _, _ = jouer(niveau, lambda col: 0)
        self.assertFalse(gagne)

    def test_chiffre_dessine(self):
        img = dessiner_chiffre(8, np.random.default_rng(0))
        self.assertEqual(img.shape, (16, 16))
        self.assertGreater(img.max(), 0.5)

    def test_segmentation_page(self):
        rng = np.random.default_rng(5)
        page = composer_page(["0123", "456789"], rng)
        lignes = segmenter_page(page)
        self.assertEqual([len(l) for l in lignes], [4, 6])

    def test_maths_valeurs_exactes(self):
        t = creer_tache("maths")
        t.parametres = {"expression": "x^2 + 1", "domaine": [-1.0, 1.0]}
        jeu = t.generer_donnees(50, 0)
        np.testing.assert_allclose(jeu.y, jeu.X[:, 0] ** 2 + 1)

    def test_csv_avec_texte(self):
        from mlalgo.donnees.jeu_de_donnees import lire_tableau_texte
        jeu = lire_tableau_texte("taille;couleur;espece\n1,5;rouge;chat\n2;vert;chien\n1,7;rouge;chat\n2,2;bleu;chien\n"
                                 "1,4;vert;chat\n2,5;rouge;chien\n1,2;bleu;chat\n2,1;vert;chien\n")
        self.assertEqual(jeu.type_tache, "classification")
        self.assertEqual(jeu.classes, ["chat", "chien"])
        self.assertEqual(jeu.noms_entrees, ["taille", "couleur=bleu", "couleur=rouge", "couleur=vert"])


if __name__ == "__main__":
    unittest.main()
