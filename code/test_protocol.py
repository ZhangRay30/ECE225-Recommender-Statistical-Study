import unittest
from pathlib import Path
import numpy as np
import torch
from dataloader import MovieLens
from model import normalized_graph, LightGCN
from Procedure import evaluate
from utils import paired_summary


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = MovieLens(Path(__file__).resolve().parents[1]/'data/ml-latest-small/ratings.csv')

    def test_disjoint_reproducible_split(self):
        d = self.data
        d2 = MovieLens(Path(__file__).resolve().parents[1]/'data/ml-latest-small/ratings.csv')
        np.testing.assert_array_equal(d.edges, d2.edges)
        for a,b,c in zip(d.train, d.val, d.test):
            self.assertFalse(set(a)&set(b) or set(a)&set(c) or set(b)&set(c))

    def test_no_observed_training_negatives(self):
        u,p,n = self.data.sample(np.random.default_rng(7), 20000)
        self.assertTrue(self.data.train_mask[u,p].all())
        self.assertFalse(self.data.train_mask[u,n].any())

    def test_graph_bipartite_symmetric_normalization(self):
        g = normalized_graph(np.array([[0,0],[0,1],[1,1]]), 2, 2).to_dense().numpy()
        np.testing.assert_allclose(g,g.T)
        np.testing.assert_equal(g[:2,:2],0)
        np.testing.assert_equal(g[2:,2:],0)
        self.assertAlmostEqual(g[0,3],.5)
        self.assertAlmostEqual(g[0,2],1/np.sqrt(2),places=6)

    def test_arm_gradient_against_exact_bernoulli_expectation(self):

        p=.3
        u=(np.arange(100000)+.5)/100000
        fm=3*(u<p)+2
        fp=3*(u>1-p)+2
        estimate=np.mean((fp-fm)*(u-.5))
        self.assertAlmostEqual(estimate,3*p*(1-p),places=5)

    def test_pairing_and_interval(self):
        s=paired_summary([.1,.2,.3,.4],[.11,.23,.32,.44])
        self.assertAlmostEqual(s['mean_difference'],.025)
        self.assertLess(s['ci_low'],.025)
        self.assertGreater(s['ci_high'],.025)
        s0=paired_summary([.1,.2],[.1,.2])
        self.assertEqual(s0['paired_t_p'],1)

    def test_full_catalog_mask_and_ranking(self):
        class D:
            n_users=1
            n_items=3
            train=[np.array([0])]
            val=[np.array([1])]
            test=[np.array([2])]
        model=LightGCN(1,3,dim=1,layers=0)
        with torch.no_grad():
            model.embedding.weight.copy_(torch.tensor([[1.],[100.],[90.],[1.]]))
        g=normalized_graph(np.array([[0,0]]),1,3)
        result=evaluate(model,g,D(),'test',k=1)
        np.testing.assert_allclose(result[0,1:],[1,1,1])


if __name__=='__main__':
    unittest.main()
