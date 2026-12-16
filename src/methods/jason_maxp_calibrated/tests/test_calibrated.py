import unittest
import numpy as np
from reteco_agg.core import scores_for,rank
class CalibratedTests(unittest.TestCase):
 def test_fixed_formula_singleton_and_negative_scores(self):
  f=np.array([[.1,.6,.2,.3,.4,2],[-.4,-.4,-.4,-.4,-.4,0]],dtype=np.float32)
  np.testing.assert_allclose(scores_for(f,{'kind':'chunkcount_calibrated','alpha':.005}),[float(f[0,1])+.01,float(f[1,1])],atol=1e-15,rtol=0)
 def test_reject_nonfinite_and_negative_alpha(self):
  for a in [-1,float('nan'),float('inf')]:
   with self.assertRaises(ValueError):scores_for(np.ones((2,6)),{'kind':'chunkcount_calibrated','alpha':a})
 def test_full_corpus_rescue_and_stable_ties(self):
  f=np.zeros((150,6));f[:,1]=.5;f[140,1]=.499;f[140,5]=1
  self.assertNotIn('140',dict(rank(scores_for(f,{'kind':'max'}),[str(i) for i in range(150)])))
  self.assertEqual(rank(scores_for(f,{'kind':'chunkcount_calibrated','alpha':.005}),[str(i) for i in range(150)])[0][0],'140')
