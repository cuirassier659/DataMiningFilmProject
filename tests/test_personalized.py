import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scripts.personalized import Ratings, Baseline, AdjustedCosine, MatrixFactorization
from scripts.final_experiment import Evaluation, nested_subsets, paired_ci, tune, final
from scripts.split_data import write_csv

ROWS = [(1,1,5,1),(1,2,4,2),(1,3,1,3),
        (2,1,4,4),(2,2,5,5),(2,4,1,6),
        (3,1,1,7),(3,3,5,8),(3,4,4,9),
        (4,2,1,10),(4,3,4,11),(4,4,5,12)]
VAL = [(1,4,4,13),(2,3,3,14),(5,1,4,15),(5,2,5,16),(5,3,2,17),(5,4,3,18)]
# Separate synthetic records for test pipeline; item 5 enters fitting during validation.

class PersonalizedTests(unittest.TestCase):
    def test_cosine_common_raters(self):
        d=Ratings(ROWS); c=AdjustedCosine(d)
        a,b=d.mid[1],d.mid[2]
        self.assertEqual(c.support[a,b],2)
        # users 1 and 2 both have mean 10/3; their residuals swap.
        self.assertAlmostEqual(float(c.sim[a,b]),20/29,places=5)
        self.assertEqual(c.sim[a,a],0)
        model=c.model(k=2,min_support=3,shrinkage=0)
        np.testing.assert_allclose(model.predict(d.uid[1]),d.im)

    def test_mf_seed_and_range(self):
        d=Ratings(ROWS)
        cfg=dict(factors=3,reg=.02,epochs=4,lr=.005,seed=17)
        a,b=MatrixFactorization(d,**cfg),MatrixFactorization(d,**cfg)
        np.testing.assert_array_equal(a.scores(0),b.scores(0))
        self.assertTrue(np.all((a.predict(0)>=1)&(a.predict(0)<=5)))

    def test_nested_coverage_and_fixed_exclusion(self):
        subsets=nested_subsets(ROWS,17,fractions=(.75,1.),min_records=1)
        self.assertTrue(set(subsets[.75]) < set(subsets[1.]))
        d=Ratings(subsets[.75]); ev=Evaluation(ROWS,VAL)
        res=ev.evaluate(Baseline(d,'popularity'))
        self.assertEqual(res['users'][1]['recommendations'],[4])
        self.assertEqual(ev.counts['unseen_user_only'],4)
        self.assertEqual(ev.counts['warm_ratings'],2)

    def test_bootstrap(self):
        a={1:{'ndcg':.5},2:{'ndcg':.6}}
        b={1:{'ndcg':.3},2:{'ndcg':.4}}
        ci=paired_ci(a,b,repeats=100)
        self.assertAlmostEqual(ci['lower'],.2)
        self.assertAlmostEqual(ci['upper'],.2)

    def test_tune_and_final_integration(self):
        # Dense enough fixture to guarantee coverage even at 25%.
        train=[]; val=[]; test=[]
        for u in range(1,9):
            for i in range(1,13):
                r=(u,i,(u+i)%5+1,1)
                if (u+i)%8==0: test.append(r[:3]+(3,))
                elif (u+i)%8==1: val.append(r[:3]+(2,))
                else: train.append(r)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); splits=root/'splits'; out=root/'reports'
            for name,rows in [('train',train),('validation',val),('test',test)]:
                write_csv(splits/(name+'.csv'),rows)
            with patch('scripts.final_experiment.KNN_GRID',[dict(k=2,min_support=1,shrinkage=0)]), patch('scripts.final_experiment.MF_GRID',[dict(factors=2,reg=.02,epochs=2,lr=.005)]), patch('scripts.final_experiment.ROOT',root):
                tune(splits,out); final(splits,out,min_records=1)
            import json
            result=json.loads((out/'final_results.json').read_text())
            self.assertTrue(result['complete'])
            self.assertEqual(len(result['runs']),36)
            self.assertEqual(len(result['summary']),12)
            self.assertTrue((root/'data'/'private_examples.json').is_file())

if __name__=='__main__': unittest.main()
