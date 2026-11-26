"""Reading-3 scorer checks on design-period targets only."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import score_read3 as r
import run_brace

TARGETS = r.quarters((2017, 2018))

class ScoreRead3Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.directory = Path(cls.tmp.name)
        cls.comp = {}
        rng = np.random.default_rng(729)
        for t in TARGETS:
            support, query, y = r.rows(t, 43)
            for k, a in (("support", support), ("query", query), ("ys", y[support]), ("truthq", y[query])):
                cls.comp[f"{k}__{t}__43"] = a
            for name in r.G8S:
                for prefix, ix in (("q", query), ("o", support)):
                    p = rng.uniform(.1, 1, (len(ix), 4))
                    cls.comp[f"{prefix}__{name}__{t}__0__43"] = p / p.sum(1, keepdims=True)
        support, query, y = r.rows("2017Q1", 43)
        q, o = [cls.comp[f"{p}__TabPFN-hs1__2017Q1__0__43"] for p in ("q", "o")]
        cls.path = cls.directory / "A_train0_E4_2017Q1_model0_support43.npz"
        np.savez_compressed(cls.path, query_probability=q, oof_probability=o, support=support, query=query,
                            support_labels=y[support], prediction=r.decode(q,o,y[support]))
        cls.path.with_suffix('.json').write_text(json.dumps(dict(candidate='A',training_seed=0,target='2017Q1',estimators=4,model_seed=0,support_seed=43)), encoding='utf-8')
    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
    def load(self):
        return r.load_archive([self.directory], 'A', ('2017Q1',), estimators=(4,),models=(0,),support_seeds=(43,),arms=('A',))
    def mutate(self, key, transform):
        original = self.path.read_bytes()
        with np.load(self.path) as z:
            a = {k:z[k] for k in z.files}
        a[key] = transform(a[key].copy())
        np.savez_compressed(self.path, **a)
        return original
    def test_clean_archive(self):
        pred, checks = self.load()
        self.assertEqual(len(pred),1)
        self.assertTrue(next(iter(checks.values()))['archived_prediction_equal'])
    def test_mutated_prediction_detected(self):
        def alter(x):
            x[0] = (x[0]+1)%4
            return x
        old = self.mutate('prediction', alter)
        try:
            self.assertFalse(next(iter(self.load()[1].values()))['archived_prediction_equal'])
        finally:
            self.path.write_bytes(old)
    def test_wrong_query_rejected(self):
        old = self.mutate('query',lambda x:x[::-1])
        try:
            with self.assertRaisesRegex(ValueError,'differs from the protocol'):
                self.load()
        finally:
            self.path.write_bytes(old)
    def test_invalid_probability_rejected(self):
        old = self.mutate('query_probability',lambda x:x*0)
        try:
            with self.assertRaisesRegex(ValueError,'sum to one'):
                self.load()
        finally:
            self.path.write_bytes(old)
    def test_registered_boundaries(self):
        self.assertNotEqual(r.classify([.1]*6+[-.01]*3),'SUPERIOR')
        self.assertEqual(r.classify([-.005]*9),'NON_INFERIOR')
        self.assertEqual(r.classify([-.005]*7+[-.006,-.004]),'NON_INFERIOR')
        self.assertEqual(r.classify([.01]*7+[-.01]*2),'SUPERIOR')
        self.assertEqual(r.classify([-.006]*9),'NEITHER')
        self.assertEqual(r.weaker(['SUPERIOR','NON_INFERIOR']),'NON_INFERIOR')
        self.assertEqual(r.weaker(['SUPERIOR','NEITHER']),'NEITHER')
    def test_per_cell_reference_max(self):
        c=np.full((8,9),.6); refs=np.full((2,8,9),.4)
        refs[0,:,:4]=.7;refs[1,:,4:]=.8
        result=r.comparison(c,refs,TARGETS)
        np.testing.assert_allclose(result['annual']['2017']['d'],[-.1]*4+[-.2]*5)
        refs=np.zeros((2,4,9));refs[0,:2]=1;refs[1,2:]=1
        result=r.comparison(c[:4],refs,TARGETS[:4])
        np.testing.assert_allclose(result['annual']['2017']['d'],.1)
        self.assertAlmostEqual(result['quarter_d']['2017Q1'],-.4)
    def test_bootstrap_reproducible_degenerate_direct(self):
        self.assertEqual(r.bootstrap(np.full((4,9),.75),np.full((2,4,9),.5)),[.25,.25])
        rng=np.random.default_rng(183);c=rng.uniform(size=(8,9));refs=rng.uniform(size=(3,8,9))
        actual=r.bootstrap(c,refs)
        self.assertEqual(actual,r.bootstrap(c,refs))
        rng=np.random.default_rng(20260930);direct=[]
        for _ in range(2000):
            ix=rng.integers(0,8,8)
            direct.append(np.mean([np.mean(c[ix,j])-max(np.mean(a[ix,j]) for a in refs) for j in range(9)]))
        np.testing.assert_allclose(actual,np.quantile(direct,[.025,.975]),rtol=0,atol=1e-15)
    def test_stack_frozen_equivalence_and_previous_quarter(self):
        original=r.K.stack_episode; captured=[]
        def capture(*args,**kwargs):
            captured.append(args)
            return original(*args,**kwargs)
        with patch.object(r.K,'stack_episode',side_effect=capture):
            actual, details=r.stack_components(self.comp,[2017,2018],models=(0,),support_seeds=(43,))
        expected,_,_=run_brace.stack_stage(self.comp,[2017,2018],mode='frozen')
        for (m,s,t),value in actual.items():
            np.testing.assert_array_equal(value['pred'],expected[f'pred__{t}__{m}__{s}'])
        self.assertIsNone(captured[0][3]);self.assertFalse(details['2017Q1__0__43']['both_rows'])
        self.assertTrue(details['2018Q1__0__43']['both_rows'])
        for i,n in enumerate(r.G8S):
            np.testing.assert_array_equal(captured[4][3][i],self.comp[f'q__{n}__2017Q4__0__43'])
        np.testing.assert_array_equal(captured[4][4],r.labels('2017Q4')[r.rows('2017Q4',43)[1]])
    def test_positions_and_mode_choice(self):
        self.assertEqual(r.component_order('replace')[6],'candidate')
        self.assertEqual(len(r.component_order('replace')),9)
        self.assertEqual(r.component_order('add')[9],'candidate')
        self.assertEqual(r.component_order('replace',small=True),['TabPFN-lag','TabPFN-sl','candidate','TabPFN-hssl'])
        b=np.full((8,9),.5)
        self.assertEqual(r.choose_mode({'replace':b+.01,'add':b+.0105},b,TARGETS)[0],'replace')
        self.assertEqual(r.choose_mode({'replace':b+.01,'add':b+.02},b,TARGETS)[0],'add')
    def test_changed_and_two_grade_metrics(self):
        y=np.arange(4);p=np.array([2,1,0,3]);prev=np.array([0,0,1,3])
        out=r.prediction_metrics(y,p,prev)
        self.assertEqual(out['two_grade_error_rate'],.5)
        self.assertEqual(out['changed_n'],2)
        self.assertEqual(out['changed_accuracy'],.5)
        self.assertEqual(out['changed_macro_f1'],.25)
        self.assertIsNone(r.prediction_metrics(y,p,y)['changed_macro_f1'])
        self.assertEqual(r.pilot.macro_f1(np.array([0]),np.array([0])),.25)
        self.assertAlmostEqual(r.oof_metrics(np.full((4,4),.25),y)['nll'],np.log(4))
        self.assertAlmostEqual(r.oof_metrics(np.full((4,4),.25),y)['brier'],.75)
    def test_bbse_label_shift_recovery(self):
        ys=np.repeat(np.arange(4),100)
        hard=np.concatenate([np.concatenate([np.full(70 if j==c else 10,j) for j in range(4)]) for c in range(4)])
        prior=np.array([.1,.2,.3,.4]);share=.6*prior+.1
        qhard=np.repeat(np.arange(4),np.rint(share*1000).astype(int))
        estimate,rank=r.bbse(np.eye(4)[hard],ys,np.eye(4)[qhard])
        np.testing.assert_allclose(estimate,prior,rtol=0,atol=1e-12)
        self.assertEqual(rank,4)
    def test_score_all_routes_E_and_T0_through_selected_stack(self):
        archive, refs = {}, {}
        for t in TARGETS:
            support, query, y = r.rows(t, 43)
            q, o = [self.comp[f"{p}__TabPFN-hs1__{t}__0__43"] for p in ("q", "o")]
            pred = q.argmax(1)
            for m, seed in r.CELLS:
                for e in (1, 4):
                    for arm in ("A", "B1"):
                        archive[(arm,e,m,seed,t)] = {"q":q,"o":o,"pred":pred}
                archive[("T0",1,0,seed,t)] = {"q":q,"o":o,"pred":pred}
                for name in ("TabPFN-lag","TabPFN-hs1","TabPFN-hssl","TabPFN-2.5-hs1","TabPFN-2.6-hs1","BRACE"):
                    refs[(name,m,seed,t)] = {"q":q,"o":o,"pred":pred}
        calls = []
        def fake_stack(comp, years, names):
            calls.append(tuple(names))
            return {(m,seed,t): {"pred":refs[("BRACE",m,seed,t)]["pred"]} for t in TARGETS for m,seed in r.CELLS}, {}
        original_rows = r.rows
        def same_rows(t, seed):
            return original_rows(t, 43)
        # Stack numerics are checked separately against the actual frozen implementation.
        with patch.object(r, "rows", side_effect=same_rows), patch.object(r,"stack_components",side_effect=fake_stack):
            result=r.score_all(archive,refs,self.comp,"A",[2017,2018],[2017,2018])
        self.assertEqual(result["v3_mode"],"replace")
        self.assertEqual(set(result["selection_M"]), {"replace","add"})
        self.assertFalse(result["judgments"]["1"]["conclusive"])
        self.assertTrue(result["judgments"]["4"]["conclusive"])
        self.assertEqual(calls[-1],tuple(r.component_order("replace")))
        self.assertIn("BRACE+T0",result["diagnostics"])
        self.assertEqual(result["T0"]["4"]["V3"]["combined"],"NON_INFERIOR")
        self.assertEqual(len(result["bbse"]["episodes"]),72)
        self.assertEqual(set(result["small_stack"]), {"1","4"})

    def test_cost_records_and_checkpoints(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);archive=root/"posteriors";archive.mkdir()
            checks={f"A_seed{m}":{"ok":True,"parameter_counts":{"total":12,"inherited_v2":10,"plugins":2}} for m in range(3)}
            (root/"checks.json").write_text(json.dumps(checks),encoding="utf-8")
            record={"records_pass":True,"A":{"pass":True,"d_stage_peak_gib":1},
                    "A_seed1":{"pass":True,"d_stage_peak_gib":2},"A_seed2":{"pass":True,"d_stage_peak_gib":3},
                    "B":{"pass":True,"d_stage_peak_gib":100}}
            (root/"records.json").write_text(json.dumps(record),encoding="utf-8")
            entries=[{"job":"continued-train","phase":f"A_seed{m}","gpu_seconds":3600} for m in range(3)]
            entries += [{"job":job,"phase":"eval","gpu_seconds":1800} for job in ("read2-eval","read3-eval")]
            (root/"ledger.jsonl").write_text("\n".join(json.dumps(a) for a in entries),encoding="utf-8")
            (root/"A_inference.log").write_text(json.dumps({"peak_cuda_bytes":12345}),encoding="utf-8")
            result=r.cost_report(root/"ledger.jsonl",[root/"records.json"],root/"checks.json","A",[archive])
            self.assertEqual(result["training_gpu_hours"],3)
            self.assertEqual(result["inference_gpu_hours"],1)
            self.assertEqual(result["d_stage_peak_gib"],3)
            self.assertEqual(result["inference_peak_cuda_bytes"],12345)
            self.assertEqual(len(result["parameter_counts"]),3)
            del record["A"]
            (root/"records.json").write_text(json.dumps(record),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"seed0, seed1 and seed2"):
                r.cost_report(root/"ledger.jsonl",[root/"records.json"],root/"checks.json","A",[archive])
            record["A"]={"pass":True,"d_stage_peak_gib":1}
            (root/"records.json").write_text(json.dumps(record),encoding="utf-8")
            (root/"A_inference.log").unlink()
            with self.assertRaisesRegex(ValueError,"peak_cuda_bytes"):
                r.cost_report(root/"ledger.jsonl",[root/"records.json"],root/"checks.json","A",[archive])
            (root/"A_inference.log").write_text(json.dumps({"peak_cuda_bytes":12345}),encoding="utf-8")
            (root/"ledger.jsonl").write_text("\n".join(json.dumps(a) for a in entries[:-1]),encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"read2-eval and read3-eval"):
                r.cost_report(root/"ledger.jsonl",[root/"records.json"],root/"checks.json","A",[archive])

    def test_design_period_only(self):
        # Labels of target t live in file t-1, so 2018Q4.csv would already hold 2019Q1 labels.
        self.assertTrue(all(Path(p).stem<='2018Q3' for p in r.INPUTS if p.endswith('.csv')))

from test_read3_r_mode import Read3RArchiveTest, Read3RCostTest, Read3RFreezeTest, Read3RRecordsTest

if __name__=='__main__':
    unittest.main()
