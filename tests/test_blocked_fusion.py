"""Equivalência escalar/vetorial, cache triangular e isolamento experimental."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from mirfusion.domain.models import FusionInput
from mirfusion.experiments.blocked_fusion import BlockedFusionExperiment,plan_conditions,sampled_pairs
from mirfusion.fusion import MeanFusion,WeightedMeanFusion,LogisticRegressionFusion
from mirfusion.fusion.normalization import ScoreNormalizer
from mirfusion.storage.model_repository import FilesystemModelRepository
from mirfusion.storage.packed_scores import PackedScoreSource,build_packed_scores
from mirfusion.orchestration.checkpoints import file_hash


class FakeSource:
    directions={"traditional":True,"neural":False}

    def __init__(self, n):
        rng=np.random.default_rng(42)
        self.values=rng.normal(size=(n,5))
        self.changed=set()

    def pairs(self,name,q,c):
        q,c=np.broadcast_arrays(q,c)
        result=np.sum((self.values[q]-self.values[c])**2,axis=-1)
        result=-result if name=="traditional" else result
        mask=np.isin(q,list(self.changed))|np.isin(c,list(self.changed))
        return result+mask*100000

    def matrix(self,name,q,c):return self.pairs(name,q[:,None],c[None,:])


class BlockedFusionTest(unittest.TestCase):
    def test_vectorized_models_match_scalar_predictions_and_fit(self):
        scores={"a":np.array([-.7,-.3,.1,.6]),"b":np.array([.2,-.4,.5,.9])}
        labels=np.array([0,0,1,1])
        inputs=[FusionInput(str(i),"c",{k:float(v[i]) for k,v in scores.items()}) for i in range(4)]
        factories=[lambda:MeanFusion(["a","b"]),lambda:WeightedMeanFusion(["a","b"],{"a":.3,"b":.7}),
                   lambda:LogisticRegressionFusion(["a","b"])]
        for factory in factories:
            scalar,batch=factory(),factory()
            scalar.fit(inputs,labels)
            batch.fit_scores(scores,labels)
            np.testing.assert_allclose(batch.predict_scores(scores),[scalar.predict_score(i) for i in inputs],atol=1e-14)
        normalizer=ScoreNormalizer("standard")
        normalizer.fit(scores["a"],higher_is_better=False)
        np.testing.assert_allclose(normalizer.transform_scores(scores["a"]),[normalizer.transform(v) for v in scores["a"]])
        with self.assertRaises(ValueError):batch.predict_scores({"a":np.ones(3),"b":np.ones(2)})

    def test_packed_storage_preserves_all_pairs_symmetry_and_detects_corruption(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"scores.npy"
            build_packed_scores(path,5,{"test":1},lambda q,c:np.abs(q[:,None]-c[None,:]),2)
            source=PackedScoreSource({"x":path},{"x":False},5)
            expected=np.abs(np.arange(5)[:,None]-np.arange(5)[None,:])
            np.testing.assert_array_equal(source.matrix("x",np.arange(5),np.arange(5)),expected)
            self.assertEqual(len(source.arrays["x"]),10)
            values=np.load(path,mmap_mode="r+")
            values[0]=999
            values.flush()
            with self.assertRaisesRegex(ValueError,"corrompido"):
                build_packed_scores(path,5,{"test":1},lambda q,c:None)

    def fixture(self):
        works=[f"work_{w}" for w in range(8) for _ in range(3)]+[f"noise_{w}" for w in range(8)]
        ids=[f"track_{i:03}" for i in range(len(works))]
        conditions=plan_conditions(["traditional","neural"],[{"strategy":"mean"},
            {"strategy":"weighted_mean","subset_weights":{"traditional":1,"neural":2}},
            {"strategy":"logistic_regression","selection":{"n_splits":2,"param_grid":{"C":[.1,1.]}}}])
        source=FakeSource(len(ids))
        runner=BlockedFusionExperiment(ids,works,source,conditions,n_splits=2,negatives_per_query=4,block_size=3)
        return runner,source

    def test_sampling_and_complete_evaluation_keep_singletons_out_of_queries(self):
        runner,source=self.fixture()
        train,test=runner.folds[0]
        q,c,labels=sampled_pairs(train,runner.works,4,42)
        self.assertTrue(set(q)<=set(train) and set(c)<=set(train))
        self.assertTrue(np.all(q!=c))
        np.testing.assert_array_equal(labels,(runner.works[q]==runner.works[c]).astype(int))
        self.assertTrue(set(runner.works[q]).isdisjoint({w for w in runner.works if w.startswith("noise")}))
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"run"
            runner.model_repository=FilesystemModelRepository()
            report=runner.run(path,{"test":True})
            self.assertEqual(len(report["conditions"]),5)
            self.assertTrue(all(c["query_count"]==24 for c in report["conditions"].values()))
            for file in path.glob("fold_*/query_metrics.jsonl"):
                for line in file.read_text().splitlines():
                    row=json.loads(line)
                    self.assertNotIn(row["query_id"],row["top10_ids"])
                    self.assertFalse(row["work_id"].startswith("noise"))
                    self.assertEqual(row["relevant_count"],2)
            repeated=runner.run(path,{"test":True},resume=True)
            self.assertEqual(report,repeated)
            with self.assertRaises(ValueError):runner.run(path,{"test":False},resume=True)

    def test_outer_test_scores_do_not_affect_selection_or_normalization(self):
        runner,source=self.fixture()
        train,test=runner.folds[0]
        selected,trials=runner._selection(train,0)
        before=runner._training(train,42)
        source.changed=set(test.tolist())
        selected_after,trials_after=runner._selection(train,0)
        after=runner._training(train,42)
        self.assertEqual(selected,selected_after)
        self.assertEqual(trials,trials_after)
        self.assertEqual({k:n.state() for k,n in before[4].items()},{k:n.state() for k,n in after[4].items()})

    def test_external_auditor_recomputes_saved_study(self):
        runner,fake=self.fixture()
        with tempfile.TemporaryDirectory() as root:
            root=Path(root)
            paths={}
            for name in fake.directions:
                path=root/(name+".npy")
                build_packed_scores(path,len(runner.track_ids),
                    {"metric":"cosine" if fake.directions[name] else "squared_euclidean"},
                    lambda q,c,name=name:fake.matrix(name,q,c))
                paths[name]=path
            runner.source=PackedScoreSource(paths,fake.directions,len(runner.track_ids))
            runner.model_repository=FilesystemModelRepository()
            provenance={"tracks":[{"track_id":str(t),"work_id":str(w)} for t,w in zip(runner.track_ids,runner.works)],
                        "score_caches":{name:{"path":str(path),"sha256":file_hash(path)} for name,path in paths.items()}}
            runner.run(root/"run",provenance)
            spec=importlib.util.spec_from_file_location("fusion_auditor",Path(__file__).resolve().parents[1]/"scripts/audit_datacos_fusion.py")
            module=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            result=module.audit(root/"run")
            self.assertEqual(result["status"],"passed")
            self.assertEqual(result["query_rankings_checked"],120)
            self.assertEqual(result["full_rankings_recomputed_with_scalar_models"],20)

    @unittest.skipUnless(importlib.util.find_spec("stream_unzip") and importlib.util.find_spec("h5py"),"Requer extra datacos")
    def test_mfcc_nonfinite_frames_are_dropped_without_changing_valid_frames(self):
        spec=importlib.util.spec_from_file_location("preparer",Path(__file__).resolve().parents[1]/"scripts/prepare_datacos_fusion_features.py")
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        values=np.arange(52,dtype=float).reshape(13,4)
        values[:,2]=np.nan
        np.testing.assert_allclose(module.pool_feature(values,"mfcc"),values[:,[0,1,3]].mean(axis=1))
        with self.assertRaises(ValueError):module.pool_feature(np.full((13,3),np.nan),"mfcc")

    @unittest.skipUnless(importlib.util.find_spec("stream_unzip") and importlib.util.find_spec("h5py"),"Requer extra datacos")
    def test_remote_chunks_retries_truncated_http_response(self):
        from http.client import IncompleteRead
        from unittest.mock import MagicMock,patch
        spec=importlib.util.spec_from_file_location("preparer_retry",Path(__file__).resolve().parents[1]/"scripts/prepare_datacos_fusion_features.py")
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        response=MagicMock()
        response.status=206
        response.headers={"Content-Range":"bytes 0-3/4"}
        response.read.side_effect=[IncompleteRead(b"ab",2),b"abcd"]
        response.__enter__.return_value=response
        entry={"links":{"self":"https://example.test/source"},"key":"test.zip","size":4}
        with patch.object(module,"urlopen",return_value=response) as request,patch.object(module.time,"sleep"):
            self.assertEqual(module.RemoteChunks(entry,1).fetch((0,3)),b"abcd")
        self.assertEqual(request.call_count,2)

    @unittest.skipUnless(importlib.util.find_spec("torch"),"Requer extra neural")
    def test_vector_scorer_matches_independent_float64_distances(self):
        spec=importlib.util.spec_from_file_location("fusion_builder",Path(__file__).resolve().parents[1]/"scripts/run_datacos_fusion.py")
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        values=np.random.default_rng(12).normal(size=(11,17)).astype(np.float32)
        q,c=np.array([0,3,7]),np.arange(len(values))
        double=values.astype(np.float64)
        for metric in ("cosine","squared_euclidean"):
            actual=module.TorchVectorScorer(values,metric)(q,c)
            if metric=="cosine":
                normalized=double/np.linalg.norm(double,axis=1,keepdims=True)
                expected=normalized[q]@normalized[c].T
            else:expected=np.mean((double[q,None]-double[None,c])**2,axis=-1)
            np.testing.assert_allclose(actual,expected,rtol=2e-6,atol=1e-6)


if __name__=="__main__":unittest.main()
