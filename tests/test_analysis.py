"""Synthetic tests of analysis arithmetic; no archive or trained model is accessed."""
import tempfile
import json
import sys
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from analysis.compare_predictions import paired_counts
from analysis.interventions import (across_seeds, evaluate_run, leave_one_out,
                                    make_fixed_derangement)
from analysis.prior import matrices
from priorbridge.models.unified_relation_graph import UnifiedRelationGraphHead


class Features(Dataset):
    def __init__(self):
        rng = np.random.default_rng(19)
        self.x = torch.tensor(rng.normal(size=(616, 8)), dtype=torch.float32)
        self.y = torch.tensor(rng.integers(0,2,size=(616,6)), dtype=torch.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i], f"synthetic-{i}"


class SyntheticModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Identity()
        self.unified_graph = UnifiedRelationGraphHead(8,6,np.full((6,6),0.2),node_dim=8,
                relation_hidden_dim=4,relation_variant="static_anchor_dynamic_residual")

    def forward(self, features):
        return self.unified_graph(self.encoder(features))


class AnalysisTests(unittest.TestCase):
    def test_swapping_prediction_archives_between_seeds_is_rejected(self):
        from analysis import compare_predictions, interventions
        from priorbridge import runner
        data = Features()
        data.rows = [{"sample_id": data[i][2], "labels": data[i][1].tolist()} for i in range(len(data))]
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            root = Path(temp)
            for module in (runner, interventions, compare_predictions):
                stack.enter_context(patch.object(module, "PatchDataset", return_value=data))
            for module in (runner, interventions):
                stack.enter_context(patch.object(module, "read_prior", return_value=np.full((6, 6), 0.2)))
                stack.enter_context(patch.object(module, "construct", side_effect=lambda *args: SyntheticModel()))
            name = "priorbridge_v2_static_anchor_bce"
            for seed in (43, 44):
                torch.manual_seed(seed)
                checkpoint = root / f"best-{seed}.pt"
                runner.atomic_save({"model": SyntheticModel().state_dict(), "model_id": name,
                                    "seed": seed, "selected_epoch": 0}, checkpoint)
                for split in ("test", "validation"):
                    output = root / f"{split}-{seed}"
                    args = SimpleNamespace(split=split, output=output, checkpoint=checkpoint,
                            prepared=root, data_root=root, device="cpu", save_predictions=True,
                            paper_model=None, paper_seed=None, require_paper_gpu=False,
                            thresholds=None, reference=None)
                    runner.evaluate(args, {"training":{"batch_size":16, "num_workers":0}})

            for split, module in (("test", compare_predictions), ("validation", interventions)):
                first = root / f"{split}-43" / "predictions.npz"
                other = root / f"{split}-44" / "predictions.npz"
                with np.load(first) as a, np.load(other) as b:
                    np.testing.assert_array_equal(a["targets"], b["targets"])
                    np.testing.assert_array_equal(a["sample_ids"], b["sample_ids"])
                    self.assertFalse(np.array_equal(a["logits"], b["logits"]))
                run = [name, "43", str(first)] if split == "test" else [
                    str(root / "best-43.pt"), str(first), "--data-root", temp, "--device", "cpu"]
                command = [module.__name__, "--prepared", temp, "--run", *run,
                           "--out", str(root / f"aggregates-{split}.json")]
                with patch.object(sys, "argv", command):
                    module.main()
                    swap = root / "swap.npz"
                    first.rename(swap)
                    other.rename(first)
                    swap.rename(other)
                    with self.assertRaisesRegex(ValueError, "SHA-256"):
                        module.main()

    def test_public_checkpoint_to_cli_with_synthetic_features(self):
        from analysis import interventions
        from priorbridge import runner
        dataset = Features()
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            work = Path(temp)
            ckpt = work / "best.pt"
            target = work / "validation"
            out = work / "aggregates.json"
            torch.manual_seed(43)
            model = SyntheticModel()
            with torch.no_grad():
                model.unified_graph.relation.alpha.fill_(0.3)
            runner.atomic_save({"model":model.state_dict(),"model_id":"priorbridge_v2_static_anchor_bce",
                                "seed":43,"selected_epoch":0},ckpt)
            for module in (runner, interventions):
                stack.enter_context(patch.object(module,"PatchDataset",return_value=dataset))
                stack.enter_context(patch.object(module,"read_prior",return_value=np.full((6,6),0.2)))
                stack.enter_context(patch.object(module,"construct",side_effect=lambda *a: SyntheticModel()))
            args = SimpleNamespace(paper_model=None, paper_seed=None, checkpoint=ckpt,
                    require_paper_gpu=False, prepared=work, data_root=work, split="validation",
                    device="cpu", thresholds=None, reference=None, output=target, save_predictions=True)
            runner.evaluate(args, {"training":{"batch_size":16,"num_workers":0}})
            stack.enter_context(patch.object(sys,"argv",["interventions","--prepared",temp,"--data-root",temp,
                                         "--run",str(ckpt),str(target/"predictions.npz"),
                                         "--device","cpu","--out",str(out)]))
            interventions.main()
            recorded = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(recorded["seeds"],[43])
            self.assertLess(recorded["by_seed"]["43"]["max_abs_logit_difference_vs_reference"],1e-4)
            sidecar = target/"metrics.json"
            wrong = json.loads(sidecar.read_text(encoding="utf-8"))
            wrong["split"] = "test"
            sidecar.write_text(json.dumps(wrong),encoding="utf-8")
            with self.assertRaises(SystemExit):
                interventions.main()

    def test_prior_and_controls(self):
        p, fixed = matrices(np.array([[1., 0.5], [0., 1.]]))
        np.testing.assert_allclose(fixed, [[2/3, 1/3], [0, 1]])
        np.testing.assert_array_equal(np.diag(p), [0, 0])
        res = torch.arange(12, dtype=torch.float32).view(3, 2, 2)
        loo = leave_one_out(res)
        self.assertEqual(loo[0,0,1], (res[1,0,1]+res[2,0,1])/2)
        self.assertEqual(loo[1,0,0], 0)
        idx = make_fixed_derangement(25, 101)
        self.assertTrue(np.all(idx != np.arange(25)))
        np.testing.assert_array_equal(np.sort(idx), np.arange(25))

    def test_transition_and_closure(self):
        y = np.array([[0,0,0,0,0,0], [0,0,0,0,0,1], [1,0,0,0,0,0], [1,1,1,0,0,0]])
        s = y.copy()
        p = y.copy()
        s[0,1] = 1
        p[1,0] = 1
        p[1,2] = 1
        out = paired_counts(y, s, p)
        self.assertEqual(out["transitions"], dict(both_correct=2, only_static=1, only_pb=1, both_wrong=0))
        self.assertAlmostEqual(sum(v["contribution_pp"] for v in out["cardinality"].values()), 0.)
        self.assertEqual(sum(v["net"] for v in out["changed_label_decisions"].values()), -1)

    def test_random_head_interventions(self):
        torch.manual_seed(43)
        data = Features()
        model = nn.Module()
        model.encoder = nn.Identity()
        model.unified_graph = UnifiedRelationGraphHead(8,6,np.full((6,6),0.2),node_dim=8,
                relation_hidden_dim=4,relation_variant="static_anchor_dynamic_residual").eval()
        with torch.no_grad():
            model.unified_graph.relation.alpha.fill_(0.5)
            ref_logits = model.unified_graph(data.x).numpy()
        with tempfile.TemporaryDirectory() as temp:
            ref = Path(temp)/"synthetic.npz"
            np.savez(ref, sample_ids=[f"synthetic-{i}" for i in range(len(data))],
                     targets=data.y.numpy(), logits=ref_logits)
            row = evaluate_run(model,DataLoader(data,batch_size=16),ref,torch.device("cpu"))
        self.assertLess(row["max_abs_logit_difference_vs_reference"], 1e-4)
        self.assertEqual(set(row["conditions"]), {"A_original","B_loo_mean","C_mismatched_mean","D_zero"})
        self.assertEqual(len(row["relation"]["edges"]), 36)
        self.assertAlmostEqual(row["relation"]["effective_gate"], np.tanh(0.5), places=6)
        summary = across_seeds([row])
        self.assertIsNone(summary["mean_and_sd"]["D_zero"]["nll"]["sample_sd"])


if __name__ == "__main__":
    unittest.main()
