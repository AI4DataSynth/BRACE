"""Focused regression tests for the fixed reproduction protocol (unittest)."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.stats import ttest_ind_from_stats
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from .metrics import find_threshold, score
from .published import DATASETS, METRICS, MODELS, PUBLISHED
from .summary import aggregate, compare_metric, main as summarize, render_markdown


def original_find_best_f1(probs, labels):
    """Preserve the published evaluation routine as an independent test oracle."""
    best_f1, best_thre = -1., -1.
    thres_arr = np.linspace(0.05, 0.95, 19)
    for thres in thres_arr:
        preds = np.zeros_like(labels)
        preds[probs > thres] = 1
        mf1 = f1_score(labels, preds, average='macro')
        if mf1 > best_f1:
            best_f1 = mf1
            best_thre = thres
    return best_f1, best_thre


class MetricsProtocolTests(unittest.TestCase):
    def test_three_random_groups_match_original_and_sklearn(self):
        for seed, size, prevalence in ((0, 31, .2), (1, 157, .5), (2, 1024, .05)):
            with self.subTest(seed=seed):
                random = np.random.RandomState(seed)
                labels = (random.uniform(size=size) < prevalence).astype(int)
                probs = random.uniform(size=size)
                original_f1, original_threshold = original_find_best_f1(probs, labels)
                threshold = find_threshold(labels, probs)
                actual = score(labels, probs, threshold)
                self.assertEqual(threshold, original_threshold)
                self.assertEqual(actual["macro_f1"], original_f1)
                self.assertEqual(actual["auroc"], roc_auc_score(labels, probs))
                self.assertEqual(actual["auprc"], average_precision_score(labels, probs))

    def test_probability_equal_to_threshold_is_negative(self):
        labels, probs = np.array([0, 1]), np.array([.5, .9])
        self.assertEqual(score(labels, probs, .5)["macro_f1"], 1.0)

    def test_threshold_search_uses_strict_greater(self):
        labels, probs = np.array([0, 1]), np.array([.05, .10])
        self.assertEqual(find_threshold(labels, probs), .05)

    def test_first_maximum_wins_threshold_tie(self):
        labels, probs = np.array([0, 1, 0, 1]), np.zeros(4)
        self.assertEqual(find_threshold(labels, probs), float(np.linspace(.05, .95, 19)[0]))

    def test_test_scoring_reuses_validation_threshold(self):
        validation_threshold = find_threshold(np.array([0, 1]), np.array([.05, .10]))
        test_labels, test_probs = np.array([0, 1]), np.array([.60, .90])
        actual = score(test_labels, test_probs, validation_threshold)["macro_f1"]
        self.assertEqual(actual, f1_score(test_labels, test_probs > validation_threshold, average="macro"))
        self.assertLess(actual, original_find_best_f1(test_probs, test_labels)[0])


def make_record(dataset="Amazon", model="MLP", seed=0, mode="formal"):
    return {
        "dataset": dataset, "model": model, "seed": seed, "mode": mode, "status": "completed",
        "epochs_target": 100, "iterations_per_epoch": 128,
        "test_metrics": {metric: .7 + seed * .01 for metric in METRICS},
    }


class SummaryProtocolTests(unittest.TestCase):
    def test_full_formal_requires_all_120_runs(self):
        records = [make_record(d, m, s) for d in DATASETS for m in MODELS for s in range(5)]
        summary = aggregate(records)
        self.assertEqual(summary["status"], "complete")
        self.assertEqual(len(summary["rows"]), 24)
        self.assertEqual(summary["missing_formal"], [])
        stat = summary["rows"][0]["metrics"]["auroc"]
        self.assertAlmostEqual(stat["mean"], 72.0)
        self.assertAlmostEqual(stat["std"], np.std([70., 71., 72., 73., 74.], ddof=0))
        self.assertIsNotNone(stat["welch_p"])
        with self.assertRaises(ValueError):
            aggregate(records[:-1])
        partial_control = make_record(model="consis_backbone")
        self.assertEqual(aggregate(records + [partial_control], partial=True)["status"], "complete")
        with self.assertRaisesRegex(ValueError, "Supplied ConsisGAD control"):
            aggregate(records + [partial_control])

    def test_smoke_remains_partial_even_with_five_seeds(self):
        summary = aggregate([make_record(seed=s, mode="smoke") for s in range(5)], partial=True)
        row = summary["rows"][0]
        self.assertEqual(summary["status"], "partial")
        self.assertEqual(row["status"], "partial")
        self.assertIsNone(row["metrics"]["auroc"]["welch_p"])
        text = render_markdown(summary)
        self.assertIn("ConsisGAD(GNN)", text)
        self.assertIn("83.92 +/- 0.15", text)
        self.assertIn("**partial**", text)

    def test_welch_converts_population_std_to_sample_std(self):
        values = np.array([.65, .69, .70, .72, .74])
        reference = (75., 1.3)
        result = compare_metric(values, reference, formal=True)
        expected = ttest_ind_from_stats(np.mean(values) * 100, np.std(values) * 100 * np.sqrt(5 / 4), 5,
                                        reference[0], reference[1] * np.sqrt(5 / 4), 5, equal_var=False)
        self.assertAlmostEqual(result["welch_p"], expected.pvalue)
        self.assertEqual(result["tolerance"], max(2 * np.std(values * 100), 2 * reference[1], 1))

    def test_duplicate_seed_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate seed"):
            aggregate([make_record(), make_record()], partial=True)

    def test_diagnostics_are_separate_from_primary(self):
        first, second = make_record(), make_record()
        second["training"] = {"input_projection": True}
        summary = aggregate([first, second], partial=True)
        self.assertEqual(len(summary["rows"]), 2)
        self.assertEqual({row["variant"] for row in summary["rows"]},
                         {"primary", "mean_heads=False;projection=True"})

    def test_actual_training_names_and_optional_consis_control(self):
        baseline = make_record(dataset="amazon", model="mlp")
        controls = [make_record(d, "consis_backbone", s) for d in DATASETS for s in range(5)]
        summary = aggregate([baseline] + controls, partial=True)
        self.assertEqual(summary["rows"][0]["dataset"], "Amazon")
        self.assertEqual(summary["rows"][0]["model"], "MLP")
        self.assertEqual(summary["status"], "partial")
        self.assertEqual(summary["consis_status"], "complete")
        self.assertEqual(len(summary["consis_rows"]), 4)
        self.assertIn("## ConsisGAD(GNN) control", render_markdown(summary))
        controls.pop()
        self.assertEqual(aggregate(controls, partial=True)["consis_status"], "partial")

    def test_unknown_group_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown dataset/model"):
            aggregate([make_record(dataset="wrong")], partial=True)

    def test_cli_writes_partial_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = root / "records"
            records.mkdir()
            (records / "record.json").write_text(json.dumps(make_record(mode="smoke")), encoding="utf-8")
            output = root / "report"
            arguments = ["--records", str(records), "--output", str(output), "--partial"]
            summarize(arguments)
            before = (output / "summary.json").read_bytes()
            self.assertEqual(json.loads(before)["status"], "partial")
            self.assertTrue((output / "summary.md").is_file())
            with self.assertRaises(FileExistsError):
                summarize(arguments)
            self.assertEqual((output / "summary.json").read_bytes(), before)

    def test_selected_amazon_yelp_coverage_is_60_runs(self):
        records = [make_record(d, m, s) for d in DATASETS[:2] for m in MODELS for s in range(5)]
        summary = aggregate(records, datasets=("amazon", "yelp"))
        self.assertEqual(summary["status"], "complete")
        self.assertEqual(summary["expected_baseline_runs"], 60)
        self.assertEqual(summary["missing_formal"], [])
        self.assertEqual(summary["datasets"], ["Amazon", "YelpChi"])

    def test_published_table_contains_all_84_cells(self):
        self.assertEqual(sum(len(metrics) for models in PUBLISHED.values() for metrics in models.values()), 84)
        self.assertEqual(PUBLISHED["T-Social"]["MLP"]["auprc"], (6., .33))
        self.assertEqual(PUBLISHED["YelpChi"]["GCN"]["macro_f1"], (35.59, 10.27))


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is required for model tests")
class ModelProtocolTests(unittest.TestCase):
    def test_mlp_uses_only_destination_features(self):
        import torch
        from .models import make_model

        class Block:
            srcdata = {"feature": torch.randn(7, 3)}

            def num_dst_nodes(self):
                return 2

        model = make_model("MLP", 3)
        block = Block()
        actual = model([block])
        expected = model.layers(block.srcdata["feature"][:2]).log_softmax(dim=-1)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(tuple(actual.shape), (2, 2))
        self.assertEqual([type(layer).__name__ for layer in model.layers], ["Linear", "ReLU", "Linear"])


@unittest.skipUnless(importlib.util.find_spec("dgl"), "DGL is required to import training functions")
class TrainingProtocolTests(unittest.TestCase):
    def test_split_masks_replace_defaults_without_reordering_amazon_ids(self):
        import torch
        from .train import set_split_masks

        class Graph:
            def __init__(self):
                self.ndata = {"label": torch.zeros(11944, dtype=torch.long)}
                for part in ("train", "val", "test"):
                    self.ndata[f"{part}_mask"] = torch.ones(11944, dtype=torch.bool)

        graph = Graph()
        ids = np.random.RandomState(2).permutation(np.arange(3305, 11944))
        split = {"train": ids[:86], "val": ids[86:2908], "test": ids[2908:]}
        original = {part: values.copy() for part, values in split.items()}
        set_split_masks(graph, split)
        for part, count in (("train", 86), ("val", 2822), ("test", 5731)):
            with self.subTest(part=part):
                mask = graph.ndata[f"{part}_mask"]
                self.assertEqual(mask.dtype, torch.bool)
                self.assertEqual(mask.shape, graph.ndata["label"].shape)
                self.assertFalse(mask[:3305].any())
                self.assertEqual(int(mask.sum()), count)
                np.testing.assert_array_equal(np.flatnonzero(mask.numpy()), np.sort(split[part]))
                np.testing.assert_array_equal(split[part], original[part])

    def test_default_graphconv_block_normalization_depends_on_destination_batch(self):
        import dgl
        import torch
        from dgl.nn.pytorch import GraphConv

        graph = dgl.graph(([0, 0, 0, 1, 2], [0, 1, 2, 1, 2]), num_nodes=3)
        features = torch.ones(3, 1)
        conv = GraphConv(1, 1, weight=False, bias=False)
        whole = conv(graph, features)
        sampler = dgl.dataloading.MultiLayerFullNeighborSampler(1)
        source_ids, _, blocks = sampler.sample_blocks(graph, torch.tensor([0]))
        one_destination = conv(blocks[0], features[source_ids])
        self.assertAlmostEqual(whole[0].item(), 1 / np.sqrt(3), places=6)
        self.assertAlmostEqual(one_destination[0].item(), 1.0, places=6)
        self.assertFalse(torch.allclose(whole[:1], one_destination))
        source_ids, destination_ids, blocks = sampler.sample_blocks(graph, torch.arange(3))
        all_destinations = conv(blocks[0], features[source_ids])
        torch.testing.assert_close(all_destinations, whole[destination_ids])

    def test_l2_selects_only_multidimensional_named_weights(self):
        import torch
        from torch import nn
        from .train import l2_regularization

        model = nn.Module()
        model.weight_matrix = nn.Parameter(torch.full((2, 3), 2.0))
        model.weight_tensor = nn.Parameter(torch.full((2, 2, 2), 3.0))
        model.weight_vector = nn.Parameter(torch.full((3,), 100.0))
        model.attention = nn.Parameter(torch.full((2, 2), 100.0))
        model.bias = nn.Parameter(torch.full((2,), 100.0))
        penalty = l2_regularization(model)
        self.assertEqual(penalty.item(), 0.5 * (6 * 4 + 8 * 9))
        penalty.backward()
        torch.testing.assert_close(model.weight_matrix.grad, model.weight_matrix)
        self.assertIsNone(model.weight_vector.grad)
        self.assertIsNone(model.attention.grad)
        self.assertIsNone(model.bias.grad)

    def test_epoch_cycles_loader_and_uses_unweighted_nll_plus_l2(self):
        import torch
        from torch import nn
        from .train import train_epoch

        class FixedModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.tensor([[1.0, -1.0], [.1, .2]]))
                self.calls = 0

            def forward(self, blocks):
                self.calls += 1
                return self.weight.log_softmax(dim=-1)

        class Sampler:
            calls = 0

            def sample_blocks(self, graph, ids):
                self.calls += 1
                return ids, ids, []

        model, sampler = FixedModel(), Sampler()
        labels = torch.tensor([0, 0])
        optimizer = torch.optim.Adam(model.parameters(), lr=0.0, weight_decay=0.0)
        expected = -model.weight.log_softmax(dim=-1)[:, 0].mean() + 1e-5 * .5 * model.weight.square().sum()
        actual = train_epoch(model, None, [torch.tensor([0, 1])], sampler, optimizer, labels)
        self.assertAlmostEqual(actual, expected.item(), places=6)
        self.assertEqual(model.calls, 128)
        self.assertEqual(sampler.calls, 128)


if __name__ == "__main__":
    unittest.main()
