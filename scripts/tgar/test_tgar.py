"""Tests for the TGAR port. Run from the repository root (needs the data, torch_geometric and pyg-lib):
  CUDA_VISIBLE_DEVICES= .venv/bin/python -m unittest discover -s scripts/tgar -p "test_tgar.py" -v
"""
from __future__ import annotations

import builtins
import json
import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import eval_tgar  # noqa: E402
import run_native_tgar  # noqa: E402
import tgar_data  # noqa: E402
import train_tgar  # noqa: E402
from core_episode_protocol import make_episode  # noqa: E402

ROOT = Path("upstream/interbank/datasets").resolve()


def opened_paths(fn, *args):
    """Call fn(*args) and return every path under a `datasets` directory it opened."""
    seen = []
    real_open = builtins.open

    def spy_open(path, *a, **k):
        seen.append(str(path))
        return real_open(path, *a, **k)

    with mock.patch("builtins.open", spy_open):
        fn(*args)
    return [p for p in seen if "datasets" in p.replace("\\", "/")]


def upstream_run_in(tmp: Path, argv: list[str], script: str) -> dict:
    """Run an upstream file with `datasets` (the readable view) in the working directory."""
    tgar_data.readable_view(ROOT, tmp)
    (tmp / "results").mkdir()
    cwd, old_argv = os.getcwd(), sys.argv
    os.chdir(tmp)
    sys.argv = [script] + argv
    try:
        return runpy.run_path(str(HERE / "upstream" / script), run_name="__main__")
    finally:
        os.chdir(cwd)
        sys.argv = old_argv


class TestPlan(unittest.TestCase):
    def test_upstream_files_for_a_run(self):
        self.assertEqual(tgar_data.plan("2021Q1"), {"train_file": "2020Q3", "test_file": "2020Q4"})
        self.assertEqual(tgar_data.plan("2021Q3"), {"train_file": "2021Q1", "test_file": "2021Q2"})
        self.assertEqual(tgar_data.plan("2022Q4"), {"train_file": "2022Q2", "test_file": "2022Q3"})

    def test_files_after_2023Q3_are_refused(self):
        with self.assertRaises(PermissionError):      # a target in 2024 needs file 2023Q4
            tgar_data.plan("2024Q1")
        with self.assertRaises(PermissionError):
            tgar_data.node_rows(ROOT, "2023Q4")
        with self.assertRaises(PermissionError):
            tgar_data.file_labels(ROOT, "2023Q4")

    def test_view_holds_nothing_after_2023Q3(self):
        with tempfile.TemporaryDirectory() as tmp:
            view = tgar_data.readable_view(ROOT, Path(tmp))
            nodes = sorted(p.stem for p in (view / "nodes").iterdir())
            edges = sorted(p.stem for p in (view / "edges").iterdir())
        self.assertEqual(nodes[0], "2016Q1")
        self.assertEqual(nodes[-1], "2023Q3")
        self.assertEqual(len(nodes), 31)
        self.assertEqual(edges, [f"edge_{q}" for q in nodes])


class TestAgainstUpstream(unittest.TestCase):
    """The port's parsing equals upstream utils.load_data on the same files."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(HERE / "upstream"))
        import utils as upstream  # noqa: E402
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            tgar_data.readable_view(ROOT, Path(tmp))
            os.chdir(tmp)
            try:
                cls.up = upstream.load_data(2020, 2)
            finally:
                os.chdir(cwd)

    def test_native_equals_load_data(self):
        label_to_index, labels, features, edge_index = self.up
        mine = tgar_data.load_pair(ROOT, "2020Q2", "native")
        self.assertEqual(mine["label_to_index"], label_to_index)
        self.assertTrue(torch.equal(mine["labels"], labels))
        self.assertTrue(torch.equal(mine["features"], features))
        self.assertTrue(torch.equal(mine["edge_index"], edge_index))
        self.assertEqual((mine["n_train"], mine["n_test"]), (4548, 4548))

    def test_protocol_keeps_features_and_edges_and_hides_the_test_label(self):
        label_to_index, labels, features, edge_index = self.up
        mine = tgar_data.load_pair(ROOT, "2020Q2", "protocol")
        self.assertTrue(torch.equal(mine["features"], features))
        self.assertTrue(torch.equal(mine["edge_index"], edge_index))
        index_to_label = {v: k for k, v in label_to_index.items()}
        expected = torch.LongTensor([int(index_to_label[int(v)]) - 1 for v in labels[:4548]])
        self.assertTrue(torch.equal(mine["labels"][:4548], expected))
        self.assertTrue(bool((mine["labels"][4548:] == -1).all()))

    def test_two_disjoint_halves(self):
        mine = tgar_data.load_pair(ROOT, "2020Q2", "protocol")
        e = mine["edge_index"]
        self.assertTrue(bool(((e < 4548).all(dim=1) | (e >= 4548).all(dim=1)).all()))


class TestLabelsAgainstFrames(unittest.TestCase):
    def test_file_label_is_next_quarter_rating(self):
        import mainline_m1 as m
        frames = m.Frames(ROOT)
        for q in ("2018Q3", "2019Q4", "2020Q3", "2022Q2"):   # frames.y(q+1) opens file(q+1): stay <= 2022Q3
            y = np.asarray(tgar_data.file_labels(ROOT, q))
            self.assertTrue(np.array_equal(y, frames.y(tgar_data.shift(q, 1))), q)


class TestEvalSplit(unittest.TestCase):
    def test_split_equals_make_episode(self):
        for t, seed in (("2019Q2", 44), ("2021Q3", 43), ("2022Q3", 45)):
            truth, support, query = eval_tgar.episode_split(ROOT, t, seed)
            ep = make_episode(ROOT, t, seed, history=0)
            self.assertTrue(np.array_equal(truth, ep["target"]["y"]), t)
            self.assertTrue(np.array_equal(support, ep["support"]), t)
            self.assertTrue(np.array_equal(query, ep["query"]), t)

    def test_split_opens_nothing_after_t_minus_1(self):
        paths = opened_paths(eval_tgar.episode_split, ROOT, "2022Q4", 43)
        self.assertTrue(paths)
        self.assertFalse([p for p in paths if "2022Q4" in p or "2023" in p], paths)


class TestLoopEqualsTrainPy(unittest.TestCase):
    """With upstream's labels, seed 1234 and the CPU, the port's training loop ends where train.py's
    own loop ends: the same test-half log-probabilities, bit for bit."""

    def test_four_epochs_with_snapshots_every_two(self):
        # epochs 1 and 3 are not snapshots: the loop must still pass over the test loader there, as train.py does
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            g = upstream_run_in(tmp / "up", ["--net", "TGAR", "--year", "2020", "--quarter", "2",
                                             "--epochs", "4"], "train.py")
            theirs = train_tgar.half_logp(g["model"], g["testload"], 4548, 4548)
            train_tgar.main(["--data-dir", str(ROOT), "--mode", "native", "--target", "2020Q2", "--seed", "1234",
                             "--epochs", "4", "--snapshot-every", "2", "--output-dir", str(tmp / "mine")])
            z = np.load(tmp / "mine" / "native_2020Q2_s1234.npz")
            rec = json.loads((tmp / "mine" / "native_2020Q2_s1234.json").read_text())
        self.assertEqual(list(z["epochs"]), [2, 4])
        self.assertTrue(np.array_equal(z["logp"][-1], theirs))
        self.assertFalse(np.array_equal(z["logp"][0], theirs))       # epochs 3 and 4 did move it
        self.assertEqual(rec["test_acc"][-1], float((theirs.argmax(1) == g["labels"][4548:].numpy()).mean()))
        self.assertEqual(set(rec["provenance"]["data"]), {"nodes/2019Q4.csv", "nodes/2020Q1.csv",
                                                           "edges/edge_2019Q4.csv", "edges/edge_2020Q1.csv"})

    def check_other_net(self, net: str):
        # train.py's two other networks: the same loop, the same bits
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            g = upstream_run_in(tmp / "up", ["--net", net, "--year", "2020", "--quarter", "2", "--epochs", "4"],
                                "train.py")
            self.assertEqual(g["gnnnet"].model_name, net)
            theirs = train_tgar.half_logp(g["model"], g["testload"], 4548, 4548)
            train_tgar.main(["--data-dir", str(ROOT), "--mode", "native", "--target", "2020Q2", "--seed", "1234",
                             "--epochs", "4", "--snapshot-every", "2", "--output-dir", str(tmp / "mine"),
                             "--net", net])
            self.assertFalse((tmp / "mine" / "native_2020Q2_s1234.npz").exists())
            z = np.load(tmp / "mine" / f"native_{net}_2020Q2_s1234.npz")
            rec = json.loads((tmp / "mine" / f"native_{net}_2020Q2_s1234.json").read_text())
        self.assertEqual(rec["net"], net)
        self.assertEqual(list(z["epochs"]), [2, 4])
        self.assertTrue(np.array_equal(z["logp"][-1], theirs))
        self.assertFalse(np.array_equal(z["logp"][0], theirs))

    def test_gcn_four_epochs_equal_train_py(self):
        self.check_other_net("GCN")

    def test_gat_four_epochs_equal_train_py(self):
        self.check_other_net("GAT")

    def test_run_names(self):
        self.assertEqual(train_tgar.run_stem("protocol", "2021Q1", 1234), "protocol_2021Q1_s1234")
        self.assertEqual(train_tgar.run_stem("protocol", "2021Q1", 1234, "GAT"), "protocol_GAT_2021Q1_s1234")
        self.assertEqual(run_native_tgar.native_stem("2021Q2", 2000), "native_2021Q2_e2000")
        self.assertEqual(run_native_tgar.native_stem("2021Q2", 2000, "GCN"), "native_GCN_2021Q2_e2000")
        with self.assertRaises(ValueError):
            train_tgar.run_stem("protocol", "2021Q1", 1234, "MLP")


def scrambled_copy(tmp: Path, last: str, scramble: str | None) -> Path:
    """A data dir with the files up to `last` (symlinked), where the label column of file `scramble`
    is replaced (every label moves)."""
    root = tmp / "datasets"
    (root / "nodes").mkdir(parents=True)
    (root / "edges").mkdir()
    for src in sorted((ROOT / "nodes").glob("*.csv")):
        q = src.stem
        if tgar_data.quarter_index(q) > tgar_data.quarter_index(last):
            continue
        os.symlink(ROOT / "edges" / f"edge_{q}.csv", root / "edges" / f"edge_{q}.csv")
        if q != scramble:
            os.symlink(src, root / "nodes" / src.name)
            continue
        lines = src.read_text().splitlines()
        out = [lines[0]]
        for line in lines[1:]:
            f = line.split(",")
            out.append(",".join(f[:-3] + [str(int(f[-3]) % 4 + 1)] + f[-2:]))
        (root / "nodes" / src.name).write_text("\n".join(out) + "\n")
    return root


class TestProtocolCanary(unittest.TestCase):
    """Behavioural isolation: scrambling file(t-1)'s labels (= Y_t) must not move one bit of the
    protocol run's output; scrambling file(t-2)'s (the training label) must."""

    def run_small(self, root: Path, out: Path) -> np.ndarray:
        torch.set_num_threads(1)
        train_tgar.main(["--data-dir", str(root), "--mode", "protocol", "--target", "2020Q2", "--seed", "1",
                         "--epochs", "2", "--snapshot-every", "1", "--output-dir", str(out), "--small"])
        return np.load(out / "protocol_2020Q2_s1.npz")["logp"]

    def test_hidden_label_cannot_move_the_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            clean = self.run_small(scrambled_copy(tmp / "clean", "2020Q1", None), tmp / "o1")
            hidden = self.run_small(scrambled_copy(tmp / "hidden", "2020Q1", "2020Q1"), tmp / "o2")
            train = self.run_small(scrambled_copy(tmp / "train", "2020Q1", "2019Q4"), tmp / "o3")
        self.assertEqual(clean.shape, (2, 4548, 4))
        self.assertTrue(np.isfinite(clean).all())
        self.assertTrue(np.array_equal(clean, hidden))     # file(t-1) = Y_t: never read
        self.assertFalse(np.array_equal(clean, train))     # file(t-2) = Y_(t-1): the training label

    def test_protocol_run_opens_only_its_two_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = opened_paths(train_tgar.main, ["--data-dir", str(ROOT), "--mode", "protocol",
                                                   "--target", "2020Q2", "--seed", "1", "--epochs", "1",
                                                   "--snapshot-every", "1", "--output-dir", tmp, "--small"])
        self.assertEqual(sorted({Path(p).name for p in paths}),
                         ["2019Q4.csv", "2020Q1.csv", "edge_2019Q4.csv", "edge_2020Q1.csv"])

    def test_training_batch_guard(self):
        class Batch:
            batch_size = 3
            n_id = torch.tensor([0, 1, 2])
            y = torch.tensor([0, 1, -1])
        with self.assertRaises(RuntimeError):
            train_tgar.check_train_batch(Batch(), 4548)       # a hidden label in the loss
        Batch.y, Batch.n_id = torch.tensor([0, 1, 2]), torch.tensor([0, 1, 4548])
        with self.assertRaises(RuntimeError):
            train_tgar.check_train_batch(Batch(), 4548)       # a test-half node in the batch
        Batch.n_id = torch.tensor([0, 1, 2])
        train_tgar.check_train_batch(Batch(), 4548)


class TestNativeReport(unittest.TestCase):
    def test_parse_classification_report(self):
        from sklearn.metrics import accuracy_score, classification_report, f1_score
        rng = np.random.default_rng(0)
        t, p = rng.integers(0, 4, 500), rng.integers(0, 4, 500)
        text = "\nTGAR epochs 3\n" + classification_report(t, p, digits=5) + "\n"
        got = run_native_tgar.parse_report(text)
        self.assertAlmostEqual(got["acc"], accuracy_score(t, p), places=5)
        self.assertAlmostEqual(got["macro_f1"], f1_score(t, p, average="macro"), places=5)
        with self.assertRaises(RuntimeError):
            run_native_tgar.parse_report(text + text)
        gcn = text.replace("TGAR epochs", "GCN epochs")
        self.assertEqual(run_native_tgar.parse_report(gcn, "GCN"), got)
        with self.assertRaises(RuntimeError):
            run_native_tgar.parse_report(gcn)                         # a GCN report is not a TGAR report


def confident_logp(pred: np.ndarray) -> np.ndarray:
    p = np.full((len(pred), 4), 0.01)
    p[np.arange(len(pred)), pred] = 0.97
    return np.log(p)


class TestEvalArms(unittest.TestCase):
    """tgar_arms on synthetic snapshots: which snapshot each arm reads, and the R inputs."""

    def setUp(self):
        self.ys = np.repeat(np.arange(4), 4)                      # 16 support rows, 4 per class
        self.truth = np.tile(np.arange(4), 6)                     # 24 query rows
        self.support, self.query = np.arange(16), np.arange(16, 40)
        wrong_s = (self.ys + 1) % 4
        half_q = np.where(np.arange(24) < 12, self.truth, (self.truth + 1) % 4)      # query accuracy 0.50
        quarter_q = np.where(np.arange(24) < 6, self.truth, (self.truth + 1) % 4)    # query accuracy 0.25
        half_s = np.where(np.arange(16) % 2 == 0, self.ys, wrong_s)
        snaps = [(np.zeros(16, int), np.zeros(24, int)),        # epoch 20: all class 0
                 (self.ys, half_q),                            # epoch 40: support perfect, query 0.50
                 (self.ys, quarter_q),                         # epoch 60: support perfect (tie), query 0.25
                 (half_s, half_q)]                             # epoch 80 (last): query 0.50 (tie with 40)
        self.lp_all = np.stack([confident_logp(np.concatenate(s)) for s in snaps])
        self.epochs = np.array([20, 40, 60, 80])
        rng = np.random.default_rng(0)
        self.onehot = np.eye(4)[rng.integers(0, 4, 40)]
        self.lp_p = np.log(rng.dirichlet(np.ones(4), 40))

    def test_snapshot_choices(self):
        preds, support_epoch, oracle_epoch = eval_tgar.tgar_arms(
            self.epochs, self.lp_all, self.support, self.query, self.ys, self.truth, self.onehot, self.lp_p)
        self.assertEqual(support_epoch, 60)                       # support tie 40/60 -> the later
        self.assertEqual(oracle_epoch, 40)                        # query-accuracy tie 40/80 -> the earlier
        self.assertTrue(np.array_equal(preds["TGAR_last"], self.lp_all[3][self.query].argmax(1)))
        self.assertTrue(np.array_equal(preds["TGAR_support"], self.lp_all[2][self.query].argmax(1)))
        self.assertTrue(np.array_equal(preds["TGAR_oracle"], self.lp_all[1][self.query].argmax(1)))

    def test_r_arms_read_the_last_snapshot(self):
        import mainline_m1 as m
        preds, _, _ = eval_tgar.tgar_arms(self.epochs, self.lp_all, self.support, self.query, self.ys, self.truth,
                                          self.onehot, self.lp_p)
        for name, z in (("TGAR+R1", self.lp_all[3]), ("TGAR+R2", np.hstack([self.lp_all[3], self.onehot])),
                        ("R2+TGAR", np.hstack([self.lp_p, self.onehot, self.lp_all[3]]))):
            expected = m.fit_lr(z[self.support], self.ys)(z[self.query])
            self.assertTrue(np.array_equal(preds[name], expected), name)

    def test_seed_pairing(self):
        self.assertEqual(eval_tgar.TGAR_SEED, {0: 1234, 1: 1235, 2: 1236})
        self.assertEqual(eval_tgar.NET, "TGAR")

    def test_variant_names_the_arms_and_pairs_its_seeds(self):
        import eval_variant
        saved = eval_tgar.NET, dict(eval_tgar.TGAR_SEED)
        try:
            eval_variant.configure("GAT", 1234)
            preds, _, _ = eval_tgar.tgar_arms(self.epochs, self.lp_all, self.support, self.query, self.ys,
                                              self.truth, self.onehot, self.lp_p)
            self.assertEqual(set(preds), {"GAT_last", "GAT_support", "GAT_oracle", "GAT+R1", "GAT+R2", "R2+GAT"})
            eval_variant.configure("TGAR", 3234)
            self.assertEqual(eval_tgar.TGAR_SEED, {0: 3234, 1: 3235, 2: 3236})
            with self.assertRaises(SystemExit):
                eval_variant.configure("GCN", 2234)                   # not a pre-specified variant
        finally:
            eval_tgar.NET, eval_tgar.TGAR_SEED = saved[0], saved[1]


class TestEvalLoadRun(unittest.TestCase):
    def test_load_run_checks_the_record(self):
        ids = np.arange(5, dtype=np.int64)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            npz = tmp / "protocol_2021Q1_s1234.npz"
            np.savez_compressed(npz, epochs=np.arange(20, 2001, 20), logp=np.zeros((100, 5, 4), np.float32), ids=ids)
            import hashlib
            meta = dict(eval_tgar.EXPECTED, target="2021Q1", seed=1234,
                        plan={"train_file": "2020Q3", "test_file": "2020Q4"},
                        npz_sha256=hashlib.sha256(npz.read_bytes()).hexdigest())
            (tmp / "protocol_2021Q1_s1234.json").write_text(json.dumps(meta))
            epochs, logp = eval_tgar.load_run(tmp, "2021Q1", 1234, ids)
            self.assertEqual(len(epochs), 100)
            with self.assertRaises(RuntimeError):
                eval_tgar.load_run(tmp, "2021Q1", 1234, ids[::-1].copy())
            (tmp / "protocol_2021Q1_s1234.json").write_text(json.dumps(dict(meta, epochs=1000)))
            with self.assertRaises(RuntimeError):
                eval_tgar.load_run(tmp, "2021Q1", 1234, ids)
            # a GCN run is found under its own name and must say it is a GCN run
            (tmp / "protocol_GCN_2021Q1_s1234.npz").write_bytes(npz.read_bytes())
            (tmp / "protocol_GCN_2021Q1_s1234.json").write_text(json.dumps(dict(meta, net="GCN")))
            saved = eval_tgar.NET
            try:
                eval_tgar.NET = "GCN"
                self.assertEqual(len(eval_tgar.load_run(tmp, "2021Q1", 1234, ids)[0]), 100)
                (tmp / "protocol_GCN_2021Q1_s1234.json").write_text(json.dumps(dict(meta, net="GAT")))
                with self.assertRaises(RuntimeError):
                    eval_tgar.load_run(tmp, "2021Q1", 1234, ids)
            finally:
                eval_tgar.NET = saved


if __name__ == "__main__":
    unittest.main()
