"""Tests of the TGAR port (TGAR, GCN and GAT) on a panel of another size (test_ports_synthetic). Run from the
repository root (needs torch_geometric and pyg-lib):
  CUDA_VISIBLE_DEVICES= .venv/bin/python -m unittest discover -s scripts/tgar -p "test_tgar_generalize.py" -v
"""
from __future__ import annotations

import builtins
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import eval_tgar  # noqa: E402
import run_native_tgar  # noqa: E402
import test_ports_synthetic as synth  # noqa: E402
import tgar_data  # noqa: E402
import train_tgar  # noqa: E402
from core_episode_protocol import make_episode  # noqa: E402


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


class SmallPanel(unittest.TestCase):
    """A synthetic panel of 37 banks in AI4Risk's layout, written once per class."""
    n = synth.DEFAULT_N
    target = "2019Q3"

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = synth.write_panel(Path(cls.tmp.name) / "datasets", cls.n, synth.DEFAULT_SEED)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()


class TestSettings(unittest.TestCase):
    def test_batch_size_is_the_half_size(self):
        self.assertEqual(train_tgar.settings(37)["batchsize"], 37)
        self.assertEqual(list(train_tgar.settings(37)), list(train_tgar.TRAIN_PY))
        # AI4Risk: exactly train.py's defaults
        self.assertEqual(train_tgar.settings(4548), {"hiddim": 256, "droprate": 0.5, "hidlayers": 2, "p": 1,
                                                     "hyper_k": 4, "batchsize": 4548, "num_neighbors": [-1],
                                                     "lr": 1e-2, "weight_decay": 5e-4})

    def test_native_path_knows_upstreams_halves(self):
        self.assertEqual(run_native_tgar.upstream_halves(), (4548, 4548))      # utils.preprocess's masks (AI4Risk)


class TestLoadPairOnSmallPanel(SmallPanel):
    def test_native_equals_upstream_load_data(self):
        # upstream utils.load_data has no size in it: on the small panel its parse must be the port's, for runs that
        # take each of its three branches (Q = 1, Q = 2, Q >= 3)
        sys.path.insert(0, str(HERE / "upstream"))
        import utils as upstream  # noqa: E402
        for run in ("2020Q1", "2020Q2", "2019Q3"):
            with tempfile.TemporaryDirectory() as tmp:
                tgar_data.readable_view(self.root, Path(tmp))
                cwd = os.getcwd()
                os.chdir(tmp)
                try:
                    label_to_index, labels, features, edge_index = upstream.load_data(int(run[:4]), int(run[5]))
                finally:
                    os.chdir(cwd)
            mine = tgar_data.load_pair(self.root, run, "native")
            self.assertEqual(mine["label_to_index"], label_to_index)
            self.assertTrue(torch.equal(mine["labels"], labels), run)
            self.assertTrue(torch.equal(mine["features"], features), run)
            self.assertTrue(torch.equal(mine["edge_index"], edge_index), run)
            self.assertEqual((mine["n_train"], mine["n_test"]), (self.n, self.n))

    def test_protocol_labels_and_disjoint_halves(self):
        mine = tgar_data.load_pair(self.root, self.target, "protocol")
        first = tgar_data.shift(self.target, -2)
        self.assertTrue(torch.equal(mine["labels"][:self.n], torch.LongTensor(tgar_data.file_labels(self.root, first))))
        self.assertTrue(bool((mine["labels"][self.n:] == -1).all()))
        e = mine["edge_index"]
        self.assertTrue(bool(((e < self.n).all(dim=1) | (e >= self.n).all(dim=1)).all()))
        self.assertEqual(mine["train_ids"], [str(i) for i in range(self.n)])
        self.assertEqual(mine["test_ids"], [str(i) for i in range(self.n)])

    def edited_root(self, tmp: Path, file: str, edit) -> Path:
        root = tmp / "datasets"
        shutil.copytree(self.root, root)
        path = root / file
        lines = path.read_text(encoding="utf-8").splitlines()
        path.write_text("\n".join(edit(lines)) + "\n", encoding="utf-8", newline="\n")
        return root

    def test_id_guards(self):
        first, second = tgar_data.plan(self.target).values()
        cases = {
            # a first-file id that equals a shifted second-file id (0 + 24271): the halves would meet
            "offset id": (f"nodes/{first}.csv",
                          lambda ls: ls[:-1] + [str(tgar_data.ID_OFFSET) + "," + ls[-1].split(",", 1)[1]]),
            "repeated id": (f"nodes/{second}.csv", lambda ls: ls[:2] + ["0," + ls[2].split(",", 1)[1]] + ls[3:]),
            "edge id": (f"edges/edge_{first}.csv", lambda ls: ls + [f"0,{tgar_data.ID_OFFSET + 3},1.0"]),
        }
        for name, (file, edit) in cases.items():
            with tempfile.TemporaryDirectory() as tmp:
                root = self.edited_root(Path(tmp), file, edit)
                with self.assertRaises(ValueError, msg=name):
                    tgar_data.load_pair(root, self.target, "protocol")


class TestTrainOnSmallPanel(SmallPanel):
    def run_small(self, root: Path, out: Path, net: str, *extra: str, mode: str = "protocol", epochs: int = 2,
                  every: int = 1, seed: int = 1) -> dict:
        torch.set_num_threads(1)
        return train_tgar.main(["--data-dir", str(root), "--mode", mode, "--target", self.target, "--seed", str(seed),
                                "--epochs", str(epochs), "--snapshot-every", str(every), "--output-dir", str(out),
                                "--net", net, *extra])

    def test_protocol_runs_rows_and_shapes(self):
        import mainline_m1 as m
        ids = np.asarray(m.Frames(self.root).ids, dtype=np.int64)
        for net in train_tgar.NETS:
            with tempfile.TemporaryDirectory() as tmp:
                rec = self.run_small(self.root, Path(tmp), net, "--small")
                z = synth.read_npz(Path(tmp) / f"{train_tgar.run_stem('protocol', self.target, 1, net)}.npz")
                logp, run_ids, epochs = z["logp"], z["ids"], z["epochs"]
            self.assertEqual(logp.shape, (2, self.n, 4), net)
            self.assertTrue(np.isfinite(logp).all(), net)
            self.assertTrue(np.allclose(np.exp(logp).sum(axis=2), 1.0, atol=1e-5), net)
            self.assertEqual(list(epochs), [1, 2])
            self.assertTrue(np.array_equal(run_ids, ids), net)
            self.assertEqual((rec["net"], rec["train_py"]["batchsize"]), (net, self.n))

    def test_one_batch_per_half(self):
        d = tgar_data.load_pair(self.root, self.target, "protocol")
        for net in train_tgar.NETS:
            train_tgar.seed_everything(1)
            model, loader, testload, n = train_tgar.build(d, torch.device("cpu"), 16, net)
            train, test = list(loader), list(testload)
            self.assertEqual((n, len(train), len(test)), (self.n, 1, 1), net)
            self.assertTrue(torch.equal(train[0].n_id[:train[0].batch_size], torch.arange(self.n)))
            self.assertTrue(torch.equal(test[0].n_id[:test[0].batch_size], torch.arange(self.n, 2 * self.n)))

    def test_native_four_epochs(self):
        for net in train_tgar.NETS:
            with tempfile.TemporaryDirectory() as tmp:
                rec = self.run_small(self.root, Path(tmp), net, mode="native", epochs=4, every=2, seed=1234)
                z = synth.read_npz(Path(tmp) / f"{train_tgar.run_stem('native', self.target, 1234, net)}.npz")
            self.assertEqual(z["logp"].shape, (2, self.n, 4), net)
            self.assertEqual((len(rec["test_acc"]), rec["hiddim"]), (2, 256), net)

    def test_full_size_protocol_on_the_cpu_needs_allow_cpu(self):
        if torch.cuda.is_available():
            self.skipTest("a GPU is visible")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit):
                self.run_small(self.root, Path(tmp) / "a", "TGAR")
            rec = self.run_small(self.root, Path(tmp) / "b", "TGAR", "--allow-cpu", epochs=2, every=2)
        self.assertEqual((rec["device"], rec["hiddim"], rec["train_py"]["batchsize"]), ("cpu", 256, self.n))

    def test_hidden_label_cannot_move_the_output(self):
        last = tgar_data.shift(self.target, -1)
        for net in train_tgar.NETS:
            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                runs = {}
                for name, scramble in (("clean", None), ("hidden", last), ("train", tgar_data.shift(self.target, -2))):
                    root = synth.scrambled_copy(self.root, tmp / name, last, scramble, move_srisk=False)
                    self.run_small(root, tmp / f"o_{name}", net, "--small")
                    stem = train_tgar.run_stem("protocol", self.target, 1, net)
                    runs[name] = synth.read_npz(tmp / f"o_{name}" / f"{stem}.npz")["logp"]
            self.assertTrue(np.array_equal(runs["clean"], runs["hidden"]), net)    # file(t-1) = Y_t: never read
            self.assertFalse(np.array_equal(runs["clean"], runs["train"]), net)    # file(t-2): the training label

    def test_protocol_run_opens_only_its_two_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = opened_paths(self.run_small, self.root, Path(tmp), "TGAR", "--small")
        first, second = tgar_data.plan(self.target).values()
        self.assertEqual(sorted({Path(p).name for p in paths}),
                         sorted([f"{first}.csv", f"{second}.csv", f"edge_{first}.csv", f"edge_{second}.csv"]))

    def test_native_upstream_run_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError):
                run_native_tgar.run_one(self.root, self.target, 2, Path(tmp), "TGAR")
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_evaluation_on_the_small_panel(self):
        import mainline_m1 as m
        for t, seed in (("2019Q3", 43), ("2021Q1", 44), ("2022Q4", 45)):
            truth, support, query = eval_tgar.episode_split(self.root, t, seed)
            ep = make_episode(self.root, t, seed, history=0)
            self.assertTrue(np.array_equal(truth, ep["target"]["y"]), t)
            self.assertTrue(np.array_equal(support, ep["support"]), t)
            self.assertTrue(np.array_equal(query, ep["query"]), t)
        paths = opened_paths(eval_tgar.episode_split, self.root, "2022Q4", 43)
        self.assertTrue(paths)
        self.assertFalse([p for p in paths if "2022Q4" in p], paths)
        # eval_tgar's arms for one cell on a short run's snapshots (load_run accepts only full 2000-epoch runs)
        with tempfile.TemporaryDirectory() as tmp:
            self.run_small(self.root, Path(tmp), "TGAR", "--small")
            z = synth.read_npz(Path(tmp) / f"protocol_{self.target}_s1.npz")
            epochs, lp_all = z["epochs"], z["logp"]
            with self.assertRaises(RuntimeError):
                eval_tgar.load_run(Path(tmp), self.target, 1, np.arange(self.n))
        frames = m.Frames(self.root)
        t, prev_q = self.target, m.previous_quarter(self.target)
        prev = frames.y(prev_q)
        truth_all, support, query = eval_tgar.episode_split(self.root, t, 43)
        visible = truth_all.copy()
        visible[query] = -1
        ys, truth = visible[support], truth_all[query]
        model = m.fit_p(frames, m.training_quarters(int(t[:4]), "last3"), "lag", 0)
        lp_p = np.log(np.clip(model.predict_proba(m.p_inputs(frames, t, "lag")), 1e-6, 1.0))
        x_mm = MinMaxScaler().fit_transform(frames.x(prev_q))
        preds = m.predict_cell(lp_p, prev, x_mm, visible, support, query, "R1", {"M1+TGAR": lp_all[-1]})
        own, support_epoch, oracle_epoch = eval_tgar.tgar_arms(epochs, lp_all, support, query, ys, truth, m.EYE[prev],
                                                               lp_p)
        preds.update(own)
        self.assertIn(support_epoch, (1, 2))
        self.assertIn(oracle_epoch, (1, 2))
        self.assertEqual(set(own), {"TGAR_last", "TGAR_support", "TGAR_oracle", "TGAR+R1", "TGAR+R2", "R2+TGAR"})
        for arm, p in preds.items():
            self.assertEqual(p.shape, (len(query),), arm)
            self.assertEqual(set(m.score(p, truth)), {"acc", "mf1", "pred_sha256"}, arm)


if __name__ == "__main__":
    unittest.main()
