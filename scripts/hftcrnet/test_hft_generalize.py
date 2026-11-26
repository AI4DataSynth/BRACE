"""Tests of the HFTCRNet port on panels of other sizes (test_ports_synthetic), and that on AI4Risk its size-general
contagion chains are upstream's own. Run from the repository root (torch_geometric; the AI4Risk class needs the data):
  CUDA_VISIBLE_DEVICES= .venv/bin/python -m unittest discover -s scripts/hftcrnet -p "test_hft_generalize.py" -v
The AI4Risk root is PORTS_DATA_DIR (default upstream/interbank/datasets); nothing after file 2022Q3 is opened.
"""
from __future__ import annotations

import builtins
import os
import random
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
sys.path.insert(0, str(HERE / "upstream"))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import eval_hft  # noqa: E402
import hft_data  # noqa: E402
import test_ports_synthetic as synth  # noqa: E402
import train_hft  # noqa: E402
from core_episode_protocol import make_episode  # noqa: E402
from generate_contagionlist import (  # noqa: E402  (upstream, verbatim)
    adjacency_list,
    get_all_paths_from_edge_index,
    sort_edges_by_weight,
)
from hft_contagion import MAX_PATH_LENGTH, MAX_PATHLIST_LENGTH, chain_paths, contagion_chains  # noqa: E402

AI4RISK = Path(os.environ.get("PORTS_DATA_DIR", "upstream/interbank/datasets")).resolve()
READABLE = [q for q in synth.QUARTERS if hft_data.quarter_index(q) <= hft_data.quarter_index(hft_data.LAST_READABLE)]
UPSTREAM_PAD = 4548
"""The padding id written into upstream's get_all_paths_from_edge_index (AI4Risk's bank count)."""


def upstream_adjacency(root: Path, q: str, seed: int) -> tuple[list[list[int]], int]:
    """file(q)'s adjacency as contagion_chains builds it (RNG seeded, upstream's functions), and upstream's bank count
    (the largest id on an edge + 1)."""
    rows = hft_data.read_rows(root / "edges" / f"edge_{q}.csv")
    edge_attr = torch.FloatTensor([float(w) for _, _, w in rows]).unsqueeze(0).permute(1, 0)
    edge_index = torch.IntTensor([[int(s), int(e)] for s, e, _ in rows])
    random.seed(seed)
    adjacency = adjacency_list(sort_edges_by_weight(edge_index, edge_attr), MAX_PATH_LENGTH)
    return adjacency, int(edge_index.max()) + 1


def upstream_chains(root: Path, q: str, seed: int) -> torch.Tensor:
    """Upstream's own chains: its paths (bank count = the largest id on an edge + 1, padding id 4548) over the scaled
    features with one zero row appended."""
    adjacency, count = upstream_adjacency(root, q, seed)
    paths = get_all_paths_from_edge_index(adjacency, count, MAX_PATH_LENGTH, MAX_PATHLIST_LENGTH)
    feature = hft_data.load_file(root, q)["features"]
    extended = torch.cat((feature, torch.zeros((1, feature.shape[1]))), dim=0)
    return extended[torch.IntTensor(paths).long()]


def n_banks(root: Path, q: str) -> int:
    return len(hft_data.read_rows(root / "nodes" / f"{q}.csv"))


@unittest.skipUnless((AI4RISK / "nodes").is_dir(), "no AI4Risk data root")
class TestChainsAgainstUpstreamOnAI4Risk(unittest.TestCase):
    """AI4Risk: the size-general chains are upstream's computation, on every quarter the port may read."""

    def test_paths_on_every_readable_quarter(self):
        compared = 0
        for q in READABLE:
            adjacency, count = upstream_adjacency(AI4RISK, q, 7)
            n = n_banks(AI4RISK, q)
            self.assertEqual(count, n, q)          # upstream's bank count (largest id + 1) is the node file's
            self.assertEqual(chain_paths(adjacency, n),
                             get_all_paths_from_edge_index(adjacency, count, MAX_PATH_LENGTH, MAX_PATHLIST_LENGTH), q)
            compared += 1
        self.assertEqual(compared, 27)
        print(f"\n  chain paths equal upstream's on {compared} quarters", flush=True)

    def test_chains_equal_upstream(self):
        for q, seed in (("2016Q1", 7), ("2020Q2", 1234), ("2022Q3", 1235)):
            self.assertTrue(torch.equal(contagion_chains(AI4RISK, q, seed), upstream_chains(AI4RISK, q, seed)), q)


class SmallPanel(unittest.TestCase):
    """A synthetic panel of 37 banks in AI4Risk's layout, written once per class."""
    n = synth.DEFAULT_N

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = synth.write_panel(Path(cls.tmp.name) / "datasets", cls.n, synth.DEFAULT_SEED)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()


class TestChainsOnSmallPanel(SmallPanel):
    def test_paths_are_upstreams_with_the_padding_renamed(self):
        # with fewer banks than 4548, upstream's padding id is unambiguous: renamed to n it must give our paths
        for q in READABLE:
            adjacency, _ = upstream_adjacency(self.root, q, 7)
            adjacency = adjacency + [[] for _ in range(self.n - len(adjacency))]
            theirs = get_all_paths_from_edge_index(adjacency, self.n, MAX_PATH_LENGTH, MAX_PATHLIST_LENGTH)
            renamed = [[[self.n if v == UPSTREAM_PAD else v for v in path] for path in paths] for paths in theirs]
            self.assertEqual(chain_paths(adjacency, self.n), renamed, q)

    def test_shape_rows_and_zero_padding(self):
        q = "2019Q3"
        chains = contagion_chains(self.root, q, 7)
        self.assertEqual(tuple(chains.shape), (self.n, MAX_PATHLIST_LENGTH, MAX_PATH_LENGTH, 70))
        adjacency, _ = upstream_adjacency(self.root, q, 7)
        paths = torch.tensor(chain_paths(adjacency + [[] for _ in range(self.n - len(adjacency))], self.n))
        feature = hft_data.load_file(self.root, q)["features"]
        pad = paths == self.n
        self.assertTrue(bool(pad.any()) and bool((~pad).any()))
        self.assertTrue(torch.equal(chains[pad], torch.zeros_like(chains[pad])))
        self.assertTrue(torch.equal(chains[~pad], feature[paths[~pad]]))
        self.assertTrue(torch.equal(paths[:, 0, 0], torch.arange(self.n)))     # every bank's first chain starts at it

    def test_last_bank_without_edges(self):
        q = synth.ISOLATED_LAST[0]
        adjacency, count = upstream_adjacency(self.root, q, 7)
        self.assertEqual(count, self.n - 1)          # upstream would build chains for n - 1 banks only
        self.assertEqual(len(get_all_paths_from_edge_index(adjacency, count, 8, 8)), self.n - 1)
        chains = contagion_chains(self.root, q, 7)
        feature = hft_data.load_file(self.root, q)["features"]
        self.assertEqual(chains.shape[0], self.n)
        self.assertTrue(torch.equal(chains[-1, 0, 0], feature[-1]))           # its one chain: itself, then padding
        self.assertEqual(float(chains[-1, 0, 1:].abs().sum()), 0.0)
        self.assertEqual(float(chains[-1, 1:].abs().sum()), 0.0)

    def test_ids_and_edges_must_fit_the_panel(self):
        q = "2019Q3"
        for name, edit in (("ids", "nodes"), ("edge", "edges")):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "datasets"
                shutil.copytree(self.root, root)
                if edit == "nodes":                                            # ids 1..n instead of 0..n-1
                    path = root / "nodes" / f"{q}.csv"
                    lines = path.read_text(encoding="utf-8").splitlines()
                    lines = [lines[0]] + [str(int(r.split(",", 1)[0]) + 1) + "," + r.split(",", 1)[1]
                                          for r in lines[1:]]
                else:                                                          # an edge to bank n, which is not there
                    path = root / "edges" / f"edge_{q}.csv"
                    lines = path.read_text(encoding="utf-8").splitlines() + [f"0,{self.n},10.0"]
                path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
                with self.assertRaises(RuntimeError, msg=name):
                    contagion_chains(root, q, 7)


class TestChainsOnLargePanel(unittest.TestCase):
    """More banks than 4548: upstream's literal padding id would be a real bank (4548); here padding is n."""

    def test_padding_is_n_and_bank_4548_is_a_bank(self):
        n, q = 4560, "2020Q2"
        with tempfile.TemporaryDirectory() as tmp:
            root = synth.write_panel(Path(tmp) / "datasets", n, 3, quarters=(q,), isolated_last=())
            chains = contagion_chains(root, q, 7)
            adjacency, count = upstream_adjacency(root, q, 7)
            feature = hft_data.load_file(root, q)["features"]
        self.assertEqual(count, n)
        self.assertEqual(tuple(chains.shape), (n, 8, 8, 70))
        paths = torch.tensor(chain_paths(adjacency, n))
        pad, bank = paths == n, paths == UPSTREAM_PAD
        self.assertTrue(bool(bank.any()))
        self.assertTrue(torch.equal(chains[bank], feature[UPSTREAM_PAD].expand(int(bank.sum()), 70)))
        self.assertGreater(float(feature[UPSTREAM_PAD].abs().sum()), 0.0)
        self.assertTrue(torch.equal(chains[pad], torch.zeros_like(chains[pad])))
        # upstream's own function pads with 4548 here: rows of a real bank where the chain has ended
        theirs = torch.tensor(get_all_paths_from_edge_index(adjacency, n, 8, 8))
        self.assertGreater(int((theirs == UPSTREAM_PAD).sum()), int(bank.sum()))


def opened_paths(fn, *args):
    """Call fn(*args) and return every path under a `datasets` directory it opened (open or pandas)."""
    import pandas as pd
    seen = []
    real_open, real_read_csv = builtins.open, pd.read_csv

    def spy_open(path, *a, **k):
        seen.append(str(path))
        return real_open(path, *a, **k)

    def spy_read_csv(path, *a, **k):
        seen.append(str(path))
        return real_read_csv(path, *a, **k)

    with mock.patch("builtins.open", spy_open), mock.patch.object(pd, "read_csv", spy_read_csv):
        fn(*args)
    return [p for p in seen if "datasets" in p.replace("\\", "/")]


class TestTrainOnSmallPanel(SmallPanel):
    target = "2019Q3"

    def run_small(self, root: Path, out: Path, *extra: str, mode: str = "protocol", seed: int = 1) -> dict:
        torch.set_num_threads(1)
        return train_hft.main(["--data-dir", str(root), "--mode", mode, "--target", self.target, "--seed", str(seed),
                               "--epochs", "2", "--snapshot-every", "1", "--output-dir", str(out), *extra])

    def test_protocol_run_rows_and_shapes(self):
        import mainline_m1 as m
        with tempfile.TemporaryDirectory() as tmp:
            rec = self.run_small(self.root, Path(tmp), "--small")
            z = synth.read_npz(Path(tmp) / f"protocol_{self.target}_s1.npz")
            logp, ids, epochs = z["logp"], z["ids"], z["epochs"]
        self.assertEqual(logp.shape, (2, self.n, 4))
        self.assertTrue(np.isfinite(logp).all())
        self.assertTrue(np.allclose(np.exp(logp).sum(axis=2), 1.0, atol=1e-5))
        self.assertEqual(list(epochs), [1, 2])
        self.assertTrue(np.array_equal(ids, np.asarray(m.Frames(self.root).ids, dtype=np.int64)))
        self.assertEqual(rec["hyperparameters"]["num_nodes"], self.n)
        self.assertEqual(rec["plan"], hft_data.plan(self.target, "protocol"))
        self.assertEqual(rec["files"]["test"], hft_data.window_files(hft_data.shift(self.target, -1)))

    def test_native_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = self.run_small(self.root, Path(tmp), "--small", mode="native")
        self.assertTrue(0.0 <= rec["best_f1"] <= 1.0 and 0.0 <= rec["best_acc"] <= 1.0)

    def test_full_size_on_the_cpu_needs_allow_cpu(self):
        if torch.cuda.is_available():
            self.skipTest("a GPU is visible")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit):
                self.run_small(self.root, Path(tmp) / "a")
            rec = train_hft.main(["--data-dir", str(self.root), "--mode", "protocol", "--target", self.target,
                                  "--seed", "1", "--epochs", "1", "--snapshot-every", "1",
                                  "--output-dir", str(Path(tmp) / "b"), "--allow-cpu"])
        self.assertEqual((rec["device"], rec["hyperparameters"]["d_model"]), ("cpu", 256))

    def test_hidden_label_cannot_move_the_output(self):
        last = hft_data.shift(self.target, -1)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            runs = {}
            for name, scramble in (("clean", None), ("hidden", last), ("train", hft_data.shift(self.target, -2))):
                root = synth.scrambled_copy(self.root, tmp / name, last, scramble, move_srisk=True)
                self.run_small(root, tmp / f"o_{name}", "--small")
                runs[name] = synth.read_npz(tmp / f"o_{name}" / f"protocol_{self.target}_s1.npz")["logp"]
        self.assertTrue(np.array_equal(runs["clean"], runs["hidden"]))      # file(t-1) = Y_t: never read
        self.assertFalse(np.array_equal(runs["clean"], runs["train"]))      # file(t-2) = Y_(t-1): the training label

    def test_evaluation_on_the_small_panel(self):
        import mainline_m1 as m
        for t, seed in (("2019Q3", 43), ("2021Q1", 44), ("2022Q4", 45)):
            truth, support, query = eval_hft.episode_split(self.root, t, seed)
            ep = make_episode(self.root, t, seed, history=0)
            self.assertTrue(np.array_equal(truth, ep["target"]["y"]), t)
            self.assertTrue(np.array_equal(support, ep["support"]), t)
            self.assertTrue(np.array_equal(query, ep["query"]), t)
            self.assertEqual(len(support) + len(query), self.n)
        paths = opened_paths(eval_hft.episode_split, self.root, "2022Q4", 43)
        self.assertTrue(paths)
        self.assertFalse([p for p in paths if "2022Q4" in p], paths)
        # one cell of eval_hft's arms on a short run's snapshots
        with tempfile.TemporaryDirectory() as tmp:
            self.run_small(self.root, Path(tmp), "--small")
            z = synth.read_npz(Path(tmp) / f"protocol_{self.target}_s1.npz")
            epochs, lp_all = z["epochs"], z["logp"]
        frames = m.Frames(self.root)
        t = self.target
        prev = frames.y(m.previous_quarter(t))
        truth_all, support, query = eval_hft.episode_split(self.root, t, 43)
        visible = truth_all.copy()
        visible[query] = -1
        model = m.fit_p(frames, m.training_quarters(int(t[:4]), "last3"), "lag", 0)
        logp = np.log(np.clip(model.predict_proba(m.p_inputs(frames, t, "lag")), 1e-6, 1.0))
        x_mm = MinMaxScaler().fit_transform(frames.x(m.previous_quarter(t)))
        preds = m.predict_cell(logp, prev, x_mm, visible, support, query, "R1", {"M1+HFT": lp_all[-1]})
        ys = visible[support]
        best = max(range(len(epochs)), key=lambda k: (m.macro_f1(lp_all[k][support].argmax(1), ys), k))
        preds["HFT_support"] = lp_all[best][query].argmax(1)
        preds["HFT+R2"] = m.fit_lr(np.hstack([lp_all[-1], m.EYE[prev]])[support], ys)(
            np.hstack([lp_all[-1], m.EYE[prev]])[query])
        for arm, p in preds.items():
            self.assertEqual(p.shape, (len(query),), arm)
            self.assertTrue(set(np.unique(p)) <= {0, 1, 2, 3}, arm)


if __name__ == "__main__":
    unittest.main()
