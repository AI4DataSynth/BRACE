"""Tests for the HFTCRNet port. Run from the repository root (needs the data and torch_geometric):
  CUDA_VISIBLE_DEVICES= .venv/bin/python -m unittest discover -s scripts/hftcrnet -p "test_hft.py" -v
"""
from __future__ import annotations

import builtins
import os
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
import eval_hft  # noqa: E402
import hft_data  # noqa: E402
import train_hft  # noqa: E402
from core_episode_protocol import make_episode  # noqa: E402
from hft_contagion import contagion_chains  # noqa: E402

ROOT = Path("upstream/interbank/datasets").resolve()


def opened_paths(fn, *args):
    """Call fn(*args) and return every path under ROOT it opened with builtins.open or pandas."""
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


class TestPlan(unittest.TestCase):
    def test_protocol_windows(self):
        p = hft_data.plan("2021Q1", "protocol")
        self.assertEqual(p, {"train_last": "2020Q3", "train_label": "2020Q3", "test_last": "2020Q4",
                             "test_label": None})
        self.assertEqual(hft_data.window_files(p["train_last"]), [f"{y}Q{q}" for y, q in
                         ((2019, 1), (2019, 2), (2019, 3), (2019, 4), (2020, 1), (2020, 2), (2020, 3))])

    def test_native_windows_are_run_sh(self):
        # run.sh for column 2021Q1: train 2019Q1..2020Q3, test 2019Q2..2020Q4; Target = next file
        p = hft_data.plan("2021Q1", "native")
        self.assertEqual((p["train_last"], p["train_label"], p["test_last"], p["test_label"]),
                         ("2020Q3", "2020Q4", "2020Q4", "2021Q1"))
        self.assertEqual(hft_data.window_files(p["test_last"])[0], "2019Q2")

    def test_files_after_2023Q3_are_refused(self):
        with self.assertRaises(PermissionError):
            hft_data.load_file(ROOT, "2023Q4")
        with self.assertRaises(PermissionError):
            hft_data.load_labels(ROOT, "2023Q4")
        with self.assertRaises(PermissionError):
            contagion_chains(ROOT, "2023Q4", 0)
        with self.assertRaises(PermissionError):      # a protocol target in 2024 needs file 2023Q4
            hft_data.load_window(ROOT, hft_data.plan("2024Q1", "protocol")["test_last"])


class TestAgainstUpstream(unittest.TestCase):
    """The port's parsing equals upstream utils.load_data_for_quarter on the same files."""

    def test_same_features_edges_and_shifted_labels(self):
        sys.path.insert(0, str(HERE / "upstream"))
        import utils as upstream  # noqa: E402
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "a", "b", "c"))
            os.symlink(ROOT, os.path.join(tmp, "datasets"))
            os.chdir(os.path.join(tmp, "a", "b", "c"))
            try:
                labels, features, edge_index, sriskrs, sriskvs, sriskms = upstream.load_data_for_quarter(2020, 2)
            finally:
                os.chdir(cwd)
        mine = hft_data.load_file(ROOT, "2020Q2")
        self.assertTrue(torch.equal(mine["features"], features))
        self.assertTrue(torch.equal(mine["edge_index"], edge_index.t().contiguous()))
        lab = hft_data.load_labels(ROOT, "2020Q3")          # upstream's Target for 2020Q2 is file 2020Q3
        self.assertTrue(torch.equal(lab["labels"], labels))
        self.assertTrue(torch.equal(lab["mask"], sriskms))
        self.assertTrue(torch.allclose(lab["sriskr"], sriskrs, equal_nan=True))
        self.assertTrue(torch.allclose(lab["sriskv"], sriskvs, equal_nan=True))


class TestLabelsAgainstFrames(unittest.TestCase):
    def test_file_label_is_next_quarter_rating(self):
        import mainline_m1 as m
        frames = m.Frames(ROOT)
        for q in ("2019Q4", "2020Q3", "2022Q2"):        # frames.y(q+1) opens file(q+1): stay <= 2022Q3
            y = hft_data.load_labels(ROOT, q)["labels"].numpy()
            self.assertTrue(np.array_equal(y, frames.y(hft_data.shift(q, 1))), q)


class TestEvalSplit(unittest.TestCase):
    def test_split_equals_make_episode(self):
        for t, seed in (("2021Q3", 43), ("2022Q3", 45)):
            truth, support, query = eval_hft.episode_split(ROOT, t, seed)
            ep = make_episode(ROOT, t, seed, history=0)
            self.assertTrue(np.array_equal(truth, ep["target"]["y"]), t)
            self.assertTrue(np.array_equal(support, ep["support"]), t)
            self.assertTrue(np.array_equal(query, ep["query"]), t)

    def test_split_opens_nothing_after_t_minus_1(self):
        paths = opened_paths(eval_hft.episode_split, ROOT, "2022Q4", 43)
        self.assertTrue(paths)
        self.assertFalse([p for p in paths if "2022Q4" in p or "2023" in p], paths)


class TestContagion(unittest.TestCase):
    def test_seeded_and_shaped(self):
        a, b = contagion_chains(ROOT, "2020Q2", 7), contagion_chains(ROOT, "2020Q2", 7)
        self.assertEqual(tuple(a.shape), (4548, 8, 8, 70))
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(a, contagion_chains(ROOT, "2020Q2", 8)))

    def test_opens_only_its_own_quarter(self):
        paths = opened_paths(contagion_chains, ROOT, "2020Q2", 7)
        self.assertEqual(sorted({Path(p).name for p in paths}), ["2020Q2.csv", "edge_2020Q2.csv"])


def scrambled_copy(tmp: Path, target: str, scramble: str | None) -> Path:
    """A data dir with every file up to file(target-1) (symlinked), where the label and SRISK
    columns of file `scramble` are replaced. No file from `target` on exists in it."""
    root = tmp / "datasets"
    (root / "nodes").mkdir(parents=True)
    (root / "edges").mkdir()
    last = hft_data.shift(target, -1)
    for src in sorted((ROOT / "nodes").glob("*.csv")):
        q = src.stem
        if hft_data.quarter_index(q) > hft_data.quarter_index(last):
            continue
        os.symlink(ROOT / "edges" / f"edge_{q}.csv", root / "edges" / f"edge_{q}.csv")
        if q != scramble:
            os.symlink(src, root / "nodes" / src.name)
            continue
        lines = src.read_text().splitlines()
        rows = [line.split(",") for line in lines[1:]]
        out = [lines[0]]
        for i, f in enumerate(rows):
            # every label moves; SRISK comes from the next bank (same distribution, wrong bank:
            # a constant column would make upstream's standardisation divide by zero)
            f = f[:-3] + [str(int(f[-3]) % 4 + 1)] + rows[(i + 1) % len(rows)][-2:]
            out.append(",".join(f))
        (root / "nodes" / src.name).write_text("\n".join(out) + "\n")
    return root


class TestProtocolCanary(unittest.TestCase):
    """Behavioural isolation: scrambling file(t-1)'s labels and SRISK (= Y_t) must not move one bit
    of the protocol run's output; scrambling file(t-2)'s (the training label) must."""

    def run_small(self, root: Path, out: Path) -> np.ndarray:
        torch.set_num_threads(1)
        train_hft.main(["--data-dir", str(root), "--mode", "protocol", "--target", "2020Q2", "--seed", "1",
                        "--epochs", "2", "--snapshot-every", "1", "--output-dir", str(out), "--small"])
        return np.load(out / "protocol_2020Q2_s1.npz")["logp"]

    def test_hidden_label_cannot_move_the_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            clean = self.run_small(scrambled_copy(tmp / "clean", "2020Q2", None), tmp / "o1")
            hidden = self.run_small(scrambled_copy(tmp / "hidden", "2020Q2", "2020Q1"), tmp / "o2")
            train = self.run_small(scrambled_copy(tmp / "train", "2020Q2", "2019Q4"), tmp / "o3")
        self.assertTrue(np.array_equal(clean, hidden))     # file(t-1) = Y_t: never read
        self.assertFalse(np.array_equal(clean, train))     # file(t-2) = Y_(t-1): the training label

    def test_protocol_run_reads_only_the_training_label(self):
        seen = []
        real = train_hft.load_labels

        def spy(root, q):
            seen.append(q)
            return real(root, q)

        train_hft.load_labels = spy
        try:
            with tempfile.TemporaryDirectory() as tmp:
                rec = train_hft.main(["--data-dir", str(ROOT), "--mode", "protocol", "--target", "2020Q2",
                                      "--seed", "1", "--epochs", "2", "--snapshot-every", "1",
                                      "--output-dir", tmp, "--small"])
                z = np.load(Path(tmp) / "protocol_2020Q2_s1.npz")
                self.assertEqual(z["logp"].shape, (2, 4548, 4))
                self.assertTrue(np.isfinite(z["logp"]).all())
        finally:
            train_hft.load_labels = real
        self.assertEqual(seen, ["2019Q4"])                  # file(t-2) = Y_(t-1); never file(t-1) = Y_t
        self.assertEqual(rec["files"]["test"][-1], "2020Q1")


if __name__ == "__main__":
    unittest.main()
