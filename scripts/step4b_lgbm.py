"""Baseline completion part B: history-trained LightGBM, tuned by a fixed random search, without (family "plain")
and with (family "nfa") neighbour feature aggregation. Development years 2019-2022 only.

  PYTHONPATH=<staging>/site_lgbm .venv/bin/python scripts/step4b_lgbm.py --mode search --family plain \\
      --year 2019 --configs 0-24 --data-dir upstream/interbank/datasets \\
      --part-a runs/step4a_<ts>/out --output-dir runs/step4b_<ts>
  ... --mode final --selected <selected.json>          (written by reports/analyze_step4b.py select)

Per configuration and HGB seed rs (0, 1, 2; LightGBM's seed): one early-stopping fit on the window without its last
quarter (validation = the last quarter, balanced multi-logloss, patience 100, at most 5000 rounds) and a refit on the
whole window with the best round count; the default configuration trains 100 rounds on its window, no early
stopping. The model predicts every bank of the year's four target quarters; per episode (quarter, rs, support seed)
the arms are the query argmax and MAP-EM(c), and R2 on [log p, onehot Y_(t-1)] fitted on the support with argmax and
MAP-EM(c), c in {0, 10, 30, 100, 300, 1000}. search runs HGB seed 0 only (48 episodes a configuration) and keeps
only every arm's (Macro-F1, accuracy) per episode, in a JSON-lines log; final refits the selected configurations
with seeds 0, 1 and 2 (144 episodes) and saves the posteriors and every arm's query predictions;
reports/analyze_step4b.py requires every seed-0 score to equal the search log's. The canary (final mode, every
refitted configuration, seed 0): refitted on step4b_common.PoisonedData (every feature row, label and edge target
from the evaluation year on permuted), its round count and its posteriors on the true inputs must equal the real
fit's, bit for bit. Query labels reach nothing but the scoring.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step4b_common as C  # noqa: E402

FAMILIES = ("plain", "nfa")
THREADS = 4
SEARCH_SEEDS = (0,)


class Features:
    """Inputs of a history-trained model for target quarter q: P's inputs (variant), plus NFA of file(q-1)."""

    def __init__(self, m, frames, data_dir: Path, nfa: bool):
        self.m, self.frames, self.data_dir, self.nfa = m, frames, data_dir, nfa
        self.edges = getattr(frames, "edges", None)          # PoisonedData supplies its own edge lists
        self._nfa: dict[str, np.ndarray] = {}
        self._p: dict[tuple, np.ndarray] = {}

    def __call__(self, q: str, variant: str) -> np.ndarray:
        key = (q, variant)
        if key not in self._p:
            x = self.m.p_inputs(self.frames, q, variant)
            if self.nfa:
                s = self.m.previous_quarter(q)
                if s not in self._nfa:
                    self._nfa[s] = C.nfa_features(self.frames, self.data_dir, s,
                                                  None if self.edges is None else self.edges(s))
                x = np.hstack([x, self._nfa[s]])
            self._p[key] = x
        return self._p[key]


def lgb_params(cfg: dict, seed: int) -> dict:
    return {"objective": "multiclass", "num_class": 4, "learning_rate": cfg["learning_rate"],
            "num_leaves": cfg["num_leaves"], "min_data_in_leaf": cfg["min_child_samples"],
            "feature_fraction": cfg["feature_fraction"], "bagging_fraction": cfg["bagging_fraction"],
            "bagging_freq": 1 if cfg["bagging_fraction"] < 1.0 else 0, "lambda_l1": cfg["lambda_l1"],
            "lambda_l2": cfg["lambda_l2"], "extra_trees": cfg["extra_trees"], "num_threads": THREADS,
            "deterministic": True, "force_row_wise": True, "seed": seed, "verbose": -1}


def fit(lgb, cfg: dict, feats: Features, frames, year: int, seed: int):
    """The fitted booster on the configuration's window, and its round count."""
    quarters = C.window_quarters(year, cfg["window"])
    xs = [feats(q, cfg["variant"]) for q in quarters]
    x = np.vstack(xs)
    y = np.concatenate([frames.y(q) for q in quarters])
    age = np.concatenate([np.full(len(xq), len(quarters) - 1 - k) for k, xq in enumerate(xs)])
    params = lgb_params(cfg, seed)
    if cfg["index"] == "default":
        rounds = cfg["rounds"]
    else:
        va = age == 0
        tr = ~va
        dtr = lgb.Dataset(x[tr], y[tr], weight=C.sample_weights(y[tr], age[tr], cfg["decay"]), free_raw_data=True)
        dva = lgb.Dataset(x[va], y[va], weight=C.sample_weights(y[va], age[va], 1.0), reference=dtr)
        probe = lgb.train(params, dtr, num_boost_round=C.MAX_ROUNDS, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(C.PATIENCE, verbose=False)])
        rounds = max(int(probe.best_iteration), 1)
    full = lgb.Dataset(x, y, weight=C.sample_weights(y, age, cfg["decay"]), free_raw_data=True)
    return lgb.train(params, full, num_boost_round=rounds), rounds, quarters


def configs_for(spec: str) -> list[dict]:
    configs = C.sample_configs()
    if spec == "default":
        return [dict(C.DEFAULT_CONFIG)]
    lo, hi = (int(v) for v in spec.split("-"))
    return [configs[j] for j in range(lo, hi + 1)]


def run_year(args, lgb, m, v1, v3, cfgs: list[dict], keep: bool, seeds: tuple[int, ...]) -> tuple[list[dict],
                                                                                                   dict, dict]:
    frames = m.Frames(args.data_dir)
    feats = Features(m, frames, args.data_dir, args.family == "nfa")
    with np.load(args.part_a / f"step4a_{args.year}_arrays.npz") as z:
        part_a = {k: z[k] for k in z.files if k.startswith(("support__", "query__"))}
    quarters = m.quarters_of(args.year)
    episodes = {(t, s): C.episode(m, args.data_dir, frames, t, s, part_a) for t in quarters for s in m.SUPPORT_SEEDS}
    lines, arrays, canaries = [], {}, {}
    poisoned = C.PoisonedData(frames, args.data_dir, args.year) if keep else None
    for cfg in cfgs:
        for rs in seeds:
            started = time.monotonic()
            booster, rounds, window = fit(lgb, cfg, feats, frames, args.year, rs)
            fit_seconds = round(time.monotonic() - started, 1)
            if keep and rs == 0:
                fake, fake_rounds, _ = fit(lgb, cfg, Features(m, poisoned, args.data_dir, args.family == "nfa"),
                                           poisoned, args.year, 0)
                same = fake_rounds == rounds and all(
                    np.array_equal(fake.predict(feats(t, cfg["variant"])), booster.predict(feats(t, cfg["variant"])))
                    for t in quarters)
                if not same:
                    raise RuntimeError(f"canary: configuration {cfg['index']} read something from {args.year}")
                canaries[str(cfg["index"])] = {"identical": True, "rounds": rounds}
            for t in quarters:
                post_all = booster.predict(feats(t, cfg["variant"]))
                prev = frames.y(m.previous_quarter(t))
                if keep:
                    arrays[f"post__{cfg['index']}__{t}__{rs}"] = post_all
                for s in m.SUPPORT_SEEDS:
                    support, query = episodes[(t, s)]
                    visible = C.visible_labels(frames, t, query)
                    preds, r2 = C.decision_arms(v1, v3, "G", post_all, prev, visible, support, query, with_r2=True)
                    truth = frames.y(t)[query]
                    if keep:
                        arrays[f"r2post__{cfg['index']}__{t}__{rs}__{s}"] = r2
                    scores = {a: list(C.score(m, p, truth)) for a, p in preds.items()}
                    lines.append({"family": args.family, "config": cfg["index"], "year": args.year, "quarter": t,
                                  "model_seed": rs, "support_seed": s, "rounds": rounds, "window": window,
                                  "fit_seconds": fit_seconds, "scores": scores})
                    if keep:
                        for a, p in preds.items():
                            arrays[f"pred__{cfg['index']}__{a}__{t}__{rs}__{s}"] = p.astype(np.int8)
            print(json.dumps({"family": args.family, "year": args.year, "config": cfg["index"], "model_seed": rs,
                              "rounds": rounds, "fit_seconds": fit_seconds}), flush=True)
    for (t, s), (support, query) in episodes.items():
        arrays[f"support__{t}__{s}"], arrays[f"query__{t}__{s}"] = support, query
    return lines, arrays, canaries


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("search", "final"), required=True)
    p.add_argument("--family", choices=FAMILIES, required=True)
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--configs", help="search: 'lo-hi' (indices of the sampled list) or 'default'")
    p.add_argument("--selected", type=Path, help="final: the selection (reports/analyze_step4b.py select)")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--part-a", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--registration", type=Path, required=True, help="the rule file (its sha256 is recorded)")
    args = p.parse_args(argv)
    C.F.check_year(args.year)
    for var in C.F.THREAD_VARIABLES:
        if os.environ.get(var) != str(THREADS):
            raise SystemExit(f"{var} must be {THREADS}")
    import lightgbm as lgb
    m, _, v1, v3 = C.frozen()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    data_before = C.F.data_files(args.data_dir, args.year)
    if args.mode == "search":
        cfgs = configs_for(args.configs)
        stem = args.output_dir / f"search_{args.family}_{args.year}_{args.configs}"
    else:
        sel = json.loads(args.selected.read_text(encoding="utf-8"))
        indices = sorted(set(sel["families"][args.family]["configs"]), key=str)
        all_cfgs = C.sample_configs()
        cfgs = [dict(C.DEFAULT_CONFIG) if j == "default" else all_cfgs[int(j)] for j in indices]
        stem = args.output_dir / f"final_{args.family}_{args.year}"
    if Path(f"{stem}.jsonl").exists() or Path(f"{stem}.json").exists():
        raise SystemExit(f"{stem}: exists; a run never overwrites a record")
    seeds = SEARCH_SEEDS if args.mode == "search" else tuple(m.MODEL_SEEDS)
    lines, arrays, canaries = run_year(args, lgb, m, v1, v3, cfgs, keep=args.mode == "final", seeds=seeds)
    record = {"mode": args.mode, "family": args.family, "year": args.year, "configs": cfgs, "model_seeds": seeds,
              "registration_sha256": C.sha256_file(args.registration),
              "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "common_sha256": C.sha256_file(Path(C.__file__)), "lightgbm": lgb.__version__,
              "sampler": {"seed": C.SAMPLER_SEED, "n": C.N_CONFIGS}, "started_at_utc": started_at,
              "environment": C.F.environment()}
    if args.mode == "final":
        record["canary"] = canaries
        if set(canaries) != {str(c["index"]) for c in cfgs}:
            raise RuntimeError("a refitted configuration has no canary")
        np.savez_compressed(f"{stem}_arrays.npz", **arrays)
        record["arrays_sha256"] = C.sha256_file(Path(f"{stem}_arrays.npz"))
    record["data"] = C.F.data_files(args.data_dir, args.year)
    if record["data"] != data_before:
        raise RuntimeError("a data file changed while the run was going")
    Path(f"{stem}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8", newline="\n")
    record["scores_sha256"] = C.sha256_file(Path(f"{stem}.jsonl"))
    Path(f"{stem}.json").write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({"written": str(stem), "lines": len(lines)}), flush=True)


if __name__ == "__main__":
    main()
