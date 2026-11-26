"""fdic_eval, shared pieces: the development code on sys.path (no bytecode is written anywhere), hashing, the run
map, the per-year record + arrays files, the scorers, and the recorder that reads a development decoder's
predictions without changing its code.

Nothing here writes a file. Every path in a run map is absolute or relative to ROOT (the repository root).
"""
from __future__ import annotations

import os
import sys

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"     # the development modules' __pycache__ stays untouched (children too)
sys.dont_write_bytecode = True

import contextlib  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# the development scripts' own order (analyze_brace_frozen_dev.py): reports, reports/migration, scripts, each at the front
for _sub in ("reports/baseline_completion", "reports", "reports/migration", "scripts"):
    _p = str(ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import analyze_step4a as A  # noqa: E402, F401
import analyze_step4b as B  # noqa: E402, F401
import analyze_step4c as S  # noqa: E402, F401
import analyze_v7 as AV  # noqa: E402, F401
import analyze_v8 as A8  # noqa: E402, F401
import bootstrap_strength as BS  # noqa: E402, F401
import build_strength_report as bsr  # noqa: E402, F401
import complete_partA_graph_nets as CPG  # noqa: E402, F401
import explore_x13_hs_uniform as X13  # noqa: E402, F401
import explore_x14_stack_hs as X14  # noqa: E402, F401
import explore_x15_decoders as X15  # noqa: E402, F401
import explore_x17_loyo as X17  # noqa: E402, F401
import explore_x18_lastq_weights as X18  # noqa: E402, F401
import explore_x23_stack_hssl as X23  # noqa: E402, F401
import mixture_weights as MW  # noqa: E402, F401

YEARS_ALLOWED = (2019, 2020, 2021, 2022, 2023)
"""The original panel's years: 2019-2022 (development) and the held-out year 2023."""
SEALED_FROM = "2024Q1"
LAST_FEATURE_FILE = "2023Q3"
"""No node file after 2023Q3 is read (file 2023Q3's rank_next_quarter is Y_2023Q4, the last target)."""
QUARTERS = (1, 2, 3, 4)
MODEL_SEEDS = (0, 1, 2)
SUPPORT_SEEDS = (43, 44, 45)
C_ORDER = A.C_ORDER
C_NAMES = tuple(A.c_name(c) for c in C_ORDER)

# the development code's constants this package relies on (a changed file would make them differ)
assert X15.C_REFS == (10.0, 30.0) and X13.C_REFS == (10.0, 30.0)
assert C_NAMES == ("0", "10", "30", "100", "300", "1000", "inf")
assert S.READING_CS == ("inf", "100", "*", "bal") and tuple(S.STRUCTURES) == ("hs1", "hs2")


class CodeFault(RuntimeError):
    """A guard of this package that no input can trip has failed: a fault of the code, never the failure of an input
    (arms_families' probe re-raises it instead of recording it)."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def quarters_of(year: int) -> list[str]:
    return [f"{year}Q{q}" for q in QUARTERS]


def previous(t: str) -> str:
    return A8.previous_quarter(t)


def ep_key(t: str, rs: int, s: int) -> str:
    return f"{t}__{rs}__{s}"


def episodes_of(years) -> list[tuple[str, int, int]]:
    """Every episode in the development comparison dict's order: quarter, then support seed, then model seed."""
    return [(t, rs, s) for y in years for t in quarters_of(y) for s in SUPPORT_SEEDS for rs in MODEL_SEEDS]


def check_quarter(t: str) -> None:
    if t >= SEALED_FROM:
        raise SystemExit(f"{t}: quarters from {SEALED_FROM} on are not read")


# ------------------------------------------------------------------------------------------------ scorers
def score(pred: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    """build_strength_report.macro_f1 (explicit left-to-right sum, as Python 3.11's sum() gave) and
    analyze_step4a.accuracy: every arm but O."""
    p = np.asarray(pred).astype(np.int64)
    return bsr.macro_f1(p, truth), A.accuracy(p, truth)


def score_o(pred: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    """O's own scorer (scripts/run_o_fill.py: sklearn f1_score(average='macro', labels 0-3, zero_division 0) and
    accuracy_score), which wrote the Macro-F1 the development comparison holds for O."""
    from sklearn.metrics import accuracy_score, f1_score
    p = np.asarray(pred).astype(np.int64)
    return (float(f1_score(truth, p, average="macro", labels=[0, 1, 2, 3], zero_division=0)),
            float(accuracy_score(truth, p)))


def pred_sha256(pred: np.ndarray) -> str:
    """mainline_m1.score's prediction hash (int64, C order)."""
    return hashlib.sha256(np.ascontiguousarray(pred, dtype=np.int64).tobytes()).hexdigest()


def check_pred(pred: np.ndarray, n: int, where: str) -> np.ndarray:
    pred = np.asarray(pred)
    if pred.shape != (n,) or pred.dtype.kind not in "iu":
        raise SystemExit(f"{where}: prediction shape {pred.shape} / dtype {pred.dtype}, expected ({n},) integers")
    if pred.min() < 0 or pred.max() > 3:
        raise SystemExit(f"{where}: a prediction outside the classes 0-3")
    return pred.astype(np.int8)


# ------------------------------------------------------------------------------------------------ recorder
class _Recorder:
    """Stands in for build_strength_report inside one development module while one of its functions runs: every
    prediction the function scores is recorded (a copy) and scored by the real macro_f1."""

    def __init__(self, real):
        self._real = real
        self.preds: list[np.ndarray] = []

    def macro_f1(self, pred, truth, k: int = 4):
        self.preds.append(np.array(pred, copy=True))
        return self._real.macro_f1(pred, truth, k)

    def __getattr__(self, name):
        return getattr(self._real, name)


@contextlib.contextmanager
def patched(module, name: str, value):
    """Set `module.name` to `value` for the duration of a call (a module constant such as YEARS; the file is not
    touched)."""
    old = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, old)


@contextlib.contextmanager
def recording(module):
    """Swap `module.bsr` for a recorder for the duration (the module's code is not touched; its scorer is)."""
    if module.bsr is not bsr:
        raise CodeFault(f"{module.__name__}.bsr is not build_strength_report (recorders nested?)")
    rec = _Recorder(bsr)
    module.bsr = rec
    try:
        yield rec
    finally:
        module.bsr = bsr


def decoders(cal: np.ndarray, truth: np.ndarray, label: str, key: tuple) -> dict[str, tuple]:
    """explore_x15_decoders.decoders itself, its scorer recorded: {arm: (pred, mf1, acc)} of its four arms. The
    function scores Dadapt10, Wopt10, Dadapt30, Wopt30 in that order (for c_ref in C_REFS: Dadapt, then Wopt); each
    recorded prediction is re-scored and must give the value the function stored."""
    arms: dict = {}
    with recording(X15) as rec:
        X15.decoders(cal, truth, label, key, arms)
    names = [f"{label}+{d}{A.c_name(c)}" for c in X15.C_REFS for d in ("Dadapt", "Wopt")]
    return _collect(rec.preds, names, arms, truth, key, "X15.decoders")


def decode_uniform(post: np.ndarray, truth: np.ndarray, label: str, key: tuple) -> dict[str, tuple]:
    """explore_x13_hs_uniform.decode_uniform itself, its scorer recorded: U<c> for c in C_ORDER, then Uadapt10,
    Uadapt30 (the order it scores them)."""
    arms: dict = {}
    with recording(X13) as rec:
        X13.decode_uniform(post, truth, label, key, arms)
    names = [f"{label}+U{c}" for c in C_NAMES] + [f"{label}+Uadapt{A.c_name(c)}" for c in X13.C_REFS]
    return _collect(rec.preds, names, arms, truth, key, "X13.decode_uniform")


def _collect(preds: list, names: list[str], arms: dict, truth: np.ndarray, key: tuple, what: str) -> dict:
    if len(preds) != len(names) or set(arms) != set(names):
        raise CodeFault(f"{what}: {len(preds)} scored predictions for {sorted(arms)}, expected {names}")
    out = {}
    for name, pred in zip(names, preds):
        mf1, acc = arms[name][key]
        if score(pred, truth) != (mf1, acc):
            raise CodeFault(f"{what} {name} {key}: the recorded prediction does not score to the stored value")
        out[name] = (pred.astype(np.int8), mf1, acc)
    return out


# ------------------------------------------------------------------------------------------------ run map
def resolve(path: str | os.PathLike) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


RUNMAP_KEYS = {
    "": ({"panel", "years", "files", "b_plus", "part_b", "part_c", "v8_matched", "components", "nodes", "ids", "brace"},
         {"graph_free_only", "d_star_mode", "fold_checks", "a1g", "v4", "report_arms", "declared_missing",
          "comment"}),
    "b_plus": ({"nongraph"}, {"tgar", "gnn", "hft", "o_fill"}),
    "part_b": ({"selected"}, {"registration", "registration_sha256", "selected_sha256"}),
    "part_c": (set(), {"registration", "registration_sha256", "data_audit", "audit_quarters"}),
    "v8_matched": ({"file"}, set()),
    "a1g": ({"dir", "stem"}, {"tgar_export"}),
    "nodes": ({"dir", "pattern", "recorded"}, set()),
    "ids": (set(), {"npz", "key", "node_file"}),
    "brace": ({"mode"}, {"weights", "dir", "stem", "cpu_file", "tab_file", "expect", "manifest", "manifest_sha256"}),
    "v4": ({"file", "arm"}, {"graph"}),
}
"""Required and optional keys of the run map and its sections (a misspelt key must not skip a check silently)."""
FILE_KEYS = ({"dir", "stem"}, {"expect", "links", "record"})
COMPONENT_NAMES = {"SLPT0", "M2_0", "TR2", "SLPTr", "M2r", "TabPFN-lag", "TabPFN-sl", "TabPFN-hs1", "TabPFN-hs2",
                   "TabPFN-hssl", "Gplain", "P0_all", "Prec_all"}


def _check_keys(where: str, obj: dict, required: set, optional: set) -> None:
    if not isinstance(obj, dict):
        raise SystemExit(f"run map {where}: not an object")
    missing, unknown = required - set(obj), set(obj) - required - optional
    if missing or unknown:
        raise SystemExit(f"run map {where}: missing keys {sorted(missing)}, unknown keys {sorted(unknown)}")


def check_runmap_schema(rm: dict) -> None:
    for section, (required, optional) in RUNMAP_KEYS.items():
        if section == "":
            _check_keys("(top level)", rm, required, optional)
        elif section in rm:
            _check_keys(section, rm[section], required, optional)
    if "part_a" not in rm["files"]:
        raise SystemExit("run map files: part_a is required")
    for name, spec in rm["files"].items():
        _check_keys(f"files.{name}", spec, *FILE_KEYS)
        for other in spec.get("links", {}).values():
            if other not in rm["files"]:
                raise SystemExit(f"run map files.{name}: links to {other!r}, not a file of the run map")
    if set(rm["components"]) != COMPONENT_NAMES:
        raise SystemExit(f"run map components: {sorted(set(rm['components']) ^ COMPONENT_NAMES)} differ")
    if not rm.get("graph_free_only") and "a1g" not in rm:
        raise SystemExit("run map: a1g is required unless graph_free_only")
    files = set(rm["files"])
    refs = [("fold_checks", n) for n in rm.get("fold_checks", [])]
    refs += [("b_plus.nongraph", rm["b_plus"]["nongraph"]["file"]), ("v8_matched", rm["v8_matched"]["file"]),
             ("nodes.recorded", rm["nodes"]["recorded"]["file"])]
    for comp, spec in rm["components"].items():
        if "file" in spec:
            refs.append((f"components.{comp}", spec["file"]))
        for side in ("q", "o"):
            if side in spec:
                refs.append((f"components.{comp}.{side}", spec[side].get("refit_local", spec[side])["file"]))
    for name, spec in {"v4": rm.get("v4") or {}, **rm.get("report_arms", {})}.items():
        if "file" in spec:
            refs.append((name, spec["file"]))
    bad = [(where, f) for where, f in refs if f not in files]
    if bad:
        raise SystemExit(f"run map: references to files it does not name: {bad}")
    brace = rm["brace"]
    if brace["mode"] == "run":
        if not {"dir", "cpu_file", "tab_file", "manifest", "manifest_sha256"} <= set(brace) or \
                not {brace["cpu_file"], brace["tab_file"]} <= set(rm["files"]):
            raise SystemExit("run map brace mode run: dir, manifest (the frozen package's MANIFEST.sha256) with its "
                             "manifest_sha256, and cpu_file / tab_file naming files of the run map")
    elif brace["mode"] == "stand_in":
        if brace.get("weights") not in ("certified", "em"):
            raise SystemExit("run map brace mode stand_in: weights certified or em")
    else:
        raise SystemExit(f"run map brace mode {brace['mode']!r}")


def load_runmap(path: Path) -> dict:
    rm = json.loads(Path(path).read_text(encoding="utf-8"))
    check_runmap_schema(rm)
    bad = [y for y in rm["years"] if y not in YEARS_ALLOWED]
    if bad or list(rm["years"]) != sorted(set(rm["years"])):
        raise SystemExit(f"run map years {rm['years']}: only increasing years of {YEARS_ALLOWED}")
    placeholders = [s for s in _strings(rm) if "<" in s and ">" in s]
    if placeholders:
        raise SystemExit(f"run map {path} still holds placeholders: {placeholders[:5]}")
    rm["_path"], rm["_sha256"] = str(Path(path).resolve()), sha256_file(path)
    return rm


def _strings(obj) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for k, v in obj.items() if not str(k).startswith("_") for s in _strings(v)]
    if isinstance(obj, list):
        return [s for v in obj for s in _strings(v)]
    return []


class Inputs:
    """Every file read, hashed once; the key is the path relative to ROOT when it lies inside."""

    def __init__(self):
        self.sha: dict[str, str] = {}

    @staticmethod
    def name(path: Path) -> str:
        p = Path(path).resolve()
        try:
            return p.relative_to(ROOT).as_posix()
        except ValueError:
            return p.as_posix()

    def sha256(self, path: Path) -> str:
        key = self.name(path)
        if key not in self.sha:
            self.sha[key] = sha256_file(path)
        return self.sha[key]

    def read_json(self, path: Path):
        self.sha256(path)
        return json.loads(Path(path).read_text(encoding="utf-8"))


def dotted(rec: dict, path: str):
    """rec["a"]["b"] for "a.b" (None where a level is missing)."""
    out = rec
    for part in path.split("."):
        if not isinstance(out, dict) or part not in out:
            return None
        out = out[part]
    return out


class YearFile:
    """One source of one year: <dir>/<stem>.json (the record) and <dir>/<stem>_arrays.npz, the arrays checked
    against the record's arrays_sha256; `expect` fields of the run map (dotted paths allowed) must equal the record's.
    Indexing (yf[key]) reads an array, so a YearFile stands in for the development code's np.load of part A."""

    def __init__(self, name: str, spec: dict, year: int, inputs: Inputs):
        self.name, self.year, self.spec = name, year, spec
        d = resolve(spec["dir"])
        stem = spec["stem"].format(y=year)
        self.npz_path = d / f"{stem}_arrays.npz"
        self.sha = inputs.sha256(self.npz_path)
        self.rec = None
        if spec.get("record", True):
            self.rec_path = d / f"{stem}.json"
            self.rec = inputs.read_json(self.rec_path)
            if self.rec.get("arrays_sha256") != self.sha:
                raise SystemExit(f"{name} {year}: {self.npz_path.name} is not the arrays its record names")
            if "year" in self.rec and int(self.rec["year"]) != year:
                raise SystemExit(f"{name} {year}: the record is for {self.rec['year']}")
            for k, v in spec.get("expect", {}).items():
                if dotted(self.rec, k) != v:
                    raise SystemExit(f"{name} {year}: record field {k} = {dotted(self.rec, k)!r}, expected {v!r}")
        self._z = np.load(self.npz_path)
        self.files = set(self._z.files)
        self._cache: dict = {}

    def __getitem__(self, key: str) -> np.ndarray:
        return self.get(key)

    def get(self, key: str, cache: bool = False) -> np.ndarray:
        if key not in self.files:
            raise SystemExit(f"{self.name} {self.year}: no array {key} in {self.npz_path.name}")
        if cache:
            if key not in self._cache:
                self._cache[key] = self._z[key]
            return self._cache[key]
        return self._z[key]

    def has(self, key: str) -> bool:
        return key in self.files

    def cells(self) -> dict[tuple, dict]:
        """The record's cells by (quarter, model seed, support seed) (each once)."""
        out = {}
        for c in (self.rec or {}).get("cells", []):
            k = (c["quarter"], int(c["model_seed"]), int(c["support_seed"]))
            if k in out:
                raise SystemExit(f"{self.name} {self.year}: cell {k} twice")
            out[k] = c
        return out

    def close(self) -> None:
        self._z.close()


def load_ids(spec: dict, inputs: Inputs) -> np.ndarray:
    """The panel's bank order: {"npz": <file>, "key": "ids"} (the TGAR export's, as the development scripts took it;
    arms_families.run_year requires it to be the export part A read) or {"node_file": <nodes/2016Q2.csv>}
    (mainline_m1.Frames: the index column of 2016Q2's node file, in file order; only that column is read)."""
    if "npz" in spec:
        path = resolve(spec["npz"])
        inputs.sha256(path)
        with np.load(path) as z:
            ids = z[spec.get("key", "ids")].astype(np.int64)
    elif "node_file" in spec:
        import re

        import pandas as pd
        path = resolve(spec["node_file"])
        quarter = re.search(r"(\d{4}Q[1-4])", path.name)
        if quarter is None or quarter.group(1) > LAST_FEATURE_FILE:
            raise SystemExit(f"{path}: not a node file of a quarter up to {LAST_FEATURE_FILE}")
        inputs.sha256(path)
        ids = pd.read_csv(path, usecols=["index"])["index"].to_numpy().astype(np.int64)
    else:
        raise SystemExit(f"ids: {spec} names neither an npz nor a node file")
    if len(np.unique(ids)) != len(ids):
        raise SystemExit("ids: a bank appears twice")
    return ids


_FIRST_SEEN: dict[str, str] = {}
"""Each module file's sha256 when this process first hashed it (the entry points hash at start)."""


def module_hashes() -> dict[str, str]:
    """sha256 of every imported module file under ROOT (the development code and this package). A file must still
    hash as it did when this process first hashed it: the code recorded is the code that ran (every entry point
    calls this first, right after its imports)."""
    out = {}
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if not f:
            continue
        p = Path(f).resolve()
        try:
            rel = p.relative_to(ROOT).as_posix()
        except ValueError:
            continue
        if p.suffix == ".py":
            h = sha256_file(p)
            if _FIRST_SEEN.setdefault(rel, h) != h:
                raise SystemExit(f"{rel} changed on disk while this process ran: its record would name other code")
            out[rel] = h
    return dict(sorted(out.items()))


def environment() -> dict:
    """What a bitwise recomputation depends on (the local refits: LR, BCTS, MAP-EM): the machine, the libraries, the
    thread settings. arms.py's merge requires every year worker's to equal its own."""
    import platform

    import scipy
    import sklearn
    return {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "sklearn": sklearn.__version__, "platform": platform.platform(), "machine": platform.node(),
            "processor": platform.processor(),
            "threads": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}
