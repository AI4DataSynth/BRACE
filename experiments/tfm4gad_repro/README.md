# TFM4GAD Reproduction and Spectral Forensics (`experiments/tfm4gad_repro/`)

Scripts reproducing `TFM4GAD` (WWW 2026; upstream repository `https://github.com/Cloudy1225/TFM4GAD`) across `Protocol B` ($n=10$ splits) and `Protocol S` ($n=5$ seeds) and auditing `T-Social` Laplacian spectral-decomposition variants:

- **Initial paper-release commit (`2025-12-05`)**: [`4bb8a5147a8589fe775ea8aa610d0e5a18ab0614`](https://github.com/Cloudy1225/TFM4GAD/commit/4bb8a5147a8589fe775ea8aa610d0e5a18ab0614) (`LimiX/tfm4gad/augment.py#L283-L285` and `TabPFN/tfm4gad/augment.py#L283-L285`), which calls `randomized_svd(L, n_components=k+1, random_state=0)` directly on $L_{\mathrm{sym}}$ (`approx_threshold=100_000`), returning largest singular values ($\sigma \in [1.80, 1.82]$ on `T-Social`, i.e., highest-frequency modes).
- **PR #1 merge commit (`2026-11-12`)**: [`5bb1367f719bf5ff399c7d49908adc7976f7cd12`](https://github.com/Cloudy1225/TFM4GAD/commit/5bb1367f719bf5ff399c7d49908adc7976f7cd12) ([`pull/1`](https://github.com/Cloudy1225/TFM4GAD/pull/1), `LimiX/tfm4gad/augment.py#L285-L295` and `TabPFN/tfm4gad/augment.py#L285-L295`), which runs `eigsh(2 * I - L, k=k+1, which="LA", tol=1e-4, v0=v0)` and slices `[:, 1:k+1]` without deflating the $3{,}437$-dimensional component nullspace ($\lambda = 0$).

## Reproduction Commands

```bash
export BRACE_SHARED_ASSETS=/path/to/shared_assets
export TFM4GAD_WORK_DIR=/path/to/work_tfm4gad
python experiments/tfm4gad_repro/build_aug_B.py --datasets amazon yelp tfinance tsocial
python experiments/tfm4gad_repro/eval_protocol_B.py --datasets amazon yelp tfinance tsocial
python experiments/tfm4gad_repro/build_aug_S.py --datasets amazon yelp tfinance tsocial
python experiments/tfm4gad_repro/eval_protocol_S.py --datasets amazon yelp tfinance tsocial
python experiments/tfm4gad_repro/finalize_and_audit.py
```

## Modules

- `build_aug_B.py` & `build_aug_S.py`: Feature-augmentation builders for `Protocol B` and `Protocol S` (configure paths via `BRACE_SHARED_ASSETS` and `TFM4GAD_WORK_DIR`).
- `eval_protocol_B.py`, `eval_protocol_S.py`, `run_tsocial_sharded.py`: Multi-backbone evaluation runners (`TabPFNv2`, `TabPFN-2.5`, `LimiX-2M`, `LimiX-16M`).
- `finalize_and_audit.py`: Aggregates split/seed results and compares against published Table 2 metrics (`results/tfm4gad_repro/`).
