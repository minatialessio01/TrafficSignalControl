# Experiment scripts

One-off scripts written to produce a specific table, figure, or batch of
test runs for the thesis. They hardcode `/workspace/...` paths and the
original `results/` folder names, and contain fixed model/config lists. They
are kept as a record of what was actually run, not as general-purpose tooling.

For reusable tooling use `scripts/main.py` (via `run.sh` / `run.ps1`), or
`scripts/train.py`, `scripts/test.py`, `scripts/plot_results.py`,
`scripts/compare_models.py`, `scripts/generate_synthetic_data.py`,
`scripts/inspect_replay.py` directly.
