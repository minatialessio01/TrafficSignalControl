# MetaSTGAT-Pro: Multi-Agent Traffic Signal Control

*[Italiano](README.it.md)*

https://github.com/user-attachments/assets/2958974d-a6ba-4bca-8be8-4a4692ad3923

*Max-Pressure (left) and MetaSTGAT-Pro (right) on the same traffic: 3x3 grid, 15 simulated minutes at rush hour. Vehicles turn orange after 2 minutes stopped at the same intersection, red after 5.*

The code of my Master's thesis: an experimental study of multi-agent reinforcement learning for traffic signal control, focused on the trade-off between network efficiency (average travel time), the longest wait of any single vehicle, and generalization to road networks never seen in training. The starting architecture is **MetaSTGAT** ([Wang et al., 2022, Knowledge-Based Systems](https://doi.org/10.1016/j.knosys.2022.109166)), which coordinates the traffic lights of a network through graph attention and is reimplemented here from scratch. The MetaSTGAT-Pro variants add state features and a reward term for worst-case waiting time; the thesis measures their effect with a sweep of that reward weight, an ablation study and a comparison of spatial mechanisms.

The full thesis (in Italian) is not published; it is available on request.

## Results

Simulation results (CityFlow) on seven held-out test configurations: synthetic grid networks whose size, lane length and traffic density were never used in training, each averaged over 5 traffic seeds.

| | Fixed-Time | Max-Pressure | **MetaSTGAT-Pro** |
|---|---:|---:|---:|
| Worst-case wait, any single vehicle | 1311 s | 1637 s | **792 s** |
| Average travel time | | best | +1% vs. Max-Pressure |

With the reference reward weight (alpha = 0.08), the longest wait of any single vehicle is **52% lower** for MetaSTGAT-Pro than for Max-Pressure (Varaiya, 2013, a standard reactive baseline in the literature), and the network-wide average travel time is 1% higher.

Two follow-up studies examine which components this difference depends on:

- **Ablation.** When only the state and reward terms that target worst-case wait are removed, with the rest of the architecture and training unchanged, the worst-case wait is **85%** higher, close to the original paper's configuration.
- **Spatial mechanism.** When graph attention (GAT) is replaced by plain graph convolution (GCN), with the same reward and state, the worst-case wait of the GAT model is **54% lower** than that of the GCN model. A SONAR-style wave-propagation layer (graph Laplacian oscillator) gives results similar to GAT through a different mechanism.

## Limitations

- All networks are synthetic regular grids (4x4 to 6x6) with the same speed limit on every lane (40 km/h). Real networks have irregular layouts and mixed road types.
- The agents read exact vehicle counts and waiting times from the simulator, up to about 144 m from the stop line. Real detectors are noisy and can fail, so this level of observability is not guaranteed outside simulation.
- The comparison covers two non-learned baselines (Fixed-Time, Max-Pressure) and the original MetaSTGAT configuration (`ablation_paper`); other reinforcement-learning controllers, such as CoLight or PressLight, were not re-run.

## Quick start

You need **Git** and **Docker**. CityFlow, the traffic simulator, only builds on Linux, so everything runs in a container:

- Linux / macOS: Docker Engine or Docker Desktop, then use `./run.sh`.
- Windows: Docker Desktop, or Docker Engine inside WSL2, then use `.\run.ps1` from PowerShell (it forwards to WSL when `docker` is not on the Windows PATH).

```bash
git clone --recursive https://github.com/minatialessio01/TrafficSignalControl.git
cd TrafficSignalControl

./run.sh build                           # build the image (once, about 10 minutes)
./run.sh download-models                 # trained weights of the 13 thesis models (about 115 MB)
./run.sh evaluate metastgat_pro --quick  # 7 test networks, a few minutes
./run.sh demo metastgat_pro              # then open http://localhost:8080
```

On Windows replace `./run.sh` with `.\run.ps1` (if PowerShell blocks scripts, use `powershell -ExecutionPolicy Bypass -File .\run.ps1 ...`). The demo simulates the chosen model on a 4x4 grid at rush hour and opens CityFlow's replay viewer in the browser (Space pauses, Up/Down change speed, Left/Right step).

## Commands

| Command | What it does |
|---|---|
| `list` | List model ids and groups |
| `download-models` | Download the trained weights into `models/` |
| `evaluate <models>` | Evaluate on the thesis protocol: 38 episodes (3 training + 7 test networks x 5 traffic seeds). `--quick` runs only the 7 test networks. With more than one model it also draws the comparison plots |
| `train <models>` | Train with the thesis protocol (100 episodes cycling over 3 training variants, final selection on 3 validation variants), then evaluate. `--episodes N` for a shorter run |
| `demo <model>` | Simulate one network and show the replay in the browser. `--config` picks another network, `--port` another port |
| `shell` | Open a bash shell in the container |

`<models>` takes one or more model ids or a group name. Results go to `outputs/<model_id>/` (`test_summaries/` holds one JSON per network, `test_csv/` the per-episode rows), comparison plots to `outputs/plots/`. `evaluate --from-training` evaluates the checkpoints you trained yourself instead of the downloaded weights.

## Models

| model_id | Model in the thesis | Group |
|---|---|---|
| `metastgat_pro` | MetaSTGAT-Pro, alpha = 0.08 (reference model) | study1, study2, study3 |
| `metastgat_pro_alpha0.04`, `metastgat_pro_alpha0.00` | MetaSTGAT-Pro with a lower worst-case weight in the reward | study1 |
| `ablation_paper` | All extensions off: faithful replica of the original paper | study2 |
| `ablation_environment` | Without the MDP changes (reward, visibility, wait feature, action mask) | study2 |
| `ablation_temporal` | Without BPTT + burn-in in the meta-LSTM | study2 |
| `ablation_single_dqn` | Standard DQN instead of Double DQN | study2 |
| `ablation_vanilla_buffer` | Without prioritized replay, Huber loss, gradient clipping, warm-up, cyclic exploration | study2 |
| `metastgat_2l` | MetaSTGAT-Pro with 2 GAT layers | study3 |
| `metastgcn_1l`, `metastgcn_2l` | GAT replaced by graph convolution, 1 or 2 layers | study3 |
| `metastsonar_l2`, `metastsonar_l4` | GAT replaced by a SONAR layer, 2 or 4 recurrences | study3 |
| `fixedtime`, `maxpressure` | Non-learned baselines | all studies, `baselines` |

The group `all` contains every model. The exact flags of every run (preset, alpha, number of layers, seed) are in [scripts/registry.py](scripts/registry.py).

## Reproducibility

- The thesis numbers come from the original training runs; the downloaded weights are those runs' selected networks (optimizer state and replay buffer stripped, so each file is about 9 MB instead of 60 to 130 MB).
- CityFlow is deterministic for a given traffic file, but Python's hash randomization changes the iteration order of vehicle-ID sets, and with it the order of floating-point sums and occasionally a phase choice. The thesis evaluations ran without a fixed hash seed, so re-evaluating a network does not give bit-identical numbers: on a single network the average travel time moves by a few percent between runs (up to about 9% for `metastgat_pro_alpha0.00` on the 4x4 rush-hour network). Over the full 38-episode protocol the differences average out: re-evaluating `metastgat_pro` gives a test-average travel time of 240.7 s (thesis: 241.0 s) and a worst-case wait of 780 s (thesis: 792 s). The Docker image sets `PYTHONHASHSEED=0`, so repeated runs on it are bit-identical.
- Training uses CPU PyTorch: the original `metastgat_pro` run (100 episodes plus final selection) took about 2 hours.

## Repository layout

- **`src/environment/`**: CityFlow wrapper that turns a multi-intersection network into a Dec-POMDP: per-intersection state, action and reward, the anti-starvation action mask, and the worst-case-wait metric.
- **`src/models/`**: MetaSTGAT and the two variants of the spatial study, MetaSTGNN (graph convolution) and MetaSTSONAR (wave propagation), plus the meta-learning modules that generate per-intersection weights.
- **`src/agents/`**: the DQN agent (Double DQN, prioritized replay, Huber loss, BPTT) and the Fixed-Time and Max-Pressure baselines.
- **`scripts/`**: `main.py` (the entry point behind `run.sh`), `registry.py` (the thesis models), `train.py` and `test.py` (usable directly for custom runs), plots, and synthetic network generation. `scripts/experiments/` holds one-off scripts that produced specific thesis tables and figures.
- **`configs/`, `data/`**: CityFlow configurations, road networks and traffic flows of every training, validation and test scenario.
- **`descrizioni/`**: in-depth documentation, one file per topic (Italian):

  | File | Covers |
  |---|---|
  | [descrizione_src.md](descrizioni/descrizione_src.md) | Source code: MDP environment, MetaSTGAT architecture and submodules, agents, replay buffer, logger |
  | [descrizione_environment.md](descrizioni/descrizione_environment.md) | The simulation environment: CityFlow, green/yellow/all-red phases, the MDP, environment-side ablation |
  | [descrizione_stato_meta_reward.md](descrizioni/descrizione_stato_meta_reward.md) | State, meta-learner (SMK/TMK) and reward of the Pro model |
  | [descrizione_metriche.md](descrizioni/descrizione_metriche.md) | Every evaluation metric: travel time, trip completion, phase usage, travel-time tail, max wait per direction |
  | [descrizione_scripts.md](descrizioni/descrizione_scripts.md) | The scripts in `scripts/` and their options |
  | [descrizione_configurazioni.md](descrizioni/descrizione_configurazioni.md) | Datasets and configurations: road networks, traffic flows, calibrated densities, multi-seed variants |
  | [descrizione_modelli.md](descrizioni/descrizione_modelli.md) | Model catalog and a line-by-line code-vs-paper comparison |
  | [descrizione_gcn_sonar.md](descrizioni/descrizione_gcn_sonar.md) | The spatial-mechanism study (GAT vs. GCN vs. SONAR): design decisions |
  | [descrizione_letteratura_correlata.md](descrizioni/descrizione_letteratura_correlata.md) | Related work (PressLight, MPLight, CoLight, AttendLight, MaCAR) |

CityFlow is a git submodule pinned to the upstream [cityflow-project/CityFlow](https://github.com/cityflow-project/CityFlow); the engine is unmodified. Only the replay viewer is patched, see [tools/cityflow-viewer-patch](tools/cityflow-viewer-patch/README.md).

## Without the launcher

`run.sh` is a thin wrapper around `docker run`. The equivalent manual command, from the repository root:

```bash
docker build -t traffic-signal-control .
docker run --rm -it -v "$PWD":/workspace -w /workspace traffic-signal-control \
    python scripts/main.py evaluate metastgat_pro --quick
```

Inside the container you can also call `scripts/train.py` and `scripts/test.py` directly; `python scripts/train.py --help` lists every option, including the individual `--no-*` ablation flags.

## Reference

```bibtex
@article{wang2022metastgat,
  title={Meta-learning based spatial-temporal graph attention network for traffic signal control},
  author={Wang, Min and Wu, Libing and Li, Man and Wu, Dan and Shi, Xiaochuan and Ma, Chao},
  journal={Knowledge-Based Systems},
  volume={250},
  pages={109166},
  year={2022},
  publisher={Elsevier}
}
```

## License

MIT (see [LICENSE](LICENSE)) for this project's code. CityFlow is included as a submodule under its own license.
