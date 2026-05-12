# CAFE Maneuvers — Autonomous Driving with SMARTS & RLlib

> **CAFE** — *Cut-in And Follow-Ego* maneuver learning in multi-agent traffic simulation.

A reinforcement learning pipeline that trains autonomous driving agents to perform safe lane changes and speed regulation under varying traffic densities using the [SMARTS](https://github.com/huawei-noah/SMARTS) simulator and [Ray RLlib](https://docs.ray.io/en/latest/rllib/index.html).

---

## Authors

| Name | Contribution |
|---|---|
| **Hamza Irshad** | RL training pipeline, RLlib integration |
| **Wassi Haider Kabir** | Environment design, reward shaping |
| **Ashraf Fatima** | Observation space, scenario configurations |

---

## Project Overview

This project implements a **PPO-based multi-agent reinforcement learning** framework for evaluating autonomous vehicle behavior in three traffic conditions:

| Scenario | Description |
|---|---|
| `free` | Low-density traffic — sparse vehicle flow |
| `normal` | Moderate-density traffic — realistic urban flow |
| `congested` | High-density traffic — heavy congestion |

### Key Metrics Logged

- **Reward** — cumulative episode reward
- **FEI** (Fuel Efficiency Indicator) — energy-aware driving quality
- **Speed** — mean ego speed (m/s)
- **Acceleration** — mean ego acceleration
- **Jerk** — mean jerk (ride comfort proxy)
- **Collisions** — total collision count per episode

---

## Architecture

```
cafe-maneuvers/
├── agent.py              # RLlib agent definition (model, spaces, spec)
├── train.py              # Training entrypoint — PPO with custom callbacks
├── run.sh                # Convenience shell script to launch training
├── requirements.txt      # Python dependencies
├── config/
│   ├── __init__.py
│   └── default.py        # CLI argument parser and defaults
├── hiway_env/
│   ├── __init__.py
│   ├── rllib_env.py      # Multi-agent RLlib environment wrapper
│   └── custom_obs.py     # Observation adapter + FEI computation
├── policies/
│   ├── __init__.py
│   ├── keep_lane_agent.py
│   ├── keep_left_with_speed_agent.py
│   ├── non_interactive_agent.py
│   ├── primitive_agents.py
│   └── waypoint_tracking_agent.py
└── sumo/
    ├── free/             # Low-density scenario
    ├── normal/           # Normal-density scenario
    └── congested/        # High-density scenario
```

---

## Observation & Action Spaces

### Observation Space

| Feature | Shape | Description |
|---|---|---|
| `distance_from_center` | (1,) | Lateral deviation from lane center |
| `angle_error` | (1,) | Heading error w.r.t. nearest waypoint |
| `speed` | (1,) | Ego vehicle speed |
| `steering` | (1,) | Ego steering angle |
| `ego_lane_dist` | (3,) | Distance to nearest vehicle in each lane |
| `ego_ttc` | (3,) | Time-to-collision in each lane |

### Action Space

| Dimension | Range | Description |
|---|---|---|
| `target_speed` | `[0, 50]` m/s | Desired speed |
| `lane_change` | `{0, 1, 2}` | Right / Keep / Left |

---

## Installation

### Prerequisites

- Python 3.9+
- SUMO traffic simulator (`sumo-tools`)
- CUDA-capable GPU (recommended for training)

### Setup

```bash
# Clone the repository
git clone https://github.com/hamzahmr10/cafe-maneuvers.git
cd cafe-maneuvers

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## Training

### Using the shell script

```bash
# Train on free-flow traffic
bash run.sh 1

# Train on congested traffic
bash run.sh 2

# Train on normal traffic
bash run.sh 3
```

### Manual launch

```bash
python train.py sumo/free \
    --time-total 7200 \
    --batch-size 2048 \
    --num-agents 2 \
    --checkpoint-freq 20 \
    --log-level INFO
```

### Key Arguments

| Argument | Default | Description |
|---|---|---|
| `--time-total` | `3600` | Training wall-clock time (seconds) |
| `--batch-size` | `1024` | PPO training batch size |
| `--num-agents` | `2` | Number of concurrent agents |
| `--num-workers` | `n_cpus//2 + 1` | RLlib rollout workers |
| `--seed` | `42` | Random seed |
| `--checkpoint-freq` | `20` | Save checkpoint every N iterations |
| `--resume` | `False` | Resume from latest checkpoint |
| `--envision` | `False` | Enable SMARTS Envision visualizer |

---

## Results

Training results (checkpoints, logs, and metrics) are saved to:

```
results/<scenario_name>/
├── logs.csv          # Per-episode metrics
└── checkpoint_N/     # Model checkpoints
```

> *Results will be added upon completion of training runs.*

---

## PPO Hyperparameters

| Parameter | Value |
|---|---|
| Discount factor (γ) | 0.99 |
| Learning rate | 3×10⁻⁴ |
| Framework | PyTorch |
| GPUs | 1 |

---

## License

This project is intended for academic research purposes.

---

## Acknowledgements

Built on top of [SMARTS](https://github.com/huawei-noah/SMARTS) by Huawei Noah's Ark Lab and [Ray RLlib](https://docs.ray.io/en/latest/rllib/index.html) by Anyscale.
