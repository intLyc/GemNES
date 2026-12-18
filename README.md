# Consensus Accelerates Evolution: Black-Box Many-Task Optimization via Information-Geometric Consensus

This repository contains the official implementation of **GemNES**. Our paper was accepted at the **International Conference on Learning Representations (ICLR 2027)**.

[OpenReview](https://openreview.net/forum?id=aMg25b6WKq) · [PDF](https://openreview.net/pdf?id=aMg25b6WKq) · [BibTeX](#citation)

## Rendered Policies

[Open the rendered-policy gallery](./RENDERED_POLICIES.html). For the best compatibility, download the repository and open `RENDERED_POLICIES.html` locally with **Google Chrome**. Keep the HTML file beside the `Rendered/` directory. An internet connection is required to load the Brax viewer dependencies.

The gallery includes policies produced by GemNES, comparison algorithms, and ablation variants. Missing results are shown as empty entries.

## Overview

GemNES is an online meta-black-box optimizer for many-task optimization. It combines global consensus for adapting task-level controls with local consensus for aggregating aligned evolution-strategy gradients. It requires neither objective gradients nor offline meta-training.

For more than 100 tasks, GemNES partitions tasks into balanced contiguous groups in task-arrival order. Each group contains at most 100 tasks and maintains an independent meta-policy and task states. The cap is controlled by `maxGroupSize` and is only intended for very large task sets; all experiments with at most 100 tasks use a single coordination group.

## Repository Contents

- `GemNES.m`: the complete GemNES implementation, including bounded task grouping.
- `MaT-Brax/`: the Brax-MuJoCo policy-search problem and MATLAB-Python evaluation bridge.
- `Rendered/` and `RENDERED_POLICIES.html`: representative trained policies from GemNES, baselines, and ablations.

## Requirements

- MATLAB R2022b or later
- MToP
- Statistics and Machine Learning Toolbox
- Parallel Computing Toolbox (optional)
- Python 3.10 or later for MaT-Brax
- Python packages listed in `MaT-Brax/requirements.txt`

## Installation

Copy the supplied files into an MToP installation:

```text
MTO/
├── Algorithms/Multi-task/Many-task/GemNES/GemNES.m
└── Problems/Policy Search/MaT-Brax/
```

Install the Python dependencies:

```bash
python -m pip install -r "MaT-Brax/requirements.txt"
```

Configure MATLAB to use that Python environment if necessary:

```matlab
pyenv(Version="/path/to/python");
```

## Usage

After adding MToP to the MATLAB path, run:

```matlab
algorithm = GemNES();
algorithm.penalty = 1.0;  % Brax-MuJoCo setting in Table A-IV
mto(algorithm, MaT_Brax());
```

The same algorithm and problem can also be selected in the MToP graphical interface;
set the algorithm's `penalty` parameter to `1.0` there. Use `1.0` for
Brax-MuJoCo policy search and leave it at the
default `0.2` for the synthetic benchmarks, as specified in Table A-IV.

## MaT-Brax Benchmark

MaT-Brax contains the following ten policy-search tasks in the order used in the paper:

1. InvertedPendulum
2. InvertedDoublePendulum
3. Reacher
4. Pusher
5. Swimmer
6. HalfCheetah
7. Hopper
8. Walker2d
9. Ant
10. Humanoid

The paper configuration uses a four-hidden-layer MLP with 32 units per layer and `tanh` activations. Each task update draws 50 policy samples. One function evaluation is the mean cumulative reward of one policy over five independent rollouts, each with a maximum horizon of 1,000 environment steps.

MToP records `maxFE` across all tasks. The configured budget is therefore **500,000 total function evaluations across the ten tasks**, corresponding to **50,000 function evaluations per task**. Both sampled policies and incumbent reevaluations count toward this shared threshold. Since every function evaluation averages five rollouts, the nominal budget corresponds to 2,500,000 rollout episodes. The policy-search results in the paper use 10 independent runs.

## Other Paper Benchmarks and Baselines

The remaining evolutionary comparison algorithms used in the paper are provided by MToP: SNES, LES, TNG-SNES, MES-RET, MTES-KG, SBCMAES, OpenAI-ES, BoKTDE, MFEA, and ABOM. The CEC19-MaTSO and WCCI22-MaTSO synthetic benchmarks and the PKACP task-scale benchmark are also provided by MToP and are not duplicated in this repository.

PPO and SAC are the gradient-based reinforcement-learning references and use the implementations supplied by Brax under their method-specific environment-timestep budgets.

## Citation

If you use GemNES in your research, please cite our paper.

```bibtex
@InProceedings{Li2027GemNES,
  author    = {Li, Yanchi and Liu, Jiao and Gong, Wenyin and Gu, Qiong and Han, Honggui and Ong, Yew-Soon},
  booktitle = {International Conference on Learning Representations},
  title     = {Consensus Accelerates Evolution: Black-Box Many-Task Optimization via Information-Geometric Consensus},
  year      = {2027},
  note      = {Accepted},
  url       = {https://openreview.net/forum?id=aMg25b6WKq},
}
```
