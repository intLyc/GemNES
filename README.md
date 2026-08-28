# Consensus Accelerates Evolution: Black-Box Many-Task Optimization via Bi-Level Information-Geometric Consensus

Anonymous implementation of GemNES for peer review.

## Rendered Policies

[Open the rendered-policy gallery](./RENDERED_POLICIES.html). For the best compatibility, download the repository and open `RENDERED_POLICIES.html` locally with **Google Chrome**. Keep the HTML file beside the `Rendered/` directory. An internet connection is required to load the Brax viewer dependencies.

The gallery includes policies produced by GemNES, comparison algorithms, and ablation variants. Missing results are shown as empty entries.

## Overview

GemNES is an online meta-black-box optimizer for many-task optimization. It combines global consensus for adapting task-level controls with local consensus for aggregating aligned evolution-strategy gradients. It requires neither objective gradients nor offline meta-training.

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
mto(GemNES(), MaT_Brax());
```

The same algorithm and problem can also be selected in the MToP graphical interface.

## MaT-Brax Benchmark

MaT-Brax contains ten policy-search tasks: Ant, HalfCheetah, Hopper, Humanoid, HumanoidStandup, InvertedDoublePendulum, InvertedPendulum, Pusher, Reacher, and Walker2d. By default, each policy uses a four-layer MLP with 32 hidden units per layer, five rollout evaluations, and a maximum of 500,000 function evaluations.
