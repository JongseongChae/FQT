# Flow Q-trace

This repository provides the implementation of **Multi-step Critic Learning with Density-Ratio-Based Off-Policy Correction and OOD Action Handling for Offline RL**. Flow Q-trace (FQT) is an offline RL algorithm built on Q-trace, an offline multi-step critic learning algorithm that corrects multi-step off-policyness with a conditional density ratio (CDR) estimator. The density ratio estimator obtained as a component for this correction is also used to handle out-of-distribution (OOD) actions, through critic penalization (Penalizing OOD Actions, POA) and rejection sampling (Density-ratio-based Rejection Sampling, DRS). FQT integrates Q-trace and the OOD action handling (POA and DRS) with expressive flow-based policies.

This repository contains the following algorithms, and POA and DRS can be switched on and off for each of them.

| Algorithm | Critic target | Implementation |
| :-- | :-- | :-- |
| FQL | one-step TD target | [agents/fql.py](agents/fql.py) |
| n-step FQL | fixed-length n-step target | [agents/nstep_fql.py](agents/nstep_fql.py) |
| QC-FQL | fixed-length n-step target with action chunking | [agents/qcfql.py](agents/qcfql.py) |
| QT-FQL | Q-trace: Retrace($\lambda$) target with the CDR estimator | [agents/qtfql.py](agents/qtfql.py) |

## Installation

This implementation requires Python 3.9+ and is based on JAX. The main dependencies that we used can be found in `requirements.txt`. We recommend setting up `mujoco210` first. You can then install the dependencies by running:
```bash
pip install -r requirements.txt
```

## Getting Datasets
You can get the OGBench datasets for offline RL training with the following command:
```bash
python get_dataset.py
```
> The datasets are saved in `~/.ogbench/data`. They are also downloaded automatically when training starts.

## Usage

All algorithms are trained with [main.py](main.py), and the algorithm is selected by `--agent`.
POA and DRS are switched on and off with `--agent.use_poa` and `--agent.use_drs`, respectively.
To train FQT with the default hyperparameters, you can run a command:
```bash
python main.py --agent=agents/qtfql.py --agent.use_poa=True --agent.use_drs=True
```

Each algorithm has four variants, depending on the two switches:

| `--agent.use_poa` | `--agent.use_drs` | QT-FQL | FQL | n-step FQL | QC-FQL |
| :-- | :-- | :-- | :-- | :-- | :-- |
| `True` | `True` | **FQT** (QT-FQL+POA&DRS) | FQL+POA&DRS | n-step FQL+POA&DRS | QC-FQL+POA&DRS |
| `True` | `False` | QT-FQL+POA | FQL+POA | n-step FQL+POA | QC-FQL+POA |
| `False` | `True` | QT-FQL+DRS | FQL+DRS | n-step FQL+DRS | QC-FQL+DRS |
| `False` | `False` | QT-FQL | FQL | n-step FQL | QC-FQL |

Here are some example commands. The commands turn on both POA and DRS, and you can turn each of them off by changing `True` to `False`:
```bash
# FQT (QT-FQL+POA&DRS) on OGBench cube-double-play-singletask-v0
python main.py --agent=agents/qtfql.py --env_name=cube-double-play-singletask-v0 --agent.alpha=300.0 --agent.lmbda=0.7 --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=8
# QT-FQL+POA (DRS turned off)
python main.py --agent=agents/qtfql.py --env_name=cube-double-play-singletask-v0 --agent.alpha=300.0 --agent.lmbda=0.7 --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=False --agent.drs_num_samples=8
# QT-FQL+DRS (POA turned off)
python main.py --agent=agents/qtfql.py --env_name=cube-double-play-singletask-v0 --agent.alpha=300.0 --agent.lmbda=0.7 --agent.use_poa=False --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=8
# QT-FQL (both turned off)
python main.py --agent=agents/qtfql.py --env_name=cube-double-play-singletask-v0 --agent.alpha=300.0 --agent.lmbda=0.7 --agent.use_poa=False --agent.eta=0.1 --agent.use_drs=False --agent.drs_num_samples=8

# FQL+POA&DRS on OGBench cube-double-play-singletask-v0
python main.py --agent=agents/fql.py --env_name=cube-double-play-singletask-v0 --agent.alpha=300.0 --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=8
# n-step FQL+POA&DRS on OGBench antmaze-large-navigate-singletask-v0
python main.py --agent=agents/nstep_fql.py --env_name=antmaze-large-navigate-singletask-v0 --agent.alpha=10.0 --agent.q_agg=min --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=16
# QC-FQL+POA&DRS on OGBench scene-play-singletask-v0
python main.py --agent=agents/qcfql.py --env_name=scene-play-singletask-v0 --agent.alpha=300.0 --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=8
```

## Reproducing the results

We provide the complete list of the **command-lines** to reproduce the results in the paper.

The commands below turn on both POA and DRS (`--agent.use_poa=True --agent.use_drs=True`).
To reproduce the results without POA and/or DRS, set `--agent.use_poa=False` and/or `--agent.use_drs=False` in the same command.

The commands are for the default task of each OGBench environment. The same hyperparameters are used for all five tasks of each environment: replace `singletask-v0` with `singletask-task1-v0`, ..., `singletask-task5-v0` in `--env_name`.

### FQT (QT-FQL+POA&DRS)

<details>
<summary><b>Click to see the full list of commands</b></summary>

#### FQT (QT-FQL+POA&DRS) on default tasks of OGBench (state-based)

```bash
# OGBench antmaze-large-navigate-singletask-v0 (default: task1)
python main.py --agent=agents/qtfql.py --env_name=antmaze-large-navigate-singletask-v0 --agent.alpha=10.0 --agent.lmbda=0.7 --agent.q_agg=min --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=4
# OGBench antmaze-giant-navigate-singletask-v0 (default: task1)
python main.py --agent=agents/qtfql.py --env_name=antmaze-giant-navigate-singletask-v0 --agent.alpha=10.0 --agent.lmbda=0.5 --agent.discount=0.995 --agent.q_agg=min --agent.use_poa=True --agent.eta=1.0 --agent.use_drs=True --agent.drs_num_samples=4
# OGBench humanoidmaze-medium-navigate-singletask-v0 (default: task1)
python main.py --agent=agents/qtfql.py --env_name=humanoidmaze-medium-navigate-singletask-v0 --agent.alpha=30.0 --agent.lmbda=0.9 --agent.discount=0.995 --agent.use_poa=True --agent.eta=1.0 --agent.use_drs=True --agent.drs_num_samples=4
# OGBench humanoidmaze-large-navigate-singletask-v0 (default: task1)
python main.py --agent=agents/qtfql.py --env_name=humanoidmaze-large-navigate-singletask-v0 --agent.alpha=30.0 --agent.lmbda=0.7 --agent.discount=0.995 --agent.use_poa=True --agent.eta=1.0 --agent.use_drs=True --agent.drs_num_samples=8
# OGBench antsoccer-arena-navigate-singletask-v0 (default: task4)
python main.py --agent=agents/qtfql.py --env_name=antsoccer-arena-navigate-singletask-v0 --agent.alpha=10.0 --agent.lmbda=0.9 --agent.discount=0.995 --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=4
# OGBench cube-single-play-singletask-v0 (default: task2)
python main.py --agent=agents/qtfql.py --env_name=cube-single-play-singletask-v0 --agent.alpha=300.0 --agent.lmbda=0.7 --agent.use_poa=True --agent.eta=1.0 --agent.use_drs=True --agent.drs_num_samples=4
# OGBench cube-double-play-singletask-v0 (default: task2)
python main.py --agent=agents/qtfql.py --env_name=cube-double-play-singletask-v0 --agent.alpha=300.0 --agent.lmbda=0.7 --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=8
# OGBench scene-play-singletask-v0 (default: task2)
python main.py --agent=agents/qtfql.py --env_name=scene-play-singletask-v0 --agent.alpha=300.0 --agent.lmbda=0.7 --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=4
# OGBench puzzle-3x3-play-singletask-v0 (default: task4)
python main.py --agent=agents/qtfql.py --env_name=puzzle-3x3-play-singletask-v0 --agent.alpha=1000.0 --agent.lmbda=0.5 --agent.use_poa=True --agent.eta=10.0 --agent.use_drs=True --agent.drs_num_samples=8
# OGBench puzzle-4x4-play-singletask-v0 (default: task4)
python main.py --agent=agents/qtfql.py --env_name=puzzle-4x4-play-singletask-v0 --agent.alpha=3000.0 --agent.lmbda=0.5 --agent.use_poa=True --agent.eta=1.0 --agent.use_drs=True --agent.drs_num_samples=8
```

</details>

### FQL+POA&DRS

<details>
<summary><b>Click to see the full list of commands</b></summary>

#### FQL+POA&DRS on default tasks of OGBench (state-based)

```bash
# OGBench antmaze-large-navigate-singletask-v0 (default: task1)
python main.py --agent=agents/fql.py --env_name=antmaze-large-navigate-singletask-v0 --agent.alpha=10.0 --agent.q_agg=min --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=4
# OGBench antmaze-giant-navigate-singletask-v0 (default: task1)
python main.py --agent=agents/fql.py --env_name=antmaze-giant-navigate-singletask-v0 --agent.alpha=10.0 --agent.discount=0.995 --agent.q_agg=min --agent.use_poa=True --agent.eta=1.0 --agent.use_drs=True --agent.drs_num_samples=4
# OGBench humanoidmaze-medium-navigate-singletask-v0 (default: task1)
python main.py --agent=agents/fql.py --env_name=humanoidmaze-medium-navigate-singletask-v0 --agent.alpha=30.0 --agent.discount=0.995 --agent.use_poa=True --agent.eta=1.0 --agent.use_drs=True --agent.drs_num_samples=4
# OGBench humanoidmaze-large-navigate-singletask-v0 (default: task1)
python main.py --agent=agents/fql.py --env_name=humanoidmaze-large-navigate-singletask-v0 --agent.alpha=30.0 --agent.discount=0.995 --agent.use_poa=True --agent.eta=1.0 --agent.use_drs=True --agent.drs_num_samples=8
# OGBench antsoccer-arena-navigate-singletask-v0 (default: task4)
python main.py --agent=agents/fql.py --env_name=antsoccer-arena-navigate-singletask-v0 --agent.alpha=10.0 --agent.discount=0.995 --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=4
# OGBench cube-single-play-singletask-v0 (default: task2)
python main.py --agent=agents/fql.py --env_name=cube-single-play-singletask-v0 --agent.alpha=300.0 --agent.use_poa=True --agent.eta=1.0 --agent.use_drs=True --agent.drs_num_samples=4
# OGBench cube-double-play-singletask-v0 (default: task2)
python main.py --agent=agents/fql.py --env_name=cube-double-play-singletask-v0 --agent.alpha=300.0 --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=8
# OGBench scene-play-singletask-v0 (default: task2)
python main.py --agent=agents/fql.py --env_name=scene-play-singletask-v0 --agent.alpha=300.0 --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=4
# OGBench puzzle-3x3-play-singletask-v0 (default: task4)
python main.py --agent=agents/fql.py --env_name=puzzle-3x3-play-singletask-v0 --agent.alpha=1000.0 --agent.use_poa=True --agent.eta=10.0 --agent.use_drs=True --agent.drs_num_samples=8
# OGBench puzzle-4x4-play-singletask-v0 (default: task4)
python main.py --agent=agents/fql.py --env_name=puzzle-4x4-play-singletask-v0 --agent.alpha=3000.0 --agent.use_poa=True --agent.eta=1.0 --agent.use_drs=True --agent.drs_num_samples=8
```

</details>

### n-step FQL+POA&DRS

<details>
<summary><b>Click to see the full list of commands</b></summary>

#### n-step FQL+POA&DRS on default tasks of OGBench (state-based)

```bash
# OGBench antmaze-large-navigate-singletask-v0 (default: task1)
python main.py --agent=agents/nstep_fql.py --env_name=antmaze-large-navigate-singletask-v0 --agent.alpha=10.0 --agent.q_agg=min --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=16
# OGBench antmaze-giant-navigate-singletask-v0 (default: task1)
python main.py --agent=agents/nstep_fql.py --env_name=antmaze-giant-navigate-singletask-v0 --agent.alpha=10.0 --agent.discount=0.995 --agent.q_agg=min --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=8
# OGBench humanoidmaze-medium-navigate-singletask-v0 (default: task1)
python main.py --agent=agents/nstep_fql.py --env_name=humanoidmaze-medium-navigate-singletask-v0 --agent.alpha=30.0 --agent.discount=0.995 --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=8
# OGBench humanoidmaze-large-navigate-singletask-v0 (default: task1)
python main.py --agent=agents/nstep_fql.py --env_name=humanoidmaze-large-navigate-singletask-v0 --agent.alpha=30.0 --agent.discount=0.995 --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=16
# OGBench antsoccer-arena-navigate-singletask-v0 (default: task4)
python main.py --agent=agents/nstep_fql.py --env_name=antsoccer-arena-navigate-singletask-v0 --agent.alpha=10.0 --agent.discount=0.995 --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=4
# OGBench cube-single-play-singletask-v0 (default: task2)
python main.py --agent=agents/nstep_fql.py --env_name=cube-single-play-singletask-v0 --agent.alpha=300.0 --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=4
# OGBench cube-double-play-singletask-v0 (default: task2)
python main.py --agent=agents/nstep_fql.py --env_name=cube-double-play-singletask-v0 --agent.alpha=30.0 --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=4
# OGBench scene-play-singletask-v0 (default: task2)
python main.py --agent=agents/nstep_fql.py --env_name=scene-play-singletask-v0 --agent.alpha=100.0 --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=4
# OGBench puzzle-3x3-play-singletask-v0 (default: task4)
python main.py --agent=agents/nstep_fql.py --env_name=puzzle-3x3-play-singletask-v0 --agent.alpha=1000.0 --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=16
# OGBench puzzle-4x4-play-singletask-v0 (default: task4)
python main.py --agent=agents/nstep_fql.py --env_name=puzzle-4x4-play-singletask-v0 --agent.alpha=1000.0 --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=16
```

</details>

### QC-FQL+POA&DRS

<details>
<summary><b>Click to see the full list of commands</b></summary>

#### QC-FQL+POA&DRS on default tasks of OGBench (state-based)

```bash
# OGBench antmaze-large-navigate-singletask-v0 (default: task1)
python main.py --agent=agents/qcfql.py --env_name=antmaze-large-navigate-singletask-v0 --agent.alpha=30.0 --agent.q_agg=min --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=8
# OGBench antmaze-giant-navigate-singletask-v0 (default: task1)
python main.py --agent=agents/qcfql.py --env_name=antmaze-giant-navigate-singletask-v0 --agent.alpha=30.0 --agent.discount=0.995 --agent.q_agg=min --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=4
# OGBench humanoidmaze-medium-navigate-singletask-v0 (default: task1)
python main.py --agent=agents/qcfql.py --env_name=humanoidmaze-medium-navigate-singletask-v0 --agent.alpha=30.0 --agent.discount=0.995 --agent.use_poa=True --agent.eta=1.0 --agent.use_drs=True --agent.drs_num_samples=16
# OGBench humanoidmaze-large-navigate-singletask-v0 (default: task1)
python main.py --agent=agents/qcfql.py --env_name=humanoidmaze-large-navigate-singletask-v0 --agent.alpha=30.0 --agent.discount=0.995 --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=4
# OGBench antsoccer-arena-navigate-singletask-v0 (default: task4)
python main.py --agent=agents/qcfql.py --env_name=antsoccer-arena-navigate-singletask-v0 --agent.alpha=100.0 --agent.discount=0.995 --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=16
# OGBench cube-single-play-singletask-v0 (default: task2)
python main.py --agent=agents/qcfql.py --env_name=cube-single-play-singletask-v0 --agent.alpha=1000.0 --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=4
# OGBench cube-double-play-singletask-v0 (default: task2)
python main.py --agent=agents/qcfql.py --env_name=cube-double-play-singletask-v0 --agent.alpha=300.0 --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=16
# OGBench scene-play-singletask-v0 (default: task2)
python main.py --agent=agents/qcfql.py --env_name=scene-play-singletask-v0 --agent.alpha=300.0 --agent.use_poa=True --agent.eta=0.1 --agent.use_drs=True --agent.drs_num_samples=8
# OGBench puzzle-3x3-play-singletask-v0 (default: task4)
python main.py --agent=agents/qcfql.py --env_name=puzzle-3x3-play-singletask-v0 --agent.alpha=3000.0 --agent.use_poa=True --agent.eta=1.0 --agent.use_drs=True --agent.drs_num_samples=16
# OGBench puzzle-4x4-play-singletask-v0 (default: task4)
python main.py --agent=agents/qcfql.py --env_name=puzzle-4x4-play-singletask-v0 --agent.alpha=3000.0 --agent.use_poa=True --agent.eta=1.0 --agent.use_drs=True --agent.drs_num_samples=16
```

</details>


## Acknowledgments

This codebase was built on the implementation of [FQL](https://github.com/seohongpark/fql). We also referred to the implementation of [Q-chunking](https://github.com/ColinQiyangLi/qc) when implementing QC-FQL.
