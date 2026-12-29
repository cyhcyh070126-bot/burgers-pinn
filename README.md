<a id="burgers-pinns-standard-and-artificial-viscosity"></a>

<a id="burgers-pinns-with-and-without-artificial-viscosity"></a>

<h1 align="center">Physics-Informed Neural Networks for Shock Capturing</h1>

<div align="center">

[![Project Page](https://img.shields.io/badge/Project-Page-9cf.svg)](https://cyhcyh070126-bot.github.io/cv/#burgers-pinn)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg?logo=python&logoColor=white)](#install)
[![PyTorch 2.10.0](https://img.shields.io/badge/PyTorch-2.10.0-EE4C2C.svg?logo=pytorch&logoColor=white)](#install)
[![Burgers: 1D](https://img.shields.io/badge/Burgers-1D-8A2BE2.svg)](#problem-and-training-data)
[![Results: Comparison](https://img.shields.io/badge/Results-Comparison-2E8B57.svg)](#research-results)
[![Docs: Experiment Guide](https://img.shields.io/badge/Docs-Experiment_Guide-007EC6.svg)](docs/experiment-guide.md)

**Yanghao Chen · Tongji University**

[Problem](#research-problem) · [Workflows](#workflows) · [Results](#results) · [Quick start](#quick-start) · [Methods](#methods) · [Documentation](#documentation)

</div>

<a id="research-question"></a>

## Research problem

In the one-dimensional Burgers equation, an initial jump from 1 to 0 at the origin produces a shock that travels along $x_s(t)=t/2$. A smooth physics-informed neural network (PINN) can predict the right position while spreading the jump over a wide region.

We compare two PINNs with identical initial and boundary conditions to test whether **artificial viscosity** improves shock location, transition width and solution accuracy.

**Standard PINN.** The inviscid equation holds pointwise away from the shock.

```math
\frac{\partial u}{\partial t}
+u\frac{\partial u}{\partial x}=0.
```

**Artificial-viscosity PINN.** A small diffusion term gives the network a smooth transition to resolve.

```math
\frac{\partial u}{\partial t}
+u\frac{\partial u}{\partial x}
=\nu\frac{\partial^2 u}{\partial x^2},
\qquad \nu=10^{-3}.
```

<a id="pinn-workflows"></a>
<a id="vanilla-pinn"></a>
<a id="artificial-viscosity-pinn"></a>

## Workflows

| Standard PINN workflow | Artificial-viscosity PINN workflow |
| :---: | :---: |
| [![Vanilla PINN from collocation points and the inviscid residual to the predicted shock profile](assets/animations/vanilla-pinn-workflow.avif)][vanilla-player] | [![Artificial-viscosity PINN with the second spatial derivative and its prediction against the inviscid shock](assets/animations/artificial-viscosity-pinn-workflow.avif)][viscosity-player] |
| [Play][vanilla-player] · [GIF · 1600 × 900 · 26 MB](https://cyhcyh070126-bot.github.io/images/research/burgers_standard_pinn_prediction.gif) | [Play][viscosity-player] · [GIF · 1600 × 900 · 26 MB](https://cyhcyh070126-bot.github.io/images/research/burgers_artificial_viscosity_pinn_prediction.gif) |

Both models use the same network and training points. The viscosity term requires an extra spatial derivative at each of the 512 interior points per update.

<a id="prediction-examples"></a>
<a id="research-results"></a>

## Results

Both runs use 32,000 optimizer updates. The blue curve shows the exact inviscid solution and the red curve shows the prediction.

| Standard PINN | Artificial-viscosity PINN |
| :---: | :---: |
| ![Standard PINN prediction](assets/gifs/standard-pinn.gif) | ![Artificial-viscosity PINN prediction](assets/gifs/artificial-viscosity-pinn.gif) |

Artificial viscosity reduced the relative *L*² error from **0.1582 to 0.0248** and the mean shock thickness from **0.4101 to 0.0089**. The maximum absolute error increased from **0.5216 to 0.5548**.

| Metric | Standard | With viscosity |
| :--- | ---: | ---: |
| Relative *L*² error | 0.158199 | 0.0248065 |
| Mean absolute error | 0.0594167 | 0.00194412 |
| Maximum absolute error | 0.521592 | 0.554839 |
| Mean absolute shock-position error | 0.00112313 | 0.000225788 |
| Maximum shock-position error | 0.00194988 | 0.000481546 |
| Mean shock thickness | 0.410108 | 0.00892251 |
| Maximum shock thickness | 0.718692 | 0.00899506 |

The [archived runs](docs/results.md#recorded-diagnostics) used seed 1234 and a 1,001 × 101 grid. Comparing both models with the inviscid solution includes the effect of regularization in the second column. The original checkpoints are unavailable. The [training commands](#train-and-evaluate) generate new ones.

<details>
<summary><strong>Standard PINN profiles at five times</strong></summary>

[![Archived standard PINN profiles](assets/figures/standard-solution-comparison.png)](assets/pdf/standard-solution-comparison.pdf)

[Five spatial profiles · PDF](assets/pdf/standard-solution-comparison.pdf) · Times *t* = 0, 0.25, 0.5, 0.75, 1.

</details>

<a id="install"></a>

## Quick start

Use Python 3.12 and PyTorch 2.10.0. The code generates all training points locally.

```bash
git clone https://github.com/cyhcyh070126-bot/burgers-pinn.git
cd burgers-pinn
```

<details>
<summary><strong>Install on Windows (PowerShell)</strong></summary>

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

Activate the environment with `.\.venv\Scripts\Activate.ps1`. If activation is blocked, call its interpreter directly.

```powershell
.\.venv\Scripts\python.exe -m burgers_pinn.train --method standard --output-dir outputs/first-run --device cpu --smoke-test
```

</details>

<details>
<summary><strong>Install on Linux</strong></summary>

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
```

</details>

For CUDA or another platform, choose the appropriate [PyTorch build](https://pytorch.org/get-started/locally/) before installing `requirements.txt`.

<a id="quick-execution-check"></a>

### CPU example

Use a fresh output directory for each run. The following commands train two small networks and evaluate both saved checkpoints.

```bash
python -m burgers_pinn.train --method standard --output-dir outputs/smoke-standard --device cpu --smoke-test
python -m burgers_pinn.train --method viscosity --output-dir outputs/smoke-viscosity --device cpu --smoke-test
python -m burgers_pinn.evaluate --checkpoint outputs/smoke-standard/checkpoint_final.pt --output-dir outputs/smoke-standard-evaluation --device cpu
python -m burgers_pinn.evaluate --checkpoint outputs/smoke-viscosity/checkpoint_final.pt --output-dir outputs/smoke-viscosity-evaluation --device cpu
```

Look for `completed: true` and `smoke_test: true` in `result.json`. The short runs skip plots.

<details>
<summary><strong>CPU example and full training settings</strong></summary>

| Configuration | Execution check | Research run |
| :--- | :--- | :--- |
| Hidden layers × width | 2 × 8 | 8 × 64 |
| Epochs / optimizer updates | 2 / 4 | 1,000 / 32,000 |
| Training-point pools | Reduced | 24,576 points |
| Purpose | Verify train, save, and evaluate | Train the full model |

</details>

<a id="train-and-evaluate"></a>

<details>
<summary><strong>Full training and evaluation</strong></summary>

```bash
python -m burgers_pinn.train --method standard --output-dir outputs/standard --device auto --skip-plots
python -m burgers_pinn.train --method viscosity --viscosity 0.001 --output-dir outputs/viscosity --device auto --skip-plots
python -m burgers_pinn.evaluate --checkpoint outputs/viscosity/checkpoint_final.pt --output-dir outputs/viscosity-evaluation --device auto --skip-plots
```

These commands start fresh runs. `--device auto` uses CUDA when available. Omit `--skip-plots` to generate PDFs and a GIF with Times New Roman and STIX math. See [training defaults](configs/formal_defaults.json) or run `python -m burgers_pinn.train --help` for `--seed` and `--epochs`.

</details>

<a id="what-one-experiment-contains"></a>

<details>
<summary><strong>Experiment inputs and saved files</strong></summary>

| Component | Contents |
| :--- | :--- |
| Physical problem | Initial jump from 1 to 0 on $x\in[-1,1]$, with $t\in[0,1]$ |
| Training data | Fixed pools of initial, boundary, and interior coordinates |
| Learned field | Coordinate network $(x,t)\mapsto u_\theta(x,t)$ |
| Numerical outputs | Checkpoint, loss-history CSV, metrics JSON, and field arrays |
| Visual outputs | PDFs of training history, sampling and profiles, plus a prediction GIF |

| Output | Contents |
| --- | --- |
| `checkpoint_final.pt` | Final model, configuration, viscosity, and sampled points (training only) |
| `training_history.csv` | Per-epoch losses, learning rate, timing, and relative *L*² (training only) |
| `result.json` | Run status, configuration, device, and metrics |
| `evaluation_fields.npz` | Coordinates, predicted field, inviscid reference, and absolute error |

[Illustrated output guide](docs/experiment-guide.md#5-what-appears-in-the-experiment-folder) · [Reading a saved evaluation](docs/results.md#reading-a-saved-evaluation)

</details>

<details>
<summary><strong>Python example at t = 0.5</strong></summary>

Run from the repository root after full training. Each field array is indexed by time, then space.

```python
import numpy as np

for method in ("standard", "viscosity"):
    with np.load(f"outputs/{method}/evaluation_fields.npz") as data:
        i = np.argmin(np.abs(data["t"] - 0.5))
        error = data["prediction"][i] - data["truth"][i]
        print(method, data["t"][i], np.mean(np.abs(error)))
```

This reports the mean absolute error at one time. The [results table](#results) uses the entire grid.

</details>

## Methods

<a id="problem-and-training-data"></a>
<a id="a-shock-moving-to-the-right"></a>

### Initial and boundary conditions

We solve the conservation law on $x\in[-1,1]$ with a step initial condition and fixed boundary values.

```math
\frac{\partial u}{\partial t}+\frac{\partial f(u)}{\partial x}=0,
\qquad f(u)=\frac{u^2}{2},\qquad 0<t\leq 1.
```

```math
u(x,0)=u_0(x)=
\begin{cases}
1 & x<0,\\
0 & x\geq 0,
\end{cases}
\qquad
u(-1,t)=1,\quad u(1,t)=0.
```

<a id="shock-speed"></a>
<a id="analytical-reference-animations"></a>

### Exact solution

The Rankine–Hugoniot condition gives the shock speed for the left state $u_L=1$ and right state $u_R=0$.

```math
\frac{\mathrm{d}x_s}{\mathrm{d}t}
=\frac{f(u_L)-f(u_R)}{u_L-u_R}=\frac12,
\qquad x_s(t)=\frac{t}{2}.
```

```math
u_{\mathrm{ref}}(x,t)=u_0\left(x-\frac{t}{2}\right).
```

| Solution profile | Shock trajectory |
| :---: | :---: |
| [![Exact entropy-solution profile moving from x=0 to x=0.5](assets/gifs/shock-motion.gif)][profile-player] | [![Exact shock trajectory x_s(t)=0.5t in the space-time plane](assets/gifs/shock-trajectory.gif)][trajectory-player] |

At *t* = 0.5, the jump in the [profile][profile-player] and the marker on the [trajectory][trajectory-player] both lie at $x_s=0.25$.

<details>
<summary><strong>Shock profile and position at t = 0.5</strong></summary>

[![The step at x = 0.25 and its position on the shock trajectory at t = 0.5](assets/figures/inviscid-shock-reference.png)](assets/pdf/inviscid-shock-reference.pdf)

[Static reference](assets/figures/inviscid-shock-reference.png) · [Vector PDF](assets/pdf/inviscid-shock-reference.pdf)

</details>

<a id="network-and-loss"></a>

### Network architecture

![Burgers problem, characteristic lines, coordinate network, automatic differentiation, and three PINN loss terms](assets/figures/pinn-problem-framework.svg)

[Vector SVG](assets/figures/pinn-problem-framework.svg) · [PDF](assets/pdf/pinn-problem-framework.pdf) · [PNG](assets/figures/pinn-problem-framework.png)

| Network component | Configuration |
| :--- | :--- |
| Mapping | $(x,t)\mapsto u_\theta(x,t)$ |
| Hidden layers | 8 layers × 64 units, Tanh activation |
| Output | One scalar, linear activation |
| Initialization | Xavier-normal weights, zero biases |
| Trainable parameters | 29,377 |

<a id="training-point-generation"></a>

### Training points

Each epoch shuffles the same points. Only the initial and boundary points carry prescribed values. The exact solution is used for evaluation.

| Point set | Pool size | Per update | Training target |
| :--- | ---: | ---: | :--- |
| Initial condition (IC) | 4,096 | 128 | Prescribed step at *t* = 0 |
| Boundary condition (BC) | 4,096 | 128 | Prescribed values at *x* = −1 and *x* = 1 |
| Interior (PDE) | 16,384 | 512 | Zero PDE residual |
| **Total** | **24,576** | **768** | |

<details>
<summary><strong>Sampling and batch size</strong></summary>

[Sampling layout · PDF](assets/pdf/standard-training-points.pdf) · [Batch definition](docs/methods.md#what-goes-into-a-training-batch)

Orange squares lie on the initial line, teal triangles on the boundaries and blue dots in the interior. The dashed line marks the exact shock. Each epoch visits all three pools once.

```math
\frac{4096}{128}=\frac{16384}{512}=32,
\qquad 1000\times32=32{,}000.
```

</details>

<a id="from-three-point-sets-to-one-loss"></a>
<a id="boundary-initial-and-interior-losses"></a>

### Physics-informed loss

[Automatic differentiation](burgers_pinn/core.py) supplies the derivatives in the residual.

| Method | Residual used in training |
| --- | --- |
| Standard PINN | $r=u_t+u u_x$ |
| Artificial-viscosity PINN | $r=u_t+u u_x-\nu u_{xx}$, default $\nu=10^{-3}$ |

```math
r_\nu=
\frac{\partial u_\theta}{\partial t}
+u_\theta\frac{\partial u_\theta}{\partial x}
-\nu\frac{\partial^2 u_\theta}{\partial x^2}.
```

Each [loss term](docs/methods.md) is the mean squared error on its own point set. The three means have equal weight.

```math
\mathcal{L}=\mathcal{L}_{\mathrm{BC}}+\mathcal{L}_{\mathrm{IC}}+\mathcal{L}_{\mathrm{PDE}}
```

The boundary values are $g(-1,t)=1$ and $g(1,t)=0$. The sample counts are $N_b=128$, $N_i=128$ and $N_f=512$.

```math
\mathcal L_{\mathrm{BC}}=
\frac{1}{N_b}\sum_{j=1}^{N_b}
\left[u_\theta(x_j^b,t_j^b)-g(x_j^b,t_j^b)\right]^2.
```

```math
\mathcal L_{\mathrm{IC}}=
\frac{1}{N_i}\sum_{j=1}^{N_i}
\left[u_\theta(x_j^i,0)-u_0(x_j^i)\right]^2.
```

```math
\mathcal L_{\mathrm{PDE}}=
\frac{1}{N_f}\sum_{j=1}^{N_f}r_\nu(x_j^f,t_j^f)^2.
```

<a id="training-strategy"></a>

### Training settings

| [Collocation points · PDF](assets/pdf/standard-training-points.pdf) | [Standard PINN training history · PDF](assets/pdf/standard-training-history.pdf) |
| :---: | :---: |
| [![Standard PINN training-point layout](assets/figures/standard-training-points.png)](assets/pdf/standard-training-points.pdf) | [![Archived standard PINN training history](assets/figures/standard-training-history.png)](assets/pdf/standard-training-history.pdf) |

| Setting | Shared default |
| :--- | :--- |
| Seed | 1234 |
| Batch | 128 IC + 128 BC + 512 PDE points |
| Epochs / updates | 1,000 / 32,000 |
| Optimizer | Adam |
| Learning rate | Per-update cosine decay from `1e-3` to `1e-5` |
| Training-history diagnostic | Relative *L*² on a 401 × 81 grid |
| Final evaluation | 1,001 × 101 grid |
| Saved model | Weights at the final update |

<details>
<summary><strong>Training curves</strong></summary>

[Training history · PDF](assets/pdf/standard-training-history.pdf) · **(a)** Total loss · **(b)** Three loss terms · **(c)** Relative *L*² · **(d)** Learning rate

Panel (c) tracks the exact reference during training. The final update supplies the saved weights.

</details>

<a id="error-and-shock-thickness"></a>

### Error metrics

For $e=\widehat u-u_{\mathrm{ref}}$, the relative *L*² error measures the discrepancy over the grid. The maximum error measures the single largest deviation.

```math
E_2=\frac{\lVert e\rVert_2}{\lVert u_{\mathrm{ref}}\rVert_2},
\qquad E_{\infty}=\max_{i,j}|e(x_i,t_j)|.
```

For positive times, let $x_a$ denote the first downward crossing of level $a$. We use the 50% crossing for shock position and the 90%–10% distance for thickness.

```math
\widehat x_s(t)=x_{0.5}(t),
\qquad w(t)=x_{0.1}(t)-x_{0.9}(t).
```

The [current evaluator](burgers_pinn/core.py) counts valid crossings. The [archived reports](docs/results.md) used a nearest-value fallback when a crossing was missing.

## Documentation

| Guide | What it covers |
| :--- | :--- |
| [Illustrated experiment guide](docs/experiment-guide.md) | One experiment from problem setup to saved predictions |
| [Methods](docs/methods.md) | Equations, sampling, losses, and shock diagnostics |
| [Results](docs/results.md) | Archived metrics, figures, and evaluation examples |
| [Reproducibility](docs/reproducibility.md) | Environment and execution checks |
| [Research homepage](https://cyhcyh070126-bot.github.io/) | Project context and related research |
| [Source audit](docs/source-audit.md) | Original scripts and their checksums |

<a id="repository-layout"></a>

<details>
<summary><strong>Repository layout and tests</strong></summary>

```text
burgers_pinn/   Model, sampling, residuals, training, evaluation, original plotting
source_archive/ Exact original source snapshots
research_scripts/ Reviewed original research and reference scripts
configs/       Recorded formal defaults
tests/         Numerical and execution-contract checks
assets/        Workflow animations, analytical references, archived predictions, and figures
docs/          Illustrated experiment guide, methods, results, and reproducibility
```

```bash
python -m unittest discover -s tests -v
```

</details>

[Attribution and licensing](NOTICE.md)

[vanilla-player]: https://cyhcyh070126-bot.github.io/research-viewer/?project=burgers-pinn&file=%2Fimages%2Fresearch%2Fburgers_standard_pinn_prediction.gif&from=cv
[viscosity-player]: https://cyhcyh070126-bot.github.io/research-viewer/?project=burgers-pinn&file=%2Fimages%2Fresearch%2Fburgers_artificial_viscosity_pinn_prediction.gif&from=cv
[profile-player]: https://cyhcyh070126-bot.github.io/research-viewer/?project=burgers-pinn&file=%2Fimages%2Fresearch%2Fburgers_shock_motion.gif&from=cv
[trajectory-player]: https://cyhcyh070126-bot.github.io/research-viewer/?project=burgers-pinn&file=%2Fimages%2Fresearch%2Fburgers_shock_trajectory.gif&from=cv
