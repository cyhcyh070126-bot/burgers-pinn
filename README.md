<a id="burgers-pinns-standard-and-artificial-viscosity"></a>

<h1 align="center">Burgers PINNs with and without Artificial Viscosity</h1>

<div align="center">

[![Project Page](https://img.shields.io/badge/Project-Page-9cf.svg)](https://cyhcyh070126-bot.github.io/cv/#burgers-pinn)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB.svg?logo=python&logoColor=white)](#install)
[![PyTorch 2.10.0](https://img.shields.io/badge/PyTorch-2.10.0-EE4C2C.svg?logo=pytorch&logoColor=white)](#install)
[![Burgers: 1D](https://img.shields.io/badge/Burgers-1D-8A2BE2.svg)](#problem-and-training-data)
[![Results: Comparison](https://img.shields.io/badge/Results-Comparison-2E8B57.svg)](#research-results)
[![Docs: Experiment Guide](https://img.shields.io/badge/Docs-Experiment_Guide-007EC6.svg)](docs/experiment-guide.md)

**Yanghao Chen · Tongji University**

[Question](#research-question) · [Results](#research-results) · [Workflows](#pinn-workflows) · [Shock solution](#problem-and-training-data) · [Network & loss](#network-and-loss) · [Run it](#install) · [Guides](#documentation)

</div>

## Research question

**Can artificial viscosity help a physics-informed neural network (PINN) track a moving shock without smearing the jump?**

We study a one-dimensional flow in which $u$ initially drops from 1 to 0 at the origin. The exact shock moves along $x_s(t)=t/2$. A network with smooth tanh activations can only approximate this discontinuity with a continuous transition.

The **standard PINN** uses the inviscid Burgers equation in its pointwise form, valid away from the shock.

```math
\frac{\partial u}{\partial t}
+u\frac{\partial u}{\partial x}=0.
```

The **artificial-viscosity PINN** adds a small diffusion term that replaces the discontinuity with a narrow, smooth layer.

```math
\frac{\partial u}{\partial t}
+u\frac{\partial u}{\partial x}
=\nu\frac{\partial^2 u}{\partial x^2},
\qquad \nu=10^{-3}.
```

We train both networks for 32,000 updates with the same architecture, initial step and boundary conditions. We evaluate both against the exact inviscid solution, measuring shock position, transition width and field error.

<a id="prediction-examples"></a>

## Research results

In the two archived runs, artificial viscosity reduced the relative *L*² error from **0.1582 to 0.0248**. The maximum absolute error increased from **0.5216 to 0.5548**.

| Standard PINN | Artificial-viscosity PINN |
| :---: | :---: |
| ![Standard PINN prediction](assets/gifs/standard-pinn.gif) | ![Artificial-viscosity PINN prediction](assets/gifs/artificial-viscosity-pinn.gif) |

**Blue** shows the exact inviscid step. **Red** shows each trained network as physical time advances. Watch the width of the transition near $x=t/2$.

| Diagnostic | Standard | Viscosity |
| :--- | ---: | ---: |
| Relative *L*² error | 0.158199 | 0.0248065 |
| Mean absolute error | 0.0594167 | 0.00194412 |
| Maximum absolute error | 0.521592 | 0.554839 |
| Mean absolute shock-position error | 0.00112313 | 0.000225788 |
| Maximum shock-position error | 0.00194988 | 0.000481546 |
| Mean shock thickness | 0.410108 | 0.00892251 |
| Maximum shock thickness | 0.718692 | 0.00899506 |

Both [archived runs](docs/results.md#recorded-diagnostics) use seed 1234 and the same 1,001 × 101 evaluation grid. Viscosity changes the equation, so the comparison with the inviscid solution includes the effects of regularization. The original checkpoints are unavailable. The [training commands](#train-and-evaluate) produce new checkpoints.

[![Archived standard PINN profiles](assets/figures/standard-solution-comparison.png)](assets/pdf/standard-solution-comparison.pdf)

### Error and shock thickness

[Five spatial profiles · PDF](assets/pdf/standard-solution-comparison.pdf) · Times *t* = 0, 0.25, 0.5, 0.75, 1.

For the grid error $e=\widehat u-u_{\mathrm{ref}}$, the two measures emphasize different features.

```math
E_2=\frac{\lVert e\rVert_2}{\lVert u_{\mathrm{ref}}\rVert_2},
\qquad E_{\infty}=\max_{i,j}|e(x_i,t_j)|.
```

A narrow transition can reduce $E_2$ while a single point near the jump still has a large error. The [current evaluator](burgers_pinn/core.py) counts valid downward crossings. The [archived reports](docs/results.md) used a nearest-value fallback when a crossing was missing.

```math
\widehat x_s(t)=x_{0.5}(t),
\qquad w(t)=x_{0.1}(t)-x_{0.9}(t).
```

Here $x_a$ is the first downward crossing of level $a$. Position and thickness use positive times.

## PINN workflows

<a id="vanilla-pinn"></a>
<a id="artificial-viscosity-pinn"></a>

| Standard PINN · first derivatives | Artificial viscosity · second derivative |
| :---: | :---: |
| [![Vanilla PINN from collocation points and the inviscid residual to the predicted shock profile](assets/animations/vanilla-pinn-workflow.avif)][vanilla-player] | [![Artificial-viscosity PINN with the second spatial derivative and its prediction against the inviscid shock](assets/animations/artificial-viscosity-pinn-workflow.avif)][viscosity-player] |
| [Play][vanilla-player] · [GIF · 1600 × 900 · 26 MB](https://cyhcyh070126-bot.github.io/images/research/burgers_standard_pinn_prediction.gif) | [Play][viscosity-player] · [GIF · 1600 × 900 · 26 MB](https://cyhcyh070126-bot.github.io/images/research/burgers_artificial_viscosity_pinn_prediction.gif) |

Select an animation to pause or scrub through one update. The two networks differ only in the residual evaluated at the 512 interior points.

| Method | Residual used in training |
| --- | --- |
| Standard PINN | $r=u_t+u u_x$ |
| Artificial-viscosity PINN | $r=u_t+u u_x-\nu u_{xx}$, default $\nu=10^{-3}$ |

## Problem and training data

<a id="a-shock-moving-to-the-right"></a>

On $x\in[-1,1]$, the inviscid Burgers equation transports a step from *x* = 0 to *x* = 0.5.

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

<a id="analytical-reference-animations"></a>

| Analytical solution profile $u(x,t)$ | Analytical shock trajectory in $(x,t)$ |
| :---: | :---: |
| [![Exact entropy-solution profile moving from x=0 to x=0.5](assets/gifs/shock-motion.gif)][profile-player] | [![Exact shock trajectory x_s(t)=0.5t in the space-time plane](assets/gifs/shock-trajectory.gif)][trajectory-player] |

Pause the [profile][profile-player] and [trajectory][trajectory-player] at *t* = 0.5. The dashed marker and the red point both give **$x_s=0.25$**.

### Shock speed

For $u_L=1$ and $u_R=0$, conservation across the jump gives the Rankine–Hugoniot speed.

```math
\frac{\mathrm{d}x_s}{\mathrm{d}t}
=\frac{f(u_L)-f(u_R)}{u_L-u_R}=\frac12,
\qquad x_s(t)=\frac{t}{2}.
```

```math
u_{\mathrm{ref}}(x,t)=u_0\left(x-\frac{t}{2}\right).
```

[![The step at x = 0.25 and its position on the shock trajectory at t = 0.5](assets/figures/inviscid-shock-reference.png)](assets/pdf/inviscid-shock-reference.pdf)

[Static reference](assets/figures/inviscid-shock-reference.png) · [Vector PDF](assets/pdf/inviscid-shock-reference.pdf)

### Training-point generation

The code draws each pool once and shuffles it every epoch. Only the initial and boundary points carry prescribed values. The exact solution is reserved for evaluation.

| Point set | Pool size | Per update | Training target |
| :--- | ---: | ---: | :--- |
| Initial condition (IC) | 4,096 | 128 | Prescribed step at *t* = 0 |
| Boundary condition (BC) | 4,096 | 128 | Prescribed values at *x* = −1 and *x* = 1 |
| Interior (PDE) | 16,384 | 512 | Zero PDE residual |
| **Total** | **24,576** | **768** | |

<details>
<summary><strong>How the pools give 32 updates per epoch</strong></summary>

[Sampling layout · PDF](assets/pdf/standard-training-points.pdf) · [Batch definition](docs/methods.md#what-goes-into-a-training-batch)

Orange squares lie on the initial line, teal triangles on the boundaries and blue dots in the interior. The dashed line marks the exact shock. Each epoch visits all three pools once.

```math
\frac{4096}{128}=\frac{16384}{512}=32,
\qquad 1000\times32=32{,}000.
```

</details>

## Network and loss

![Burgers problem, characteristic lines, coordinate network, automatic differentiation, and three PINN loss terms](assets/figures/pinn-problem-framework.svg)

[Vector SVG](assets/figures/pinn-problem-framework.svg) · [PDF](assets/pdf/pinn-problem-framework.pdf) · [PNG](assets/figures/pinn-problem-framework.png)

| Network component | Configuration |
| :--- | :--- |
| Mapping | $(x,t)\mapsto u_\theta(x,t)$ |
| Hidden layers | 8 layers × 64 units, Tanh activation |
| Output | One scalar, linear activation |
| Initialization | Xavier-normal weights, zero biases |
| Trainable parameters | 29,377 |

[Automatic differentiation](burgers_pinn/core.py) gives the spatial and temporal derivatives. Each [loss term](docs/methods.md) is averaged over its own points before the three means are added.

```math
r_\nu=
\frac{\partial u_\theta}{\partial t}
+u_\theta\frac{\partial u_\theta}{\partial x}
-\nu\frac{\partial^2 u_\theta}{\partial x^2}.
```

```math
\mathcal{L}=\mathcal{L}_{\mathrm{BC}}+\mathcal{L}_{\mathrm{IC}}+\mathcal{L}_{\mathrm{PDE}}
```

<a id="from-three-point-sets-to-one-loss"></a>

### Boundary, initial and interior losses

The batch contains $N_b=128$ boundary points, $N_i=128$ initial points and $N_f=512$ interior points. The boundary values are $g(-1,t)=1$ and $g(1,t)=0$.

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

All three means have unit weight. The analytical shock location never enters the loss.

## Training strategy

| Setting | Shared default |
| :--- | :--- |
| Seed | 1234 |
| Batch | 128 IC + 128 BC + 512 PDE points |
| Epochs / updates | 1,000 / 32,000 |
| Optimizer | Adam |
| Learning rate | Per-update cosine decay from `1e-3` to `1e-5` |
| Training-history diagnostic | Relative L2 on a 401 × 81 grid |
| Final evaluation | 1,001 × 101 grid |
| Saved model | Weights at the final update |

| [Collocation points · PDF](assets/pdf/standard-training-points.pdf) | [Standard PINN training history · PDF](assets/pdf/standard-training-history.pdf) |
| :---: | :---: |
| [![Standard PINN training-point layout](assets/figures/standard-training-points.png)](assets/pdf/standard-training-points.pdf) | [![Archived standard PINN training history](assets/figures/standard-training-history.png)](assets/pdf/standard-training-history.pdf) |

<details>
<summary><strong>Read the four training curves</strong></summary>

[Training history · PDF](assets/pdf/standard-training-history.pdf) · **(a)** Total loss · **(b)** Three loss terms · **(c)** Relative *L*² · **(d)** Learning rate

Panel (c) tracks the exact reference during training. The final update supplies the saved weights.

</details>

## Install

Use Python 3.12. The training coordinates are generated locally. These commands use the CPU build of PyTorch 2.10.0.

```bash
git clone https://github.com/cyhcyh070126-bot/burgers-pinn.git
cd burgers-pinn
```

<details>
<summary><strong>Windows PowerShell</strong></summary>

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
<summary><strong>Linux</strong></summary>

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
```

</details>

For CUDA or another platform, choose the appropriate [PyTorch build](https://pytorch.org/get-started/locally/) before installing `requirements.txt`.

## Quick execution check

Train both small models, then reload each checkpoint. Use a **new output directory** for each command.

```bash
python -m burgers_pinn.train --method standard --output-dir outputs/smoke-standard --device cpu --smoke-test
python -m burgers_pinn.train --method viscosity --output-dir outputs/smoke-viscosity --device cpu --smoke-test
python -m burgers_pinn.evaluate --checkpoint outputs/smoke-standard/checkpoint_final.pt --output-dir outputs/smoke-standard-evaluation --device cpu
python -m burgers_pinn.evaluate --checkpoint outputs/smoke-viscosity/checkpoint_final.pt --output-dir outputs/smoke-viscosity-evaluation --device cpu
```

| Configuration | Execution check | Research run |
| :--- | :--- | :--- |
| Hidden layers × width | 2 × 8 | 8 × 64 |
| Epochs / optimizer updates | 2 / 4 | 1,000 / 32,000 |
| Training-point pools | Reduced | 24,576 points |
| Purpose | Verify train, save, and evaluate | Train the full model |

Look for `completed: true` and `smoke_test: true` in `result.json`. The short runs skip plots.

## Train and evaluate

```bash
python -m burgers_pinn.train --method standard --output-dir outputs/standard --device auto --skip-plots
python -m burgers_pinn.train --method viscosity --viscosity 0.001 --output-dir outputs/viscosity --device auto --skip-plots
python -m burgers_pinn.evaluate --checkpoint outputs/viscosity/checkpoint_final.pt --output-dir outputs/viscosity-evaluation --device auto --skip-plots
```

These commands start fresh runs. `--device auto` uses CUDA when available. Omit `--skip-plots` to generate PDFs and a GIF with Times New Roman and STIX math. See [training defaults](configs/formal_defaults.json) or run `python -m burgers_pinn.train --help` for `--seed` and `--epochs`.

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
<summary><strong>Python example · compare the two profiles at t = 0.5</strong></summary>

Run from the repository root after full training. Each field array is indexed by time, then space.

```python
import numpy as np

for method in ("standard", "viscosity"):
    with np.load(f"outputs/{method}/evaluation_fields.npz") as data:
        i = np.argmin(np.abs(data["t"] - 0.5))
        error = data["prediction"][i] - data["truth"][i]
        print(method, data["t"][i], np.mean(np.abs(error)))
```

This reports the mean absolute error at one time. The table above averages over the entire grid.

</details>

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
