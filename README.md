# Recovering heat equations from sensors with unknown offsets

[**Paper**](paper/article.pdf) · [One-page summary](paper/brief.pdf) · [Three slides](paper/slides.pdf) · [Executed notebook](study.ipynb) · [Guide to the figures and tables](docs/figures.md)

A thermocouple that always reads 0.2 °C too high still measures temperature changes correctly. It also makes the rod look warmer at that location than its neighbors would suggest. In the aluminum record, adding this offset to the fourth sensor reverses the estimated curvature at 560 s, from **+1,860 to −620 K/m²**. A fit of $T_t=\alpha T_{xx}$ uses both the time derivative and the curvature to estimate the diffusivity $\alpha$.

We derive a regression from the Galerkin equations and remove the contribution of constant sensor offsets before fitting. We test the correction on four heat equations with known solutions, then compare linear diffusion with a two-layer neural network on three metal rods.

**Try it offline.** Download [sensor-offset.html](docs/sensor-offset.html) with the GitHub download button and open it in a browser. Move the CH4 offset to +0.15 °C to make the three readings collinear. The example uses two rows of the [recording](data/al26.csv) and needs no installation.

## What the offset correction changes

![With fixed white noise, projected regression recovers 256 of 256 equations at each offset level. At 5% the uncorrected method recovers 106.](figures/highlights.png)

Each point uses the same 256 pairs of simulated trajectories. For each pair we estimate the equation from the first trajectory and solve it with a new initial temperature profile and heat source. The left panel counts exact recoveries of the active terms. The right panel measures the median relative error of the second temperature field.

| Calibration error | Exact equations · weak GLS | With projection | Median field error · weak GLS | With projection |
|:--|--:|--:|--:|--:|
| 1% independent noise | 256/256 | 256/256 | 1.97% | 2.26% |
| Same noise plus 5% fixed offsets | 106/256 | 256/256 | 19.06% | 2.26% |

The percentages in the first column are standard deviations relative to the root mean square of the clean calibration field. Each sensor gets its own fixed offset. For features linear in the readings, these offsets enter the regression along a single time direction. Projecting it out also removes any signal in that direction. This explains the two horizontal green curves and the small loss of accuracy when offsets are absent. [Derivation and controls](docs/figures.md#sensor-offsets) · [Trial data](results/fields.csv)

## Measured rods

We fit the law on every channel of one recording. In the second recording, the solver receives the initial temperature profile and both endpoint histories. We score only later readings at the interior sensors. The table gives root mean squared error (RMSE) in °C. Bold marks the lowest error among these three methods.

| Calibration → evaluation | Linear diffusion | Two-layer network | Endpoint interpolation |
|:--|--:|--:|--:|
| Aluminum, 26 V → 28 V | 0.2278 | **0.2105** | 0.2466 |
| Brass, 26 V → 29 V | **0.0890** | 0.1012 | 0.1000 |
| Copper, fan off → fan on | 1.4684 | 1.7600 | **1.3774** |

The linear model maps a local temperature gradient $g$ to $F(g)=\alpha g$. The network replaces this scalar function inside the same equation, $T_t=\partial_x F(T_x)$. Both use the same basis, fitting criterion and time integrator. Each material has one pair of recordings. Reversing the two aluminum runs reverses the ordering of the fitted models.

[Measured and reconstructed temperatures](figures/temperature.png) · [All baselines and reversed runs](docs/figures.md#measured-rods) · [Fitted coefficients and errors](results/heat.json)

## Run the aluminum experiment

The data, fitted results and executed notebook are included. The commands below use Python 3.12 and a POSIX shell. The short example needs only NumPy and SciPy.

```sh
git clone https://github.com/Dimundel/galerkin-regression.git
cd galerkin-regression
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.5.3 scipy==1.18.1
python -m scripts.aluminum
```

The [example](scripts/aluminum.py) fits both laws from the raw CSV files and scores 1,602 interior readings. It leaves the stored results unchanged.

```text
Aluminum, 26 V to 28 V | Interior temperature RMSE
Endpoint interpolation   0.2466 °C
Linear diffusion         0.2278 °C
Two-layer network        0.2105 °C
```

## Reproduce the full study

In the same environment, install the [full dependencies](requirements.txt) and run the checks from the repository root.

```sh
python -m pip install -r requirements.txt
make test
make check
jupyter lab study.ipynb
```

The notebook reads the saved trials by default, refits the aluminum models and draws all nine plots. Set `RECOMPUTE = True` in the first code cell to regenerate the ensembles. The command-line alternative is `make all`. It replaces the numerical results, executed notebook, figures and paper in your checkout.

| Command | What it does |
|:--|:--|
| `make demo` | Run the short aluminum comparison. |
| `make test` | Run the unit tests for the simulation, regression and solver code. |
| `make check` | Verify checksums, tables, recorded predictions, notebook outputs and local links. |
| `make results` | Regenerate all trials, fitted models, controls and summary statistics. |
| `make notebook` | Execute the notebook in a fresh kernel and rebuild the plots. |
| `make paper` | Generate the numerical tables and compile the [paper](paper/article.tex) and [summary](paper/brief.tex). |

Only the PDF build needs LaTeX. It uses pdfLaTeX, New TX and Libertinus. To compile the paper alone, run `pdflatex article.tex` twice in `paper/` using the included tables and plots. Poppler enables additional PDF checks. The recorded environment was Linux with Python 3.12.11. The Makefile limits numerical libraries to one thread.

## Research materials

| Question | Where to look |
|:--|:--|
| When does suppressing one term improve its coefficient estimate? | [44 equations from 11 projects](results/catalog.md) · [440 paired trials](results/trials.jsonl) · [Selection code](research/selection.py) |
| How do eight sensors give a regression? | [Worked example](docs/figures.md#galerkin-discretization) · [Weak operators](research/weak.py) · [Measured data](data/) |
| Why can estimated coefficients give a better solution than the generating ones? | [Mesh comparison](results/mesh.csv) · [Analytic trajectories](research/trajectories.py) |
| How does the neural model enter the solver? | [Transport laws and solver](research/heat.py) · [Presentation notes](docs/defense.md) |
| Which reference experiments reproduce? | [Weak SINDy replication](research/reference.py) · [Euler mass balance](research/well.py) · [Limitations](docs/limitations.md) |

The numerical reference is [Messenger and Bortz, *Weak SINDy* (2021)](https://doi.org/10.1137/20M1343166). The [protocol](docs/protocol.md) lists the original sensor records, source revisions, random seeds and evaluation rules. The [AI assistance record](docs/ai.md) documents the research and editing process.
