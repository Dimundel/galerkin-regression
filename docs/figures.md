# Reading the figures and tables

[Paper](../paper/article.pdf) · [Notebook](../study.ipynb) · [Three slides](../paper/slides.pdf) · [Experimental protocol](protocol.md)

The numbering follows the paper. For a short presentation, start with [the three readings in Figure 3](#galerkin-discretization), [the offset experiment in Figure 5](#sensor-offsets) and [the measured temperatures in Figure 6](#measured-rods).

**Table 1** separates three choices in the experiment. A regression method selects the terms of an equation. A discretization turns the sensor readings into a regression. A transport law determines how a fitted model propagates temperature. For example, we can use the same discretization and estimator while changing only the transport law.

## Prescribed states

**Figure 1 and Table 2.** Suppose a simulator evaluates $y=ab+Bc+\varepsilon$. The column $a$ contains one candidate term at all sampled states, $B$ contains the other terms, and $b$ and $c$ are their coefficients. Each design gets two measurements at each of the same states, with independent errors.

| Design | First measurement, mean | Second measurement, mean |
|:--|:--|:--|
| Repeat ($R$) | $ab+Bc$ | $ab+Bc$ |
| Delete ($C$) | $ab+Bc$ | $Bc$ |

In Delete we ask the simulator to switch off the selected term for the second measurement. We still estimate $b$ jointly from the two blocks. If the true $b$ is zero, both measurements have the same mean. A uniform draw picks an active term in 174 of 440 trials.

![Conditional variance ratio as a function of overlap, and exact support counts for three methods.](../figures/selection.png)

**Panel A** concerns the estimates $\hat b_R$ and $\hat b_C$ of a single coefficient by ordinary least squares. Let $p_a$ be the orthogonal projection of $a$ onto the column space of $B$. Then $q=\|p_a\|^2/\|a\|^2$ measures how much of $a$ the remaining columns can reproduce. At full column rank and with centered errors of covariance $\sigma^2 I$ conditional on $X=[a,B]$,

$$
\frac{\operatorname{Var}(\hat b_C\mid X)}{\operatorname{Var}(\hat b_R\mid X)}
=\frac{2(1-q)}{1-q/2}.
$$

At $q=0$, deletion costs half the observations of $b$ and doubles its variance. At $q>2/3$, isolating the term outweighs that loss. The dots use 256 noise draws per fixed design.

**Panel B** counts trials in which a method recovers exactly the terms with nonzero coefficients. Each of the 44 equations contributes ten trials, each with 96 training pairs and 32 evaluation pairs. Sequentially thresholded least squares (STLSQ) fits the coefficients, drops those below a magnitude threshold and refits until the set stops changing. It gains 19 correct selections and loses one, so the count goes from 312 to 330. Lasso gains 12 and loses seven. The variance formula gives no guarantee for either selection rule. The last two columns of Table 2 give median errors on the modified equation, normalized by the original response norm.

**Figure 2.** On a short arc, $\theta$ and $\theta^3$ can approximate $\sin\theta$. The two fitted pendulums can therefore follow similar paths while gravity is active. When the sine term is switched off, a pendulum released from rest should stay at $1.5$ rad. A fit that assigned part of the torque to polynomial terms can still move.

![Pendulum trajectories with the original law and with the sine term switched off.](../figures/pendulum.png)

The plotted example was selected after inspection. Across ten trials the angular RMSE after switching off the sine term was 0.466 rad for Repeat and 0.365 rad for Delete. [Paired trials](../results/trials.jsonl) · [Pendulum solver](../research/pendulum.py)

## Galerkin discretization

**Figure 3.** In the [26 V aluminum recording](../data/al26.csv), the eight channels CH1 through CH8 have indices $0$ through $7$. The basis function $\varphi_3$ is one at CH4, zero at the other nodes and linear between nodes. Its support meets two intervals. The other basis functions peak at their own nodes.

![Eight temperatures at 560 seconds and the piecewise linear test function centered at CH4.](../figures/hat.png)

Write $u_i(t)$ for temperature at node $i$, $h=0.0127$ m for the spacing, and $g_i=(u_{i+1}-u_i)/h$ for the slope on interval $i$. Testing $T_t=\partial_x F(T_x)$ against $\varphi_i$ and integrating by parts in space gives the interior balance

$$
\frac{d}{dt}\frac{u_{i-1}+4u_i+u_{i+1}}{6}
=\frac{F(g_i)-F(g_{i-1})}{h}.
$$

The weights on the left come from integrating products of two piecewise linear functions. On the right, $\varphi_i'$ is $1/h$ on the left interval and $-1/h$ on the right. All six interior balances share nodes. A local test therefore leads to a coupled system.

For $F(g)=\alpha g$ the right side is $\alpha x_i$. At CH4 and 560 s,

$$
x_3=\frac{14.5-2(15.0)+15.8}{0.0127^2}
\approx 1860\;\mathrm{K/m^2}.
$$

Increasing only the middle reading by 0.2 °C gives $-620$ K/m². In the [interactive example](sensor-offset.html), the same shift applies at 560 and 570 s. It cancels when we subtract the two curvatures.

A single snapshot supplies $x_3$. To obtain the response we integrate the left side over time against a test function that vanishes at both ends of a window and move the time derivative onto that function. Stacking the resulting balances gives a least-squares problem for $\alpha$. [Weak operators](../research/weak.py) · [Derivation](../paper/article.pdf#page=4)

## Sensor offsets

**Figure 4.** We generate four equations by including or omitting heat loss and external forcing in a diffusion equation. Each trial has two analytic solutions with the same coefficients. We corrupt the first trajectory and estimate the equation from eight sensors. The second trajectory changes the initial profile and forcing amplitudes. Its clean solution supplies the evaluation target.

![Calibration readings with noise and offset, and a second analytic trajectory for the same equation.](../figures/synthetic.png)

**Figure 5 and Table 3.** A constant offset can differ across sensors. With linear spatial features, each affected regression column changes by a multiple of the same vector $d=V\mathbf{1}$, where $V$ integrates a time series against the temporal tests. The derivative of a constant vanishes. Applying

$$
P=I-\frac{dd^\top}{d^\top d}
$$

to both sides of the regression removes the offset exactly when $d\ne 0$ and the discrete derivative annihilates constants. It also removes any signal parallel to $d$. The guarantee concerns linear features of the readings. It does not extend to an arbitrary nonlinear network.

![Support counts and relative errors as fixed sensor offsets increase.](../figures/highlights.png)

In Table 3, $\tau$ is the selection threshold, $S$ counts exact sets of active terms among 256 pairs, and $E$ is the median relative field error in percent. Generalized least squares (GLS) accounts for correlations between temporal tests. The spatial weight $G$ reduces the contribution of high spatial frequencies.

| Fit at 5% fixed offsets and 1% independent noise | $S$ | $E$ |
|:--|--:|--:|
| Weak GLS | 106 | 19.06% |
| Weak GLS with $P$ | 256 | 2.26% |
| Weak GLS with $P$ and $G$ | 254 | 1.85% |

The last row predicts the temperature field most accurately by this median, yet omits diffusion twice. With independent noise alone, projection increases the median error of weak GLS from 1.97% to 2.26%.

**Table 4** uses 256 new pairs. An offset that changes linearly over time can survive the constant correction. Removing the full affine trend increases exact recovery from 141 to 255 cases and reduces median field error from 10.36% to 2.79% under drift.

**Table 5** compares the same solver with fitted and generating coefficients on clean trajectories. At eight nodes, fitted coefficients give lower field error in 241 of 256 cases. The median relative error in diffusivity falls from 8.80% at eight nodes to 0.60% at 29 nodes. A coarse discretization can favor coefficients that compensate for its own error.

[Trajectory trials](../results/fields.csv) · [Drift](../results/drift.csv) · [Mesh refinement](../results/mesh.csv)

## Measured rods

**Figure 6 and Table 6.** The aluminum experiment fits both laws to the [26 V recording](../data/al26.csv). In the [28 V recording](../data/al28.csv) the solver sees the starting profile and the two boundary histories. We withhold the remaining interior readings until scoring.

![Aluminum transport laws, channel 4, all measured traces and the signed difference between the two reconstructions.](../figures/temperature.png)

Panel A plots $F(g)$ against the local gradient $g$. Linear diffusion uses the slope $\alpha$. The alternative is a bias-free $1\to4\to1$ network with a tanh hidden layer and eight positive weights. Both solvers use the spatial derivative of $F$ to update temperature. Panel B follows CH4 and panel C shows all eight sensors. Panel D subtracts the linear reconstruction from the neural reconstruction. Its largest absolute difference is 0.135 °C. Both reconstructions match the prescribed endpoints.

Table 6 compares each reconstruction with the measured interior temperatures. On aluminum, the network reduces RMSE from 0.2278 to 0.2105 °C across 1,602 readings. On brass, the reference diffusivity gives 0.0844 °C. On copper, interpolating the endpoints gives 1.3774 °C. The dash on brass marks a negative linear diffusivity, for which we omitted the heat solve.

**Figure 7 and Table 7.** We exchange calibration and evaluation recordings and refit both laws. On aluminum the linear model now gives 0.2253 °C and the network 0.2623 °C. Each material has a single pair of runs. The aluminum measurements informed the choice of fitting criterion.

![Temperature errors for the original and reversed calibration directions across three materials.](../figures/transfer.png)

Table 7 distinguishes the material reference $\alpha_{\rm ref}$, fitted constant $\hat\alpha$ and neural slope $F_\theta'(0)$. The last is local to zero gradient. *Outside* measures how often the evaluation gradients fall beyond the calibration range. The records provide no independent specimen diffusivity against which to score $\hat\alpha$.

[Aluminum example](../scripts/aluminum.py) · [Transport models](../research/heat.py) · [All measured errors](../results/heat.json)

## Reference problems

**Table 8 and the oscillator plot in the notebook.** We implement the uniform-grid temporal tests from [Messenger and Bortz](https://doi.org/10.1137/20M1343166). The method identifies the Duffing terms for all four stiffness values. The pendulum fits miss the correct terms at three of four amplitudes. Pooling amplitudes recovers them even with 29 rows, the budget of one orbit.

![Coefficient errors for the Duffing and pendulum replication experiments.](../figures/reference.png)

**Figure 8.** Given the Euler field at the evaluation time, the task is to estimate its instantaneous density derivative. The conservative form $-\nabla\cdot(\rho v)$ has 54.45% relative error, STLSQ has 72.20%, and the expanded product has 79.43%. The continuous product rule does not hold exactly for the differences used here. The field comes from a numerical simulation in The Well.

![Local density derivatives from the numerical reference, expanded and conservative differences, and sparse regression.](../figures/well.png)

**Table 9.** The [catalogue](../results/catalog.md) links 44 equations to 11 source projects. Each arrow gives exact recoveries under Repeat and Delete out of ten trials. For the planar pendulum, STLSQ goes from 3 to 5. Coverage of 2/2 means that both active terms were suppressed at least once. Across all equations, 87 of 108 active equation–term pairs were tested. Several equations share a source model.

[Reference results](../results/reference.json) · [Euler discretization](../research/well.py) · [Scope and limitations](limitations.md)
