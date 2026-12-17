# Experimental protocol

The [article](../paper/article.pdf) contains the derivations and primary comparisons. The [notebook](../study.ipynb) draws the figures and works through individual trials. The [limitations](limitations.md) distinguish algebraic statements, replication results and observations on three specimens.

## 1. Prescribed states and disabled mechanisms

The [catalogue](../results/catalog.md) covers 44 scalar equations or constitutive relations from 11 course projects. The [machine-readable version](../results/catalog.csv) lists every dictionary, formula, modeling assumption, full source URL and support count. One project can supply multiple components of a balance law. Some rows use archived copies of a project held in another course repository. The 44 model links resolve to 14 distinct revision-specific files.

The [local generators](../research/laws/) adapt the earlier [model-selection code](https://github.com/Dimundel/euler-quadrants-lab/tree/c239a68eb8ce293fa472a46b23f37b12de275eea/src/forecast_lab) and [Euler flux implementation](https://github.com/Dimundel/euler-quadrants-lab/blob/c239a68eb8ce293fa472a46b23f37b12de275eea/src/euler_lab/solver.py). Every trial has its own design and coefficients. For example, the scattering examples already contain the relevant Mie and Rayleigh features. Clean recovery checks this representation. No method is asked to invent the features.

For one-based catalogue index $k$, draw six validation trials with seeds $10^5k+1000+i$, $0\le i<6$, and ten evaluation trials with seeds $10^5k+2000+i$, $0\le i<10$. The generator uses NumPy's `default_rng`. A separate permutation at the trial seed plus 2,000,000 assigns 96 states to fitting and 32 to scoring. Both observations of a state remain together.

Let $y_0=X\beta$ be the original clean response at all 128 states. Choose $j$ uniformly over all columns, including inactive ones. Let $X^{(-j)}$ be $X$ with column $j$ set to zero. The first observation is $y_0+\varepsilon_1$. The second observation is $y_0+\varepsilon_2$ under repetition and $X^{(-j)}\beta+\varepsilon_2$ under deletion. Each noise draw has independent normal entries of standard deviation $0.06\,\mathrm{RMS}(y_0)$. The two designs share these independent draws. The same coefficient vector governs both blocks. The estimator has no access to the true support at evaluation time.

### Fitting and scoring

Divide each column and the response by the RMS of its first fitting block. Retain the physical zero. For the resulting scaled matrix $Z$ and response $r$ with $n=192$ entries, the base loss is $\|Zw-r\|^2/(2n)$.

| Method | Selection before unpenalized refitting |
|:--|:--|
| Least squares | Retain every column. |
| [Ridge](https://doi.org/10.1080/00401706.1970.10488634) | Add $10^{-3}\|w\|^2/2$ and retain magnitudes at least $\tau$. |
| [Lasso](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x) | Add $\lambda\|w\|_1$ and retain nonzero coefficients. The [active-set solver](../research/lasso.py) checks the KKT conditions on these small full-rank libraries. |
| [STLSQ](https://doi.org/10.1073/pnas.1517384113) | Alternate ordinary least squares and permanent removal of terms below threshold $\tau$ until the support stabilizes. |

The threshold grid is $0.001,0.002,0.005,0.01,0.02,\ldots,0.20$. The 23 lasso penalties are equally spaced in log scale from $10^{-5}$ through $0.2$. For each method maximize the number of exact supports across both designs on 264 validation pairs. Break ties toward the smaller parameter. Ridge and STLSQ both select 0.03. Lasso selects 0.0330388211. The relative singular value cutoff in the scaled least-squares solves is $10^{-10}$. Return coefficients in their original units.

Let $S_x$ be diagonal with the first-block column RMS values. We report the exact support indicator, the relative coefficient error $\|S_x(\hat\beta-\beta)\|/\|S_x\beta\|$ and the relative error of the clean response at 32 new states. For a changed law we normalize by the original clean response norm, since a deletion can leave a zero response. The `unseen` entry averages the errors obtained by disabling each other term in turn.

The variance calculation uses [partial regression](https://doi.org/10.2307/1907330). For each fixed design, 256 independent error vectors at the trial seed plus 8,000,000 pass through the relevant row of its pseudoinverse. We divide the empirical variance by the theoretical variance under repetition. The [trial records](../results/trials.jsonl) include supports, coefficients and variance checks. The [summary](../results/selection.json) also excludes the 70 hyperelastic trials in a sensitivity calculation.

The [pendulum comparison](../research/pendulum.py) integrates all ten fitted STLSQ pairs with $\theta(0)=1.5$ rad and zero initial velocity. We use DOP853 to 4 s with relative and absolute tolerances $10^{-10}$ and $10^{-12}$. The RMSE pools 400 times after the start across all ten trials. The second test always disables the sine term. Training disabled that term in three trials. The illustrated trial, 1402007, was selected after inspection.

## 2. Numerical fields and reference algorithms

### The Well

The [Euler Multi-quadrants dataset](https://polymathic-ai.org/the_well/datasets/euler_multi_quadrants_openBC/) supplies one numerical trajectory. The [source HDF5](https://huggingface.co/datasets/polymathic-ai/euler_multi_quadrants_openBC/resolve/84e3eb65faf286533714295515caf9b99b4717a7/data/test/euler_multi_quadrants_openBC_gamma_1.4_Dry_air_20_chunk_40.hdf5) was [averaged in 8 × 8 blocks](https://github.com/Dimundel/euler-quadrants-lab/blob/c239a68eb8ce293fa472a46b23f37b12de275eea/src/euler_lab/data.py#L282-L345). The included sample contains seven $64\times64$ frames from time 0 through 0.15. [Spatial differences](../research/well.py) use the coarse mesh, with two boundary cells discarded on each side. The temporal derivative uses the neighbouring frames. Fit the selected regressions on the interiors at 0.015 and 0.030. The evaluation at 0.120 uses the state measured at 0.120. Coarse differencing and multiplication do not commute. The conservative and expanded forms therefore yield different derivative errors.

### Weak SINDy

The primary comparison uses [Messenger and Bortz, 2021](https://doi.org/10.1137/20M1343166), [journal text, Section 3.1 and Tables 1–2](https://pmc.ncbi.nlm.nih.gov/articles/PMC10795802/). The [reference module](../research/reference.py) implements the two noise-free oscillator cases of Figure 3.1(b,e). We consulted the authors' [public MATLAB repository](https://github.com/MathBioCU/WSINDy_ODE) and [earlier thresholding routine](https://github.com/MathBioCU/WSINDy_ODE/blob/98cb189a26aa11eb839b02c87ab5d49a32e40c7f/sparsifyDynamics.m). We use the uniform-grid parameters of the paper. The adaptive-grid demonstration and later defaults are separate configurations.

| System | Initial condition | Samples, step | Window, stride in samples | Penalty scale |
|:--|:--|:--|:--|:--|
| $\dot q=v,\ \dot v=-0.2q-0.2v-\beta q^3$ | $(0,2)$ for $\beta=0.01,0.1,1,10$ | 3,001 at 0.01 | 121, 99 | $\gamma=0$ |
| $\dot q=v,\ \dot v=-\sin q$ | $(k\pi/16,0)$ for $k=1,5,10,15$ | 501 at 0.1 | 21, 16 | $\gamma=10^{-8}$ |

The library consists of 21 monomials through total degree five and the sine and cosine of $q,2q,v,2v$. Use the first 29 equally spaced legal windows from the first sample. Polynomial test exponents run from 1 to 16. The trapezoidal rule gives the one-sided derivatives half weight at the endpoints for exponent one. Higher exponents give zero endpoint derivatives.

We solve the whitened systems with unnormalized squared loss, quadratic penalty $\gamma^2\|w\|^2$, absolute threshold $10^{-3}$ and no column rescaling. This check uses the default NumPy least-squares rank convention. The separately reported diagnostic rank counts singular values above $10^{-10}$ times the largest. Report relative Frobenius coefficient error and exact support for both state equations jointly.

The implementation uses SciPy RK45 at absolute and relative tolerances $10^{-10}$ instead of MATLAB `ode45`. A second fit uses DOP853 with absolute tolerance $10^{-14}$ and relative tolerance $10^{-12}$. We also pool 116 pendulum rows or select 29 evenly spaced within-run rows with counts 8, 7, 7, 7 across increasing angles. Both pooled fits are additional controls. The [full coefficient errors](../results/reference.json) and [curves](../figures/reference.pdf) include the unsuccessful individual pendulum cases.

## 3. Analytic heat trajectories

The four heat entries in [project 9](https://github.com/RubtsovDN/Membrane-and-temperature-dissipation/blob/e7fa6824a21cf22f8cb2759314b6c00e23deef24/src/lab.ipynb) motivate the simulated family. The local benchmark uses $(\Delta T,T,s,T^2,T_x,T_y)$. Restriction to one dimension removes $T_y$ and replaces the Laplacian by $T_{xx}$. We exclude the inactive $T^2$ feature to test the linear offset identity. The [trajectory generator](../research/trajectories.py) uses the dictionary $(T_{xx},-T,s,T_x)$, with coefficients $(\alpha,\kappa,\eta,c)$ and $c=0$. The source is observable even when $\eta=0$.

For each combination of loss absent/present and forcing absent/present, take $\alpha\sim U[0.014,0.08]$, $\kappa=0$ or $\kappa\sim U[0.3,1.2]$, and $\eta=0$ or 1. On $0\le x\le1$ use zero boundary values and the three sine modes of [equation (7)](../paper/article.pdf#page=6). Initial amplitudes and the cosine drive amplitudes have independent magnitudes uniform on $[0.5,1.5]$ and random signs. Each coefficient vector produces two trajectories with independently sampled amplitudes. Both have eight equally spaced nodes at times $0,0.01,\ldots,4$.

For equation index $j=0,1,2,3$ in the order free, forced, lossy free, lossy forced, seed $b+1000j+i$ generates one pair.

| Sample | Base $b$ | Range of $i$ | Pairs |
|:--|--:|:--|--:|
| Threshold selection | 6,100,000 | 0–23 | 96 |
| Main comparison | 7,200,000 | 0–63 | 256 |
| Independent affine drift check | 8,300,000 | 0–63 | 256 |

At the pair seed plus 11,000,000 draw a standard normal array $Z$ and an independent vector $b_0$ of one standard normal per channel. If $U$ is the analytic calibration record, the readings are

$$
U_{\rm obs}=U+\mathrm{RMS}(U)(\sigma Z+\delta\,r b_0^\top).
$$

All channels, including the endpoints, receive noise. The clean, 1% and 5% independent settings use $\delta=0$ and $\sigma=0,0.01,0.05$. The fixed offset and linear drift settings use $\sigma=0.01$, $\delta=0.05$. Offsets set $r=\mathbf1$ and drift sets $r=(t-\bar t)/\mathrm{RMS}(t-\bar t)$. The [offset sweep](../results/offsets.csv) changes $\delta$ from zero through 0.1 at fixed $\sigma=0.01$ and fixed draws. The second trajectory always supplies clean initial, boundary and source data. Its future interior temperatures enter only the score.

### Operators and thresholds

The [temporal operators](../research/weak.py) act on the same piecewise linear finite element balances. Central differences use all 399 interior times. Other methods use the 37 complete windows of 40 intervals with stride 10. The local cubic is a [Savitzky–Golay](https://doi.org/10.1021/ac60214a047) fit for both the midpoint value and slope. The integral method compares endpoint changes with a trapezoidal integral. Weak tests use $(1-z^2)^4$ in the window, with $z$ equal to centered time divided by the half-width.

Write $V^0$ and $D^0$ for integration with the test and its negative derivative. For weak GLS we set $CC^\top=D^0(D^0)^\top$ and multiply both operators by $C^{-1}$. This is the temporal derivative covariance approximation used by [Weak SINDy](https://doi.org/10.1137/20M1343166). Space is discretized by nodal hats. The algorithm differs from [the space-time PDE implementation](https://doi.org/10.1016/j.jcp.2021.110525). [WENDy](https://doi.org/10.1007/s11538-023-01208-6) addresses a more general errors-in-variables problem and serves as a methodological reference.

The time projection removes $V\mathbf1$ after whitening. The optional right multiplication by $\operatorname{tridiag}(-1,2,-1)^{-1}$ weights space. For affine drift, remove the numerical span of $[VH,DH]$ for $H=[\mathbf1,t-\bar t]$, retaining singular values above $10^{-10}$ times the largest. With the constant and linear trends this removes two directions. A separate [centering control](../results/centered.csv) subtracts each nodal time mean from the response and all features of the unweighted weak and central difference systems. It preserves their original cutoffs.

Vectorize the transformed balances and divide each predictor by its RMS. Divide the response by the RMS of its least-squares projection onto the full library. Use unit scale for a zero norm. For each of the eight primary methods choose one STLSQ cutoff from the threshold grid in Section 1. Maximize the number of exact supports over the 96 validation pairs in the clean, 1%, 5% and fixed offset settings, breaking ties downward. No drift cases enter this choice. We developed the affine extension after observing failure under drift and tested it with new seeds and the existing cutoff of 0.12.

The second-run solver uses the consistent mass matrix, Crank–Nicolson with step 0.01 and endpoint-averaged forcing. For every fit the error is the Frobenius norm of the solution error divided by the norm of the analytic field on the 400 later interior profiles. This includes fits in which the estimated diffusion coefficient vanished. The coefficient error is $|\hat\alpha/\alpha-1|$. Absolute linear coefficients in this experiment are in the dimensionless simulation units.

The [10,240 primary records](../results/fields.csv), [2,304 drift records](../results/drift.csv) and [offset energy ratios](../results/energy.csv) support the [aggregate results](../results/fields.json). The latter also compare 15 nodes, window widths 20 and 80 intervals and a common cutoff. We resample complete method pairs with replacement within each equation, independently across the four strata, using seed 99,103 and 5,000 resamples. Intervals use the 2.5% and 97.5% quantiles of differences of support rates or differences of medians. A resampling unit is a pair of experiments sharing the same coefficients.

For the [solver comparison](../results/mesh.csv) keep all 256 test seeds, use clean calibration records and the existing weak GLS cutoff of 0.15, and repeat on 8, 15 and 29 nodes. Integrate the second experiment with the known coefficients and with the estimates from the first experiment. Use the same time step and mass matrix for both. The solution gap divides the Frobenius distance between the two numerical fields by the norm of the analytic field. These relative errors are measured against the same target and need not add.

## 4. Measured temperatures

The ASEN 3802 text files were renamed without changing their bytes. The copper files retain their archive names. The [loader](../research/heat.py) verifies the SHA-256 digest of each raw record.

| Rod | Calibration profiles | Evaluation profiles | Source |
|:--|:--|:--|:--|
| Aluminum | `al26.csv`, 168 | `al28.csv`, 268 | [26 V](https://github.com/TariqSawaqed1/Heat-Conduction-Aerospace-Lab/blob/aba5a8c3c1d52fb879710cdddcfb23d29b079f03/Part%201/Aluminum_26V_250mA.txt) · [28 V](https://github.com/TariqSawaqed1/Heat-Conduction-Aerospace-Lab/blob/aba5a8c3c1d52fb879710cdddcfb23d29b079f03/Part%201/Aluminum_28V_269mA.txt) |
| Brass | `br26.csv`, 495 | `br29.csv`, 494 | [26 V](https://github.com/TariqSawaqed1/Heat-Conduction-Aerospace-Lab/blob/aba5a8c3c1d52fb879710cdddcfb23d29b079f03/Part%201/Brass_26V_245mA.txt) · [29 V](https://github.com/TariqSawaqed1/Heat-Conduction-Aerospace-Lab/blob/aba5a8c3c1d52fb879710cdddcfb23d29b079f03/Part%201/Brass_29V_273mA.txt) |
| Copper | `Cu_isol.txt`, 2,000 | `Cu_vent.txt`, 2,700 | [Ballenegger archive](https://perso.utinam.cnrs.fr/~ballenegger/Docs/Experimental_data.zip) · [Apparatus, Figures 3–4](https://perso.utinam.cnrs.fr/~ballenegger/Docs/NumProj_Heat_diffusion.pdf) |

The ASEN records have eight channels at 12.7 mm intervals every 10 s. We use copper channels 2–8, at 15 mm intervals every second, since the first gap is twice as long. The endpoints of the modeled span are measured sensor locations. The [ASEN calculation](https://github.com/TariqSawaqed1/Heat-Conduction-Aerospace-Lab/blob/aba5a8c3c1d52fb879710cdddcfb23d29b079f03/Part%202/Lab2_Part2_Task2.m) supplies $130/(2810\cdot960)$ and $115/(8500\cdot380)$ m²/s. The [copper reference](https://analyzing-testing.netzsch.com/_Resources/Persistent/5/8/f/c/58fc80fbc5124b199029f168c1cee66cc1c8a968/AN%20267_Thermal%20Diffusivity%20of%20Metals.pdf) is 117 mm²/s. These values scale the network output and give a fixed-coefficient baseline.

### Inverse and forward computations

We calibrate each material separately. All primary estimates use complete 120 s windows with 30 s stride and exponent 4. For the linear law we compute unconstrained least squares, record nonpositive values and omit the corresponding diffusion solve. In [the notebook](../study.ipynb), adding 0.2 K to the fourth aluminum channel changes the unprojected weak GLS estimate from 0.86363 to 0.63016 mm²/s. With both transformations it remains 80.45099 mm²/s.

The [neural constitutive law](https://proceedings.mlr.press/v202/ma23a.html) is a methodological precedent. Here we fit the weak balances directly, keeping the gradient scale equal to its RMS over the calibration segments. Optimize $\log(a,b)$ on $[-7,4]^8$ with $a=(0.2,0.5,1,2)$ and $b_j=0.25$ initially. Use `scipy.optimize.least_squares` with the analytic Jacobian, relative cost tolerance $10^{-7}$, and at most 4,000 function evaluations. Divide residuals by the RMS of the transformed response during the optimization. Training residuals are comparable within a fixed loss.

The second run supplies the initial profile and both endpoint histories. Backward Euler takes five substeps per interval on aluminum and brass and one on copper. Boundary values are linearly interpolated. The nonlinear solve uses damped Newton steps until the maximum absolute balance residual is below $10^{-12}$. A step is halved until it reduces the squared residual. RMSE and MAE exclude both endpoints and the initial profile. Measured test gradients enter a diagnostic computed after prediction.

The [stored fits and sensitivity analyses](../results/heat.json) vary window duration (60, 120, 240 s), start values $(ka,b/k)$ for $k=0.5,1,2$, reference scale (including a common 50 mm²/s), time step and direction of transfer. The earlier disjoint 60 s integral analysis retains the last partial window and uses no whitening. The arrays [aluminum](../results/aluminum.npz), [brass](../results/brass.npz) and [copper](../results/copper.npz) contain the primary solution fields, indexed by time then sensor.

## 5. Relation to other methods

[Strang's lectures on least squares](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-16-projection-matrices-and-least-squares/) and [finite elements](https://ocw.mit.edu/courses/18-085-computational-science-and-engineering-i-fall-2008/resources/lecture-18-finite-elements-in-1d-part-2/) give the two projection settings. In this experiment GLS means generalized least squares. [Galerkin/least-squares stabilization](https://doi.org/10.1016/0045-7825(89)90111-4) modifies the discrete equations themselves.

[LiNGAM](https://www.jmlr.org/papers/v7/shimizu06a.html) and [nonlinear NOTEARS](https://proceedings.mlr.press/v108/zheng20a.html) estimate directed graphs. Our response and library are specified in advance. The deletion tests evaluate a known simulator change, as distinguished from observational identification in [Pearl's causal calculus](https://proceedings.mlr.press/r0/pearl95a.html) and [Heiss's account of causal inference](https://www.andrewheiss.com/research/chapters/heiss-causal-inference-2021/10-causal-inference.pdf).
