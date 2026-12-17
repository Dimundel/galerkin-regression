# Scope and unresolved questions

## What the two proofs establish

The variance threshold in [Section 2](../paper/article.pdf#page=2) concerns the least-squares estimate of **one** coefficient. The state, sampling locations, other columns and noise variance must stay fixed when the selected mechanism is disabled. Neither the support of a penalized estimator nor the trajectory error follows from that threshold. A physical intervention can also change the sampled states.

The projection in [Section 4](../paper/article.pdf#page=5) removes additive errors in a known time subspace from linear measurement operators. Every coefficient estimate based only on the transformed arrays then has the same inputs, up to roundoff. This result leaves several questions open.

* **Information loss.** Temporal projection can eliminate a stationary signal. The diffusion and loss columns can coincide up to scale on a single sine mode. The experiment supplies no uniform lower bound on the smallest singular value of the projected library.
* **Calibration.** Eliminating an offset direction does not estimate the error of an individual thermometer. A multiplicative gain error, an unknown nonlinear drift or a delay generally changes the projected arrays. The guarantee also requires the new initial data and boundary inputs to be fixed when two fitted solutions are compared.
* **Estimation error.** The expected-loss identity takes the expectation over fresh offsets before minimization. A ratio of random quadratic forms need not have the same expectation as the ratio of their means. Errors in the predictors, model discrepancy and quadrature error remain after projection.
* **Nonlinear transport.** The linear proof fails for a learned constitutive relation. A shift in the input to a saturating function produces a gradient-dependent change. The optimizer returns a local fit. Permuting hidden units preserves the function, and distinct functions can agree over the observed slope range.

## Numerical discrepancies

The [reference check](../results/reference.json) follows the published oscillator settings of [Messenger and Bortz](https://pmc.ncbi.nlm.nih.gov/articles/PMC10795802/). We recover the Duffing support at all four stiffness values at exponent 16. The reported small-angle pendulum recovery does not reproduce for the three smaller amplitudes, even with tighter integration tolerances and DOP853. On a conservative trajectory $v^2/2-\cos q$ is fixed, creating an exact dependence in the ideal library. Close polynomial approximations to the sine further reduce numerical separation. Neither observation establishes the specific cause of the discrepancy. Pooling amplitudes is a separate experiment.

The [Euler comparison](../figures/well.pdf) evaluates a local mass balance at a known late state. The target is a difference of coarse numerical snapshots. It is not a measured derivative. A full forward test on this dataset would need the other Euler balances, boundary data and a flux discretization suitable for discontinuities.

## External validity

The 44 local equations are constructed tests. Source code specifies their candidate libraries and the form of the clean response. Active-term deletions covered 87 of 108 possible equation–term pairs. No statistical independence across the 44 models is assumed. The simulation intervals describe new draws from four specified heat generators at fixed cutoffs. The affine extension and the centering comparisons were motivated by earlier results, with independent seeds for the affine check.

Each material supplies **one pair of physical recordings**. The second run provides its entire boundary histories, so the task is conditional reconstruction of the interior. Measurements within a run are correlated. The transformed loss was developed after inspecting aluminum. Neither reversing the runs nor counting every time and probe creates independent experimental replicates. The reference diffusivities are based on material tables, with no independent measurement on these specimens. A low temperature error cannot validate an inferred material constant.

These data do not determine the causal effect of changing the heater voltage or switching on the fan. The simulated deletion is a known operation in a specified generator. The study makes no claim to recover a causal graph.

## Interpretation of the assignment

The [assignment](defense.md) leaves the physical example and the location of the linear model open. We replace $g\mapsto\alpha g$ by a two-layer network and retain the spatial Galerkin basis. A separate investigation could use a neural trial space for the temperature itself. The present results concern the constitutive law only. No priority claim or journal ranking follows from the numerical checks.
