# A short presentation of the experiment

[One-page summary](../paper/brief.pdf) · [Article](../paper/article.pdf) · [Notebook](../study.ipynb) · [Slides](../paper/slides.pdf) · [All figures and tables](figures.md)

> Explain the Galerkin method using an example with real data. Replace the linear model with a two-layer neural network. Show the difference in the solution. Visualize the data and the model.

The wording is from Task 62. The rod, sensor records, calibration protocol and choice of the linear law are decisions made for this study.

## Opening statement

I want to infer a heat equation from thermocouples and use it in another experiment. A calibration error creates a particular difficulty. If one sensor always reads too high, its time derivative stays the same, but the rod appears to have extra curvature near that sensor. A regression can interpret the curvature as evidence for a different diffusivity.

I interpolate the temperatures between adjacent sensors and test the equation against a piecewise linear function at each interior node. This is the Galerkin step. Each test gives a balance equation. I integrate these balances over time and fit their coefficients by least squares.

For linear spatial terms, every constant sensor offset enters the equations along the same known time direction. Projecting it out removes the offsets from the entire regression. With simulated offsets, this raised exact recovery from 106 to 256 equations out of 256. With independent noise alone it cost a small amount of accuracy.

For the measured rods, I fit a linear law and a two-layer network to the first record. In the second record I give both solvers only the initial profile and the two boundary histories. The network reduces the aluminum error from 0.228 to 0.210 degrees Celsius. It increases the error on brass and copper. The data support a conditional prediction comparison. They give no evidence of a universal advantage for the network.

## Three figures for the discussion

**[Page 4, Figure 3](../paper/article.pdf#page=4).** At 560 seconds, three consecutive thermocouples read 14.5, 15.0 and 15.8 °C. With $h=0.0127$ m, the two slopes are 39.37 and 62.99 K/m. Testing the balance at the middle node gives the diffusion feature

$$
x=\frac{14.5-2(15.0)+15.8}{0.0127^2}
  \simeq 1{,}860\ \mathrm{K\,m^{-2}}.
$$

For pure diffusion the corresponding instantaneous response is $y=(\dot u_2+4\dot u_3+\dot u_4)/6$. Thus $y=\alpha x$. The first channel has index 0. One snapshot gives $x$ only. The time series supplies $y$ through integration by parts. The fitted $\alpha$ has units m²/s.

**[Page 7, Figure 5](../paper/article.pdf#page=7).** Each point uses the same 256 pairs of trajectories. Raising the offset amplitude changes the uncorrected fits. The projected curves stay horizontal because both the response and every predictor stay unchanged.

**[Page 10, Figure 6](../paper/article.pdf#page=10).** Panel A shows the learned functions of the gradient. B and C show the second experiment. D shows the difference between the solutions, with a maximum absolute value of 0.135 °C. The RMSE difference is smaller because it compares two averages over the interior.

## Questions that change the interpretation

**Where do the 44 equations enter?** Eleven projects supplied 44 local equations or constitutive relations. We first checked which coefficients could be separated with known features. Four heat equations from project 9 provide the cases where we can derive an exact trajectory and then hide everything except the source and eight temperatures. Real rods supply a final test under unknown measurement errors. Only the heat equations receive the spatial Galerkin discretization.

**Are Galerkin and linear regression equivalent?** Both use orthogonality. Galerkin tests the variational residual against the trial directions. Least squares in the regression projects the observed vector onto the design's column space. Strong-residual minimization for a linear operator $L$ would test against $LV_h$. For $L=\operatorname{diag}(1,2)$, $f=(1,0)^\top$ and $u_h=a(1,1)^\top$ the answers are $1/3$ and $1/5$.

**Why use a neural network here?** The input is $g=T_x$, the local slope. The linear map returns $F(g)=\alpha g$, measured in K m/s. Its spatial derivative drives temperature change. The two-layer map is $1\to4\to1$ with tanh, positive weights and no biases. It replaces only $F$ inside the same equation. Its derivative varies with $g$, so its slope at zero cannot be reported as a global diffusivity. The offset guarantee applies only to linear measurement features.

**Would an $\ell_1$ penalty solve the selection problem?** The lasso selects 317 exact supports under repetition and 322 after deletion. STLSQ gives 312 and 330. Sparsity alone cannot distinguish features that agree on all observed states. The threshold $q>2/3$ concerns the variance of one unpenalized coefficient under two controlled designs.

**Why predict a second run if the coefficient looks wrong?** On clean data with eight nodes, we compared two runs of the same solver. The generating coefficients gave 3.44% median error, the fitted coefficients 1.97%. In [241 of 256 pairs](../paper/article.pdf#page=8), the fitted coefficients produced the more accurate field because a change in diffusivity can compensate for spatial discretization. On a 29-node grid the difference between the solutions shrank. The measured rods have only a reference material value, so the coefficient error there is unknown.

**What did we reproduce?** We implemented the uniform-grid temporal algorithm of [Messenger and Bortz](https://doi.org/10.1137/20M1343166). The Duffing result reproduced at all four stiffness values. The small-amplitude pendulum result did not. Pooling several amplitudes restored the sine term with the same 29-row budget. The [appendix](../paper/article.pdf#page=12) reports both outcomes.

**What counts as an intervention?** In the simulator we set a specified term to zero and recompute the clean response at fixed states. The heater and fan records are two operating conditions with different boundary data. They cannot establish a causal effect of the control setting.
