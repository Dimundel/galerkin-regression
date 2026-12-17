# Record of AI assistance

OpenAI Codex contributed to the design, proofs, numerical implementation, data analysis, figures, tests and English text. The same assistance applies to the LaTeX source, notebook commentary, project documentation and build scripts. None of the generated calculations substitutes for the physical measurements. Their providers and raw files are listed in the [protocol](protocol.md).

## Inputs and sequence of requests

The brief below records the research instructions used in the project. The assignment and the English editing prompt are quoted verbatim. The Russian messages are translated and grouped by request, preserving the methodological questions. Repeated conversational acknowledgments are omitted. No separately trained model, private API or AI service is called by the released program.

### Course assignment

> Explain the Galerkin method using an example with real data. Replace the linear model with a two-layer neural network. Show the difference in the solution. Visualize the data and the model.

The accompanying report requirements called for an article-style computational experiment in physics-informed machine learning and causal mathematical modeling using sensor readings. They specified a base paper, alternative references, a first table comparing methods and their advantages and limitations, a research objective, a mathematical model, comparison metrics, an experimental protocol, analysis with annotated figures, a graphical highlight and several samples paired with equations, preferably from previous course projects. The code requirements called for separate modules, comments, unit tests, figures generated in Jupyter with explanations, author-independent code and a record of prompts, skills and project context. The supplied format examples were [Kulunchakov and Strijov](https://doi.org/10.1016/j.eswa.2017.05.019) and [Katrutsa and Strijov](https://doi.org/10.1016/j.chemolab.2015.01.018).

### Research and implementation requests, translated

1. Review the fourth laboratory exercise. Keep the table of other projects with full reference links. Reconsider the graph-network section, especially the unexplained features, thresholds and edges. Work locally in a separate repository. Explain what the assignment asks for before developing the paper.
2. Relate the supplied notes on linear SINDy, LiNGAM, NOTEARS, Vorontsov, The Well, Galerkin, least squares and causal inference. Determine which equations admit a linear regression, whether the Galerkin and regression problems are equivalent after passage from a Hilbert space to Euclidean coordinates, what a comparison with a solver means and what can be inferred when a simulated mechanism is broken. Address the references to Gilbert Strang, Steven Brunton, Galerkin/least-squares, Andrew Heiss and Judea Pearl.
3. Give a concise mathematical explanation with formulas and notation defined where it first appears. Start with a preliminary Markdown explanation and turn it into a notebook suitable for discussion. Explain the choice of a rod, the number of probes, the possible analytic solution, triangular basis functions, the zero-trace space, the derivative of a basis function, the peak at 3.81 cm, the weights of adjacent and more distant probes, the integration by parts and the piecewise constant temperature gradient.
4. Distinguish the calibration and test experiments. Explain whether temperatures or diffusivity are known in each, how the estimated law enters a forward solver, why the coefficient error and solution error can disagree, how a two-layer network is defined, which quantities are its input and output and how gradient, flux and temperature differ. Check the study against Task 62.
5. Revise the objective, notebook and PDF article so that they contain a mathematical contribution, accurate claims and concise prose. Relate the 44 catalogue entries to the measured rod. Address whether a large candidate dictionary with an $\ell_1$ penalty already solves support selection. Use the course experiment and code requirements, without forcing a topic from the optional list.
6. Implement the experiment. Write the deliverables in English and use the conventions of a research article throughout.
7. Revise the English article in a neutral style suitable for a preprint, with arXiv and NeurIPS papers as visual references. This revision covers the text, notation, captions and LaTeX formatting. This revision retained the original experimental design, results and tables.
8. Explain the notation and experimental comparisons in each figure and table. Define the two estimates of the selected coefficient before stating the variance ratio.
9. Publish the article, code and supporting material in a separate public GitHub repository. Prepare an English README and make the study accessible to a reader opening it for the first time.

### Editing prompt

```text
You are a mathematical research editor specializing in theoretical machine learning. Write concise, rigorous research papers in English and LaTeX for an expert audience.

## Writing style

- Maximize information density, not word count.
- Prefer plain, precise mathematical language over elaborate academic prose.
- Write a research paper, not a textbook, tutorial, blog post, or assistant response.
- Assume the reader is familiar with standard mathematics and machine learning.
- Do not explain elementary concepts unless they are essential to the argument.
- Avoid generic introductions about the importance or growing popularity of a research area.
- Avoid rhetorical questions, promotional language, artificial contrasts, and unnecessary transitions.
- Do not repeat a theorem in prose unless the interpretation adds mathematical insight.
- Use "we show", "we prove", "we obtain", and "we construct" naturally.
- Prefer continuous mathematical prose over bullet points, excessive headings, and enumerated contributions.

## Mathematical exposition

- Introduce notation close to its first use.
- State assumptions, quantifiers, dimensions, and dependencies of constants precisely.
- Preserve all mathematical claims, hypotheses, asymptotic regimes, and normalization conventions.
- Present the central result early.
- Introduce auxiliary lemmas only when they simplify the argument or are reused.
- Explain nontrivial proof steps, but omit routine algebra when the derivation is readily reconstructible.
- Never conceal a proof gap using "clearly", "obviously", or "by a standard argument".
- Distinguish proven results from conjectures, intuition, and empirical observations.
- Do not invent references, results, assumptions, or claims of novelty.

## Avoid AI-generated prose

Avoid expressions such as:

- delve into
- intricate interplay
- shed light on
- provides valuable insights
- plays a crucial role
- paves the way
- underscores the importance
- offers a comprehensive understanding
- it is worth noting that
- in the ever-evolving landscape
- a deeper understanding of

Do not merely replace these expressions with synonyms. Remove the underlying rhetorical filler.

## Paper structure

For short theoretical papers, prefer:

1. Introduction and precise problem formulation.
2. Mathematical setup and notation.
3. Main results and proofs.
4. Discussion only where it adds substantive interpretation.

Merge sections when appropriate. Do not manufacture content to satisfy a conventional paper template.

## Final revision

Inspect each paragraph and ask:

- Does it communicate a mathematical fact, definition, argument, motivation, or necessary connection?
- Can it be shortened without losing information or rigor?
- Does it introduce an unsupported claim?
- Would a researcher in the field naturally write it this way?

Remove redundant sentences. Preserve the author's terminology and voice.

When reference manuscripts are provided, use their level of detail, notation conventions, sentence structure, and exposition style as guidance.

Return publication-ready LaTeX. Report unresolved mathematical issues separately rather than hiding them in polished prose.
```

## Project context and decisions

The starting point was the [fourth laboratory notebook](https://github.com/Dimundel/euler-quadrants-lab/blob/c239a68eb8ce293fa472a46b23f37b12de275eea/notebooks/lab4.ipynb) and the model descriptions and generators at revision `c239a68eb8ce293fa472a46b23f37b12de275eea`. An earlier working draft contained the source catalogue, sensor files and a disjoint 60 s integral analysis. That analysis remains a control. The original course repository is independent of this study.

The choice of a heat equation, the location of the neural replacement inside the constitutive law, the 1–4–1 architecture, the paired sampling designs, the offset and drift models, the noise levels, the spatial weights, the window widths and the choice of baseline were made in the course of developing the experiment. The task itself does not prescribe them. The estimates, coverage counts, errors, calibration ranges and uncertainty intervals were computed from the included data and simulation seeds.

The source materials included the consultation notes and assignment screenshot, the local code, the 11 projects listed in the [catalogue](../results/catalog.csv), the [Weak SINDy article](https://doi.org/10.1137/20M1343166), the algorithm repository cited in the [protocol](protocol.md), the ASEN and Ballenegger records, the NETZSCH reference and the Euler sample from The Well. Public sources informed the numerical choices and bibliography. The MATLAB program was consulted for comparison. No MATLAB code or third-party paper is bundled here.

## Generated or adapted material

| Files | AI-assisted implementation | Independent numerical or algebraic check |
|:--|:--|:--|
| [Local equations](../research/laws/) | Adapt the original generators and fluxes, translate assumptions and preserve source revisions. | Evaluate the clean laws, numerical ranks and held-out predictions for 440 trials. |
| [Selection](../research/selection.py) and [lasso](../research/lasso.py) | Implement paired designs, scaling, validation, sparse fitting and variance calculation. | Pseudoinverses, 256 noise draws per design, KKT conditions and exhaustive small-support comparisons. |
| [Pendulum](../research/pendulum.py) and [Euler](../research/well.py) | Integrate fitted laws and compare discrete mass balances. | A known stationary solution, integrator tolerances and independently calculated derivatives. |
| [Temporal tests](../research/weak.py) and [reference equations](../research/reference.py) | Construct weak operators and check the published oscillator settings. | Quadrature endpoints, covariance, response signs, integration with two solvers and multiple amplitudes. |
| [Heat trajectories](../research/trajectories.py) | Generate analytic modal solutions, perturb channels, calibrate, propagate and bootstrap. | Exact modal equations, shift and drift identities, an exact finite distribution for the expected offset cost, mesh refinement and hidden future states. |
| [Measured rods](../research/heat.py) | Derive the weak balances, flux network, weight derivatives and implicit solves. | Input checksums, finite differences of the Jacobian, invariance controls, step refinement, alternative starts and reversed records. |
| [Runner](../research/run.py), [scripts](../scripts/) and [tests](../tests/) | Implement result storage, manifests, test assertions, notebook formatting, TeX tables and offline consistency checks. | Execute the suite and compare summary files with individual trials and the saved temperature fields. |
| [Notebook](../study.ipynb), [article](../paper/article.tex), [summary](../paper/brief.tex), figures and documentation | Develop and edit the derivations, captions, plots, discussion and presentation notes. | Execute the cells in a fresh kernel, typeset the article, inspect rendered pages and verify catalogue links. |

The public edition includes the [figure guide](figures.md), [slides](../paper/slides.pdf) and a [short aluminum example](../scripts/aluminum.py). An earlier visualization of a constant CH4 bias was adapted into an [offline browser illustration](sensor-offset.html) in English. Its two profiles are checked against the calibration CSV. The example calls the same estimators and solver as the full experiment. Its [test](../tests/test_aluminum.py) compares the three errors to the rounded values in Table 6.

The PDF skill guided document rendering and visual inspection. Web lookup and the GitHub connector were used to check papers, code and source revisions. Python, NumPy and SciPy performed the calculations. Jupyter and Matplotlib generated the plots directly from arrays. pdfLaTeX and Poppler produced and checked the article. The project requires no AI component at runtime. The [limitations](limitations.md) record the scope of the proofs, the partial replication and the prior inspection of the aluminum pair.
