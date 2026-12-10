# # Getting Started with TransportMaps.jl
#
# This first tutorial fits a transport map from a standard normal reference to
# a two-dimensional Gaussian with correlated coordinates. We start with **defining the
# target** log-density, **fit the map**, and **draw samples** from the fitted distribution.
# The exact mean and covariance of the target provide a check on the fit.
# The [Introduction](introduction.md) covers the concepts and notation used here.
#
# ![Independent reference samples transformed into a correlated Gaussian target](samples.svg)
#
# ## Installation and Imports
#
# This tutorial requires TransportMaps.jl and [Distributions.jl](https://juliastats.org/Distributions.jl/stable/).
#
# ```julia
# using Pkg
# Pkg.add(["TransportMaps", "Distributions"])
# ```

using TransportMaps, Distributions, Statistics
using Random # hide
Random.seed!(1234) # hide
#md using Main.DocPlots: save_docplot # hide

# ## 1. Target Distribution
#
# The target is a two-dimensional Gaussian with zero mean, unit marginal variances,
# and correlation ``0.8``. A [`MapTargetDensity`](@ref) wraps its log-density.

gaussian = MvNormal(zeros(2), [1.0 0.8; 0.8 1.0])
target = MapTargetDensity(x -> logpdf(gaussian, x))
#md nothing # hide

# !!! tip "Target log-density"
#     The callable must return the **log** of the target density. It may be
#     unnormalized, which is useful for Bayesian posteriors.

# ## 2. Map Fitting
#
# We use a degree-one map in two dimensions. The default configuration uses
# a standard normal reference, a Hermite-based expansion, and softplus rectification.
# Gauss–Hermite quadrature approximates the fitting objective over the reference distribution.

M = PolynomialMap(2, 1)
quadrature = GaussHermiteWeights(2, M)
result = optimize!(M, target, quadrature)
#md nothing # hide

# [`optimize!`](@ref) updates `M` in place. The returned `result` contains the solver's
# convergence information. The fitted map can then generate new samples.

# ## 3. Sampling from the Fitted Distribution
#
# [`TransportMapDistribution`](@ref) wraps the fitted map and provides the
# standard Distributions.jl interface for sampling.

fitted = TransportMapDistribution(M)
target_samples = rand(fitted, 1_000)
#md nothing # hide

# `target_samples` is a ``2 \times 1000`` matrix with one sample per column.
# These are independent draws from the fitted approximation to the target.
# The wrapper uses the map's configured reference distribution and fitting direction.
#
# !!! note "Sample orientation"
#     Distributions.jl uses samples in columns. Map-level batch operations such as
#     `evaluate` and the map plotting functions use samples in rows.
#
# In the figure above, the fitted map stretches and tilts the reference cloud.
# The contours show the Gaussian target density.

# ## 4. Checking the Fit
#
# After fitting, we evaluate the map-induced `pdf` at ``x = [0, 0]``:

pdf(fitted, [0.0, 0.0])

# The fitted mean and covariance can be compared with the exact values from step 1.

mean(fitted)

# The mean of the fitted map is close to ``[0.0, 0.0]^\top``.

cov(fitted)

# Similarly, the covariance should be close to ``[1.0, 0.8; 0.8, 1.0]``. Polynomial and composed
# maps compute these moments by reference-space quadrature. The `quad` keyword
# selects the integration rule, as in `cov(fitted; quad = quadrature)`.
# [Transport Maps as Distributions](@ref) documents the full interface.
#
# For a separate check, we evaluate the [`variance_diagnostic`](@ref) on a new set of
# reference samples. Each row of `reference_samples` represents one draw.

reference_samples = randn(1_000, 2)
variance_diagnostic(M, target, reference_samples)

# For this target, the diagnostic should be close to zero, indicating little
# variation in the log-density ratio across the sampled reference points.

# ## Visualizing the Map
#
# The figure at the top of the page uses [`reference_target_plot`](@ref).
# The plotting functions require a [Makie](https://docs.makie.org/stable/)
# backend such as [CairoMakie](https://docs.makie.org/stable/explanations/backends/cairomakie).
#
# ```julia
# Pkg.add("CairoMakie")
# ```
#
# The plot shows the reference draws on the left and the transformed samples
# over the target density contours on the right.

using CairoMakie
using LaTeXStrings #hide
set_theme!(transportmap_theme()) # hide
#md save_docplot("samples.svg") do # hide
fig = reference_target_plot(M, reference_samples; density = target)
#md     fig # hide
#md end # hide

# [`mappingplot`](@ref) shows the transformation itself by mapping a regular grid.
# The shear in the transformed grid reflects the correlation in the target.

grid = range(-2, 2; length = 100)
#md save_docplot("mapping.svg") do # hide
fig, ax, plt = mappingplot(
    M, (grid, grid); gridlines = 9,
    axis = (; xlabel = L"x_1", ylabel = L"x_2", aspect = DataAspect()),
    figure = (; size = (400, 500))
)
#md     fig # hide
#md end # hide
# ![Regular reference grid transformed by the fitted Gaussian map](mapping.svg)
#
