# # Banana: Map from Samples

#==

This example Fits a polynomial transport map to samples from a banana distribution. The
fitted map lets you draw new samples and estimate the target density from
the observations.

==#

using TransportMaps
using Distributions
using Optim
using CairoMakie
using LaTeXStrings
set_theme!(transportmap_theme()) # hide
#md using Main.DocPlots: save_docplot # hide
using Statistics

#md using Random # hide
#md Random.seed!(123) # hide
#md nothing # hide

# ## Generate target samples
#
# The target density is
#
# ```math
# \pi(x_1, x_2) = \phi(x_1)\,\phi(x_2 - x_1^2),
# ```
#
# where ``\phi`` is the standard normal density. To sample from this density,
# draw independent standard normal variables ``u_1,u_2`` and set
# ``x_1=u_1`` and ``x_2=u_1^2+u_2``.

function generate_banana_samples(number_samples)
    latent_samples = randn(number_samples, 2)
    return hcat(
        latent_samples[:, 1],
        latent_samples[:, 1] .^ 2 .+ latent_samples[:, 2],
    )
end
#md nothing # hide

# Generate 1,000 training samples and initialize a [`LinearMap`](@ref) to
# standardize them.
target_samples = generate_banana_samples(1_000)
linear_map = LinearMap(target_samples)

# ## Standard-normal reference
#
# Fitting from samples gives a map ``S`` from target space to reference space.
# Use [`evaluate`](@ref) to map target samples to the reference and [`inverse`](@ref)
# to map reference draws back to the target. During fitting, the linear map
# standardizes the data. In the composition `normal_map ∘ linear_map`, the linear
# map is applied first. This is because the samples are in target space, so the linear map must be applied before the polynomial map.

normal_map = PolynomialMap(2, 2, Normal(), Softplus())
normal_result = optimize!(normal_map, target_samples, linear_map)
normal_composed_map = normal_map ∘ linear_map

# To check the fit, map a fresh set of target samples into reference space.
# The mean and standard deviation of each coordinate should be close to 0 and 1,
# respectively.
validation_samples = generate_banana_samples(1_000)
normal_validation_samples = evaluate(normal_composed_map, validation_samples)

println(
    "Mapped normal-reference mean: ",
    vec(mean(normal_validation_samples; dims = 1)),
)
println(
    "Mapped normal-reference std:  ",
    vec(std(normal_validation_samples; dims = 1)),
)

# ## Uniform reference
#
# Use a shifted Legendre basis for the uniform reference. The optimizer
# constrains the mapped training samples to lie inside the unit square.

uniform_distribution = Uniform(0, 1)
uniform_map = PolynomialMap(
    2,
    5,
    uniform_distribution,
    Softplus(),
    ShiftedLegendreBasis(),
)
uniform_result = optimize!(
    uniform_map,
    target_samples,
    linear_map;
    options = Optim.Options(iterations = 120, x_abstol = 1.0e-7),
)
uniform_composed_map = uniform_map ∘ linear_map

# Map the same validation samples into the uniform reference space and
# compare their means and standard deviations with those of `Uniform(0, 1)`.
uniform_validation_samples = evaluate(uniform_composed_map, validation_samples)

println(
    "Mapped uniform-reference mean: ",
    vec(mean(uniform_validation_samples; dims = 1)),
)
println(
    "Mapped uniform-reference std:  ",
    vec(std(uniform_validation_samples; dims = 1)),
)

# ## Use the fitted distributions
#
# Wrap each [`ComposedMap`](@ref) in [`TransportMapDistribution`](@ref) to include
# the linear standardization. The wrapper uses the inverse map to draw samples
# from the fitted target distribution.

normal_approximation = TransportMapDistribution(normal_composed_map)
uniform_approximation = TransportMapDistribution(uniform_composed_map)
new_target_samples = rand(normal_approximation, 1_000)
#md nothing # hide

# `new_target_samples` contains samples in columns, following Distributions.jl.
# In `validation_samples`, each row is a sample. Use `permutedims` to put the
# samples in columns before passing them to `logpdf`.

normal_logdensities = logpdf(normal_approximation, permutedims(validation_samples))
uniform_logdensities = logpdf(uniform_approximation, permutedims(validation_samples))
#md nothing # hide

# Compute the mean and covariance of the fitted target distribution.

println("Fitted target mean: ", mean(normal_approximation))
println("Fitted target covariance: ", cov(normal_approximation))

# Polynomial and composed maps compute these moments by quadrature. The
# [distribution API](../api/distributions.md) describes the `quad` keyword and
# the other available statistics.

# ## Target/reference comparison

#==
Each figure shows the validation samples after applying `evaluate` on the left
and in their original target coordinates on the right. The contours on the
right show the fitted [`pullback`](@ref) density.

```math
\pi(\boldsymbol{x}) \approx \rho(S(\boldsymbol{x})) | \det \nabla S(\boldsymbol{x}) |.
```

==#

x₁ = range(-4, 4, length = 120)
x₂ = range(-3.5, 7, length = 120)

#md save_docplot("banana-samples-normal-reference.svg") do # hide
normal_comparison = reference_target_plot(
    normal_composed_map, validation_samples;
    xgrid = x₁, ygrid = x₂,
    reference_axis = (; limits = ((-4, 4), (-4, 4))),
    figure = (; size = (600, 400)),
)
#md     normal_comparison # hide
#md end # hide
# ![Sample-based banana map to a standard-normal reference](banana-samples-normal-reference.svg)

#md save_docplot("banana-samples-uniform-reference.svg") do # hide
uniform_comparison = reference_target_plot(
    uniform_composed_map, validation_samples;
    xgrid = x₁, ygrid = x₂,
    reference_axis = (; limits = ((0, 1), (0, 1))),
    figure = (; size = (600, 400)),
)
#md     uniform_comparison # hide
#md end # hide
# ![Sample-based banana map to a uniform reference](banana-samples-uniform-reference.svg)

# The mapped samples form a roughly circular cloud for the standard normal
# reference and spread across the unit square for the uniform reference.
