# # Composing Maps
#
# Use [`ComposedMap`](@ref) to combine fixed coordinate transformations and fitted
# maps, then evaluate, invert, or compute densities for the full composition.
#
# For maps ``T_1,\ldots,T_K`` with compatible domains, define intermediate
# coordinates ``u_0=z`` and ``u_k=T_k(u_{k-1})``. The composition is
#
# ```math
# C=T_K\circ\cdots\circ T_1,\qquad
# C(z)=T_K(\cdots T_1(z)),\qquad
# C^{-1}=T_1^{-1}\circ\cdots\circ T_K^{-1}.
# ```
#
# Write ``\mathbf{J}_C(z)`` for the Jacobian matrix of ``C``, whose entries are
#
# ```math
# [\mathbf{J}_C(z)]_{ij}=\frac{\partial C_i}{\partial z_j}(z).
# ```
#
# The chain rule gives its log absolute determinant:
#
# ```math
# \log|\det \mathbf{J}_C(z)|=
# \sum_{k=1}^K\log|\det \mathbf{J}_{T_k}(u_{k-1})|.
# ```
#
# Each determinant is evaluated at its layer's input. Composing lower
# triangular maps with positive diagonal derivatives preserves these properties.
# For a reference-to-target map and reference density ``\rho``, the resulting
# target density satisfies
#
# ```math
# \log q(C(z))=\log\rho(z)-\log|\det \mathbf{J}_C(z)|.
# ```
#
# ## Constructing and Evaluating a Composition
#
# Use Julia's composition operator `∘` to combine maps in mathematical order:
# `A ∘ B` applies `B` first, then `A`. Enter `∘` by typing `\circ` followed by
# Tab in the Julia REPL or an editor with Julia completions.
#
# Construct the layers separately, then combine them. This example represents
# a target-to-reference map, so set the polynomial layer's direction before
# composing:

#md using TransportMaps, Distributions # hide

linear = LinearMap([1.0, -1.0], [2.0, 3.0])
correction = PolynomialMap(2, 2)
correction.forwarddirection = :reference
C = correction ∘ linear

x = [0.2, -0.4]
z = evaluate(C, x)          # correction(linear(x))
x_recovered = inverse(C, z) # inverse layers in reverse order
#md nothing # hide

#md using TransportMaps, Distributions # hide

linear = LinearMap([1.0, -1.0], [2.0, 3.0])
correction = PolynomialMap(2, 2)
correction.forwarddirection = :reference
C = correction ∘ linear

x = [0.2, -0.4]
z = evaluate(C, x)          # correction(linear(x))
x_recovered = inverse(C, z) # inverse layers in reverse order
#md nothing # hide

# The equivalent constructor is `ComposedMap(linear, correction)`: constructor
# arguments follow **evaluation order**, with the first map applied first.
# More generally, `A ∘ B ∘ C` is equivalent to `ComposedMap(C, B, A)`.
# The operator infers direction and reference from the supplied maps; use
# `ComposedMap` to set these keywords explicitly, as shown below.
#
# The constructors for `ComposedMap` only initialize the maps, they do not change or optimize the maps.
# Fitting polynomial layers separately is done using the procedures in [Optimization](@ref "Optimization of the Map Coefficients").
# `ComposedMap` uses the supplied layers and their current parameters.
#
# Tuples, vectors, and nested compositions of maps are also accepted in `ComposedMap`. For example, the following are equivalent:
# `ComposedMap((linear, correction))`, `ComposedMap([linear, correction])`, and
# `ComposedMap(ComposedMap(linear), correction)`.
# Nested compositions are flattened automatically. `C.layers` then contains the
# individual maps in evaluation order. For example, if a new map is composed out of an existing composition, the new composition will contain the original layers, not the nested composition:

#md using TransportMaps, Distributions # hide

println(length(C.layers))
C_new = C ∘ linear
println(length(C_new.layers))
#md nothing # hide

# The new map has three layes, even though only two maps were used for its construction.
#
# When constructing a `ComposedMap` the map's direction and reference are resolved once from the original constructor
# arguments, also preserving explicit settings on nested compositions.
# Obviously, layers must have matching dimensions and compatible supports in order to be composed.
#
# ## Fixed Coordinate Transformations
#
# The following maps can be used as fixed layers alongside fitted polynomial maps:
#
# | Map | Forward transformation | Typical use |
# |:--|:--|:--|
# | [`LinearMap`](@ref) | ``z_i=(x_i-\mu_i)/\sigma_i`` | Componentwise centering and scaling |
# | [`LaplaceMap`](@ref) | ``z=L^{-1}(x-\mu)`` | Whitening with a full covariance or a Laplace approximation |
# | [`MarginalMap`](@ref) | ``x_i=F_i^{-1}(G(z_i))`` | Transformation for independent continuous marginals |
#
# ### LinearMap and LaplaceMap
#
# `LinearMap` accepts means and standard deviations directly, as above, or
# estimates them from samples. `LaplaceMap` also accounts for correlations:

samples = [0.5 1.0; 1.5 -0.5; 2.0 0.5; 3.0 1.5; 2.5 -1.0]
standardization = LinearMap(samples)
whitening = LaplaceMap(samples)
whitened_map = correction ∘ whitening
#md nothing # hide

# `LaplaceMap(target, initial_point)` instead finds the mode of a
# `MapTargetDensity` and estimates covariance from its log-density Hessian.
# For an unnormalized target ``\bar\pi``, the Laplace approximation is
#
# ```math
# \widehat\mu=\operatorname*{arg\,max}_x\log\bar\pi(x),\qquad
# H=-\nabla_x^2\log\bar\pi(\widehat\mu),\qquad
# \pi_{\mathrm{Laplace}}(x)=\mathcal{N}(x;\widehat\mu,H^{-1}).
# ```
#
# The Hessian ``H`` must be positive definite at the fitted mode. Factoring
# ``H^{-1}=LL^{\mathsf T}`` gives the forward whitening map
# ``z=L^{-1}(x-\widehat\mu)``. The target's normalizing constant is not needed.
# For example, the following Gaussian target has mode ``(1,-0.5)`` and
# covariance ``\operatorname{diag}(1,4)``, so its Laplace approximation is exact:

target = MapTargetDensity(x -> -(x[1] - 1)^2 / 2 - (x[2] + 0.5)^2 / 8)
density_whitening = LaplaceMap(target, [0.0, 0.0])
laplace_chain = correction ∘ density_whitening
#md nothing # hide

# Both maps standardize in their forward direction; `inverse` returns to the
# original coordinates. Standardization alone need not make a non-Gaussian
# density Gaussian.
#
# ### MarginalMap
#
# [`MarginalMap`](@ref) accepts a vector of independent continuous marginals. For
# their CDFs ``F_i`` and reference CDF ``G``, it evaluates
# ``P_i(z_i)=F_i^{-1}(G(z_i))``. Its inverse transforms physical (prior)
# coordinates to reference coordinates:

prior = MarginalMap([LogNormal(0.3, 0.7), Uniform(0.4, 1.2)])
physical_point = evaluate(prior, [0.0, 0.0])
reference_point = inverse(prior, physical_point)
#md nothing # hide

# The default reference is `Normal()`. Choose a different continuous univariate
# reference with the keyword; it is repeated independently in every dimension:

uniform_prior = MarginalMap(
    [LogNormal(0.3, 0.7), Uniform(0.4, 1.2)];
    reference = Uniform(0, 1)
)
#md nothing # hide

# To combine a reference-space correction ``T`` with the marginal map
# ``P``, apply the correction first, then the marginal transformation.
# Here a separate correction uses `:target`, the default direction of a new
# `PolynomialMap`, to agree with the prior map:

target_correction = PolynomialMap(2, 2)
physical_map = prior ∘ target_correction
parameters = evaluate(physical_map, [0.0, 0.0])
#md nothing # hide

# The correction's output must lie within the marginal map's reference support.
# In particular, a bounded reference requires a correction that preserves that
# support. Out-of-support inputs to `ComposedMap` throw `DomainError`.
#
# In Bayesian inference, transforming a physical posterior through an exact
# marginal (prior) map absorbs the prior and its Jacobian into the reference density:
#
# ```math
# \pi(x| y)\propto \mathcal{L}(y| x)\,\pi_0(x),\qquad
# \widetilde\pi(z| y)\propto \mathcal{L}(y| P(z))\,\rho(z).
# ```
#
# See [BOD: Bayesian Inference](@ref)
# for fitting in these coordinates and evaluating densities in physical parameters.
#
# ## Direction and Density Evaluation
#
# [`forwarddirection`](@ref) specifies the endpoints of the **whole** composition:
#
# - `:reference`: target to reference; sampling uses `inverse`.
# - `:target`: reference to target; sampling uses `evaluate`.
#
# Use `forwarddirection(map)` to inspect a map's direction, including fixed
# linear maps and inverse wrappers. Note that the function reports the direction of `evaluate`.
# `forwarddirection(InverseMap(C))` then reports the opposite
# direction of its wrapped map.
#
# If the direction is omitted, directions are inferred
# from layer metadata and must agree. If no layer supplies a direction, inverse
# layers supply the opposite of their wrapped maps' direction; other linear-only
# chains default to `:reference`.
# If necessary, composing maps with conflicting directions can be constructed using
# an explicit `ComposedMap` constructor with a `forwarddirection` keyword.
#
# The reference density is taken from the last layer with reference metadata
# for `:reference`, or the first such layer for `:target`. If no layer supplies
# a reference, inverse layers can supply their wrapped maps' reference.
# Linear-only chains use a product standard normal. These settings are fixed
# at construction; later changes to a layer's direction or reference do not
# affect the composition.
# Set the reference explicitly when needed:

C_with_reference = ComposedMap(
    correction ∘ linear;
    forwarddirection = :reference, reference = Normal()
)
#md nothing # hide

# As with other maps, the composition can be wrapped in [`TransportMapDistribution`](@ref) to evaluate the
# fitted density in target coordinates. Its `pdf` and `logpdf` methods include
# the Jacobian determinant of the full composition.

map_distribution = TransportMapDistribution(C)
density = pdf(map_distribution, x)
log_density = logpdf(map_distribution, x)

#
# When density evaluation inverts a bounded polynomial or marginal layer,
# points outside its image have zero density, including through inverse wrappers.
# Distribution construction also validates wrapped layers, such as rejecting
# a linear map with a zero scale.

# `jacobian` returns the forward determinant, and
# `logabsdetjacobian` accumulates layer log-determinants:

determinant = jacobian(C, x)
log_determinant = logabsdetjacobian(C, x)
#md nothing # hide

# These operations also accept matrices of row-wise points. `pullback(C, x)`
# follows the package convention and is an alias for `pdf(C, x)`.
# `pushforward(C, target, z)` evaluates a supplied target density in reference
# coordinates, including the change-of-variables Jacobian.
#
# ## Adding a Fitted Correction
#
# For an existing reference-to-target map ``T``, a new reference-space
# correction ``Q`` acts before the old map: ``T_{\mathrm{new}}=T\circ Q``.
# With both maps directed toward the target, write:
#
# ```julia
# T_new = T ∘ Q
# ```
#
# This stores `Q` followed by the individual layers of `T`. Note that the maps themselves are shared,
# so changing a fitted layer's parameters affects every composition using it.
#
# For a target-to-reference map ``S``, apply a reference-directed correction
# ``R`` after it:
#
# ```julia
# S_new = R ∘ S
# ```
#
# The [Beam: Sequential Inference with Composed Maps](@ref)
# example shows how to fit these corrections and visualize successive posteriors.
