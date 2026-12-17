# # Adaptive Transport Maps
#
# A key challenge in constructing transport maps is choosing the appropriate parameterization,
# specifically the multi-index set that defines which polynomial terms to include in the expansion.
# While fixed parameterizations like total order, no-mixed terms, or diagonal maps (see [Choosing a Map Parameterization](@ref))
# can work well in many cases, they may not be optimal for all target distributions.
#
# Adaptive transport maps address this limitation by automatically selecting the most relevant
# polynomial terms through a greedy enrichment strategy. This approach is particularly useful when:
# - The structure of the target distribution is unknown a priori
# - Computational resources are limited and a sparse representation is desired
# - High-dimensional problems require careful selection of interaction terms

# ## Theory
#
# The adaptive transport map (ATM) algorithm was introduced by [baptista2023](@cite) and provides
# a principled approach to construct sparse, triangular transport maps by adaptively enriching
# the multi-index set based on gradient information.

# ### Greedy Multi-Index Selection
#
# Given a triangular transport map with components ``T^k: \mathbb{R}^k \to \mathbb{R}`` for ``k=1,\ldots,d``,
# each component is parameterized by a polynomial expansion:
# ```math
# T^k(z_1, \ldots, z_k; \boldsymbol{a}) = f(z_1, \ldots, z_{k-1}, 0; \boldsymbol{a}) + \int_0^{z_k} g\left(\partial_k f(z_1, \ldots, z_{k-1}, \xi; \boldsymbol{a})\right) d\xi
# ```
# where ``f`` is a multivariate polynomial:
# ```math
# f(z_1, \ldots, z_k; \boldsymbol{a}) = \sum_{\alpha \in \mathcal{A}_k} a_\alpha \Psi_\alpha(z_1, \ldots, z_k)
# ```
# Here, ``\mathcal{A}_k`` is the multi-index set that determines which terms are included.

# The ATM algorithm starts with a minimal multi-index set (typically containing only the constant term)
# and iteratively adds terms that maximize the improvement in the objective function.
# At each iteration ``t``, given the current multi-index set ``\mathcal{A}_t``, the algorithm:
#
# 1. Identifies candidate terms from the **reduced margin** of ``\mathcal{A}_t``:
#
#    ```math
#    \mathcal{A}_{\mathrm{RM}}(\mathcal{A}_t) = \{\alpha \notin \mathcal{A}_t : \alpha - e_i \in \mathcal{A}_t \text{ for all } i \text{ with } \alpha_i > 0\}
#    ```
#
#    where ``e_i`` is the ``i``-th standard basis vector.
# 2. For each candidate ``\alpha \in \mathcal{A}_{\mathrm{RM}}(\mathcal{A}_t)``, evaluates the gradient of the objective
#    with respect to the coefficient ``a_\alpha`` (initialized to zero).
# 3. Selects the candidate with the largest absolute gradient value:
#
#    ```math
#    \alpha^+ = \arg\max_{\alpha \in \mathcal{A}_{\mathrm{RM}}(\mathcal{A}_t)} \left|\frac{\partial J}{\partial a_\alpha}\right|
#    ```
# 4. Updates the multi-index set: ``\mathcal{A}_{t+1} = \mathcal{A}_t \cup \{\alpha^+\}`` and optimizes all coefficients.

# The gradient ranks candidate terms by the local sensitivity of the objective
# to each new coefficient. The algorithm adds one term at a time.

# ### Cross-Validation for Model Selection
#
# The number of terms determines the complexity of the map. Too few terms can
# miss structure in the data, while too many can overfit the training samples.
#
# To address this, the ATM implementation supports **k-fold cross-validation**. The algorithm:
# 1. Splits the data into ``k`` folds
# 2. For each fold, trains the map on ``k-1`` folds and validates on the remaining fold
# 3. Tracks both training and validation objectives at each iteration
# 4. Selects the number of terms that minimizes the average validation objective across folds

# This approach provides a data-driven way to balance model complexity and generalization performance.

# ## Usage in TransportMaps.jl
#
# The `optimize_adaptive_transportmap` function provides interfaces for constructing adaptive transport maps
# from either samples or a known density function.

# ### Adaptive Maps from Samples
#
# Use a train-test split to monitor overfitting. By default, 20% of the samples
# are held out. Set `test_fraction = 0.0` to fit on all samples. In that case,
# the history stores `0.0` placeholders for the test objectives.
#
# ```julia
# M, histories = optimize_adaptive_transportmap(samples, maxterms; test_fraction = 0.2)
# ```
#
# For automatic model selection, use k-fold cross-validation. This implementation is based
# on the original algorithm proposed in [baptista2023](@cite):
# ```julia
# M, fold_histories, selected_terms, selected_folds =
#     optimize_adaptive_transportmap(samples, maxterms, k_folds)
# ```

# Each row of `samples` is one sample. Each entry in `maxterms` limits the
# number of terms in one component, including its initial terms. The train-test
# fit grows each component to that size. Cross-validation can select a smaller
# term set.
#
# The additional positional arguments are `lm=LinearMap(samples)`,
# `reference=Normal()`, `rectifier=Softplus()`, and `basis=_default_basis(reference)`,
# in that order. As in `PolynomialMap`, the basis defaults to `LinearizedHermiteBasis()`
# for normal references, `LegendreBasis()` for `Uniform(-1, 1)`, and
# `ShiftedLegendreBasis()` for `Uniform(0, 1)`. For example:
# ```julia
# M, histories = optimize_adaptive_transportmap(samples, maxterms, LinearMap(samples), Normal(2, 3))
# ```
# `optimizer` and `options` are keyword arguments. Uniform references use `IPNewton()`
# by default and require at least two terms per component for an initial affine map.
# Each candidate receives a support-constrained trial fit, and the algorithm keeps
# the candidate with the lowest training objective. This lets terms that shift the
# conditional support compete even when their objective gradient is zero.
# Their histories begin with this two-term model, so read the number of terms from
# `size(history.terms[iteration], 1)`. See
# [`optimize_adaptive_transportmap`](@ref) for the full interface.
#
# The k-fold version returns:
# - `M`: The final composed transport map trained on all data with the selected number of terms
# - `fold_histories`: Optimization histories for each component and fold
# - `selected_terms`: Number of terms selected for each component based on cross-validation
# - `selected_folds`: For each component, the fold with the lowest test objective
#   at the selected term count. Its term set is refitted on all samples.

# !!! example "Example from Samples"
#     See [Banana: Adaptive Map from Samples](@ref) for a worked example.

# ### Adaptive Maps from Density
#
# Fit an adaptive map from a callable target log-density using quadrature.
# At each step, the algorithm considers candidate terms across all components.
# ```julia
# M, history = optimize_adaptive_transportmap(target, quadrature, maxterms;
#     validation = validation_quadrature)
# ```

# Wrap the log-density in `MapTargetDensity`. The term budget `maxterms` counts
# all coefficients across the map, including those in `initial_map`. By default,
# the initial map has one constant term per component. The keyword defaults
# are `reference=Normal()`, `rectifier=Softplus()`, and `basis=_default_basis(reference)`.
# Use `optimizer` and `options` to configure the solver. If you supply an
# `initial_map`, the fit uses its reference and basis. Choose quadrature
# points and weights that integrate against the selected reference.
#
# Both sample-based and density-based `TransportMapDistribution` fitting constructors
# accept `reference` and `basis` keywords, with the same defaults for adaptive and fixed maps.
#
# The algorithm selects the map with the lowest validation KL objective
# when you pass `validation`. Otherwise it selects the map with the lowest
# training objective, including any regularization.

# The returned [`MapOptimizationResult`](@ref) contains:
# - `maps`: Array of maps at each iteration
# - `train_objectives`: Training objective at each iteration
# - `test_objectives`: Validation KL objectives, or `NaN` placeholders without a validation rule
# - `gradients`: Gradient metrics for all candidates at each iteration

# !!! example "Example from Density"
#     See [Cubic: Adaptive Map from Density](@ref) for a worked example.

# ## References
#
# The implementation of adaptive transport maps is based on the work by Baptista et al.:
#
# - Baptista, R., Marzouk, Y., & Zahm, O. (2023). On the Representation and Learning of Monotone Triangular Transport Maps. *Foundations of Computational Mathematics*. <https://doi.org/10.1007/s10208-023-09630-x>
# - Matlab implementation of the original ATM algorithm: <https://github.com/baptistar/ATM>
