# Introduction

A transport map relates two probability distributions through a deterministic
transformation [marzouk2016](@cite). For example, a linear map can transform
independent standard normal variables into a Gaussian vector with a
prescribed covariance matrix.

TransportMaps.jl uses invertible triangular maps to approximate multivariate
distributions. Users can fit a map to a target density known up to a
normalizing constant or to samples from the target distribution. Both
approaches yield an approximation from which independent samples can be
drawn and whose density can be evaluated. For a tutorial on triangular
transport maps, see [ramgraber2025](@cite).

## Reference and target distributions

Let ``\rho`` and ``\pi`` denote the reference and target probability densities
in ``d`` dimensions, respectively. A common choice for ``\rho`` is a product
of standard normal densities. A differentiable, invertible map
``T:\mathcal{D}_{Z}\to\mathcal{D}_{X}`` transports the reference distribution
to the target distribution if

```math
\boldsymbol{Z}\sim\rho,
\qquad \boldsymbol{X}=T(\boldsymbol{Z})\sim\pi.
```

The distribution of ``T(\boldsymbol{Z})`` is the *pushforward* of the
reference distribution under ``T``. We denote its density by ``T_{\#}\rho``.
The change-of-variables formula gives

```math
(T_{\#}\rho)(\boldsymbol{x})
=\rho\!\left(T^{-1}(\boldsymbol{x})\right)
 \left|\det\nabla T^{-1}(\boldsymbol{x})\right|.
```

Here ``\nabla T^{-1}`` denotes the Jacobian of the inverse map. For an exact
transport, ``T_{\#}\rho=\pi``. With a finite number of coefficients, the fitted
map generally approximates the target. Applying the map to independent
reference samples thus yields independent samples from the approximation.

In one dimension, the increasing map assigns the same cumulative probability
to ``z`` and ``T(z)``. In terms of the cumulative distribution functions
``F_\rho`` and ``F_\pi``, this gives

```math
T(z)=F_{\pi}^{-1}\!\left(F_{\rho}(z)\right).
```

For a uniform reference on ``(0,1)``, ``F_\rho(z)=z`` and the transformation
reduces to inverse-CDF sampling. The [CDF estimation example](@ref "CDF Estimation (1D)")
illustrates this relation.

## Monotone triangular maps

The Knothe–Rosenblatt rearrangement [rosenblatt1952, knothe1957](@cite)
extends this construction to several dimensions. For a product reference,
the first component transforms ``z_1`` according to the first marginal of
the target. The second transforms ``z_2`` according to the conditional
distribution of ``X_2`` given ``X_1=x_1``. Proceeding in this order yields
a lower-triangular map of the form

```math
T(\boldsymbol{z})=
\begin{pmatrix}
T^1(z_1)\\
T^2(z_1,z_2)\\
\vdots\\
T^d(z_1,\ldots,z_d)
\end{pmatrix},
\qquad \partial_k T^k>0.
```

For a fixed ordering of the variables and continuous, strictly positive
densities on their respective domains, each component ``T^k`` is strictly
increasing in its last argument [marzouk2016](@cite). Inverting the map
therefore amounts to solving a sequence of scalar equations. Once
``T^1(z_1)=x_1`` has been solved for ``z_1``, the only unknown in
``T^2(z_1,z_2)=x_2`` is ``z_2``. Strict monotonicity ensures uniqueness
within the range of each component. For a global inverse, these ranges
must also cover the corresponding conditional supports of the target.

Since the Jacobian of ``T`` is lower triangular, its determinant and
log-determinant depend only on the diagonal entries.

```math
\det\nabla T(\boldsymbol{z})
=\prod_{k=1}^{d}\partial_k T^k(z_1,\ldots,z_k),
\qquad
\log\det\nabla T(\boldsymbol{z})
=\sum_{k=1}^{d}\log\partial_k T^k(z_1,\ldots,z_k).
```

### Polynomial parameterization and rectification

TransportMaps.jl uses the integrated rectifier representation of
[baptista2023](@cite). With ``\boldsymbol{z}_{1:k}=(z_1,\ldots,z_k)``
and coefficient vector ``\boldsymbol{a}_k``, component ``k`` takes the form

```math
T^k(\boldsymbol{z}_{1:k};\boldsymbol{a}_k)
=f_k(\boldsymbol{z}_{1:k-1},0;\boldsymbol{a}_k)
+\int_0^{z_k}
 g\!\left(\partial_k f_k(\boldsymbol{z}_{1:k-1},\xi;\boldsymbol{a}_k)\right)
 \,\mathrm{d}\xi,
```

where ``g`` is a strictly positive rectifier, such as the softplus function.
The first term determines the value of the component at ``z_k=0``. The
integrand determines its slope, ``\partial_k T^k=g(\partial_k f_k)>0``.
The [map parameterization manual](@ref "Choosing a Map Parameterization")
describes the available rectifiers.

Each function ``f_k`` is a finite expansion in products of univariate
[basis functions](@ref "Basis Functions"),

```math
f_k(\boldsymbol{z}_{1:k};\boldsymbol{a}_k)
=\sum_{\boldsymbol{\alpha}\in\mathcal{A}_k}
 a_{k,\boldsymbol{\alpha}}\Psi_{\boldsymbol{\alpha}}(\boldsymbol{z}_{1:k}),
\qquad
\Psi_{\boldsymbol{\alpha}}(\boldsymbol{z}_{1:k})
=\prod_{j=1}^{k}\psi_{\alpha_j}(z_j).
```

The multi-index set ``\mathcal{A}_k`` specifies which variables and
interactions enter the expansion. For example, the index ``(1,1)`` in
the second component includes the product ``\psi_1(z_1)\psi_1(z_2)``.
Users can prescribe the index sets or allow the algorithm to select terms
during fitting, as described in [Adaptive Transport Maps](@ref).

Both fitting approaches use this representation. We write
``T(\boldsymbol{a},\boldsymbol{z})``, where ``\boldsymbol{a}`` collects the
coefficients of all components.

## Bayesian inference from a target density

For a Bayesian inverse problem, the target is the posterior distribution
of the model parameters ``\boldsymbol{x}=\boldsymbol{\theta}`` given the
observations ``\boldsymbol{D}``. With likelihood ``\mathcal{L}`` and prior
density ``p``, Bayes' theorem gives

```math
\widetilde{\pi}(\boldsymbol{\theta})
=\mathcal{L}(\boldsymbol{D}\mid\boldsymbol{\theta})p(\boldsymbol{\theta}),
\qquad
\pi(\boldsymbol{\theta})
=\frac{\widetilde{\pi}(\boldsymbol{\theta})}{p(\boldsymbol{D})},
\qquad
p(\boldsymbol{D})=\int\widetilde{\pi}(\boldsymbol{\theta})\,\mathrm{d}\boldsymbol{\theta}.
```

The evidence ``p(\boldsymbol{D})`` is generally unknown. To fit the map
``T``, TransportMaps.jl minimizes the reverse Kullback–Leibler (KL)
divergence between the pushforward and the posterior [marzouk2016](@cite),

```math
\mathcal{D}_{\mathrm{KL}}(T_{\#}\rho\,\|\,\pi)
=\mathbb{E}_{\rho}\!\left[
 \log\rho(\boldsymbol{Z})
 -\log\pi\!\left(T(\boldsymbol{a},\boldsymbol{Z})\right)
 -\log\left|\det\nabla T(\boldsymbol{a},\boldsymbol{Z})\right|
\right].
```

Substituting ``\log\pi=\log\widetilde{\pi}-\log p(\boldsymbol{D})`` shows
that the evidence contributes an additive constant. The reference
log-density is also independent of the coefficients. Omitting both terms
yields the equivalent minimization objective

```math
J(\boldsymbol{a})
=\mathbb{E}_{\rho}\!\left[
 -\log\widetilde{\pi}\!\left(T(\boldsymbol{a},\boldsymbol{Z})\right)
 -\log\left|\det\nabla T(\boldsymbol{a},\boldsymbol{Z})\right|
\right].
```

TransportMaps.jl approximates the expectation by quadrature with respect
to the reference distribution. For nodes ``\boldsymbol{z}_{q,i}`` and
weights ``w_{q,i}``, the coefficients solve the discrete optimization problem

```math
\boldsymbol{a}^{\star}_N\in\operatorname*{arg\,min}_{\boldsymbol{a}}
\sum_{i=1}^{N}w_{q,i}\left[
 -\log\widetilde{\pi}\!\left(T(\boldsymbol{a},\boldsymbol{z}_{q,i})\right)
 -\log\left|\det\nabla T(\boldsymbol{a},\boldsymbol{z}_{q,i})\right|
\right].
```

The target enters the objective through its **unnormalized log-density** at
the transformed quadrature points.

Gradient-based methods also require derivatives of the log-density at these points.
In Bayesian inference, this may involve differentiating the forward model
in the likelihood. The objective is generally nonconvex in the coefficients.
The manuals on [quadrature](@ref "Quadrature Methods") and
[optimization](@ref "Optimization of the Map Coefficients") describe the
available integration rules, solvers, and regularization options.

In TransportMaps.jl, [`MapTargetDensity`](@ref) wraps the unnormalized
log-density and supports gradient evaluation through either automatic
differentiation or explicitly provided gradients.

## Learning a map from samples

Given samples ``\{\boldsymbol{x}_i\}_{i=1}^{N}`` from the target distribution,
TransportMaps.jl fits a map ``S:\mathcal{D}_{X}\to\mathcal{D}_{Z}`` from
the target to the reference. For an exact transport ``T``, the inverse
``S=T^{-1}`` satisfies ``S_{\#}\pi=\rho``.

The fitting criterion is the KL divergence
``\mathcal{D}_{\mathrm{KL}}(S_{\#}\pi\,\|\,\rho)``. In target coordinates,
the expectation is now taken with respect to ``\pi``. Replacing it by a sample
average and omitting the term independent of the coefficients yields the
empirical objective [marzouk2016, baptista2023](@cite)

```math
J_{\mathrm{samples}}(\boldsymbol{a})
=-\frac{1}{N}\sum_{i=1}^{N}\left[
 \log\rho\!\left(S(\boldsymbol{a},\boldsymbol{x}_i)\right)
 +\log\left|\det\nabla S(\boldsymbol{a},\boldsymbol{x}_i)\right|
\right].
```

The target enters this objective only through the samples. For a product
reference, the log-density and the log-determinant both decompose into
sums over the components of ``S``. Each component can thus be fitted
independently.

By the change-of-variables formula, a map ``S`` that is bijective between
the target and reference domains defines the normalized density

```math
\widehat{\pi}(\boldsymbol{x})
=\rho\!\left(S(\boldsymbol{x})\right)
 \left|\det\nabla S(\boldsymbol{x})\right|.
```

Minimizing ``J_{\mathrm{samples}}`` is therefore equivalent to maximizing
the likelihood of the observed samples under ``\widehat{\pi}``.

Fitting the map requires samples from the target distribution but does
not require evaluating the target density or its gradient.
