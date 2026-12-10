```@raw html
---
layout: home
description: Triangular transport maps for sampling, density estimation, and Bayesian inference in Julia.

hero:
  name: TransportMaps.jl
  text: Transform probability distributions.
  tagline: Build and adapt triangular transport maps for sampling, density estimation, and Bayesian inference in Julia.
  image:
    src: /logo.svg
    alt: TransportMaps.jl logo
  actions:
    - theme: alt
      text: Introduction
      link: /Manuals/introduction
    - theme: brand
      text: Getting Started
      link: /Manuals/getting_started
    - theme: alt
      text: API Reference
      link: /api/maps
    - theme: alt
      text: GitHub
      link: https://github.com/JuliaUQ/TransportMaps.jl

features:
  - title: Fitting from samples
    details: Sample-based fitting supports optional linear standardization of the observations.
    link: /Examples/banana_mapfromsamples
    linkText: Sample-based example
  - title: Fitting from a density
    details: Fitting to an unnormalized target log-density combines quadrature with numerical optimization.
    link: /Examples/banana_mapfromdensity
    linkText: Density-based example
  - title: Distributions.jl interface
    details: Fitted maps support the standard Distributions.jl methods for sampling, density evaluation, and moments.
    link: /api/distributions
    linkText: Distribution API
  - title: Adaptive maps
    details: Adaptive fitting adds polynomial terms one at a time. Validation scores can guide the choice of term count.
    link: /Manuals/adaptive_transport_map
    linkText: Adaptive fitting manual
  - title: Bases and quadrature
    details: Polynomial bases and rectifiers define the map. Tensor-product and sparse-grid rules approximate integrals.
    link: /Manuals/map_parameterization
    linkText: Map parameterization manual
  - title: Plots and diagnostics
    details: Makie plots show the transformation, reference-space diagnostics, pairwise correlations, and optimization histories.
    link: /Manuals/plotting
    linkText: Plotting manual

authors:
  - name: Lukas Fritsch
    platform: github
    link: https://github.com/lukasfritsch
  - name: Jan Grashorn
    platform: github
    link: https://github.com/jgrashorn
---
```

```@meta
CurrentModule = TransportMaps
```

## Authors

```@raw html
<Authors />
```

## Installation

```julia
using Pkg
Pkg.add("TransportMaps")
```

The [Getting Started guide](@ref "Getting Started with TransportMaps.jl")
introduces the package by fitting a map to a correlated Gaussian. Further
examples cover [CDF estimation](@ref "CDF Estimation (1D)") and
[Bayesian inference with biochemical oxygen demand data](@ref "BOD: Bayesian Inference").

## Mathematical background

Transport maps are smooth, invertible transformations between probability
distributions. In a triangular map, each output depends only on the input
at the same position and the inputs that precede it. This structure follows
the Rosenblatt transformation [rosenblatt1952](@cite) and the Knothe–Rosenblatt
rearrangement [knothe1957](@cite).

TransportMaps.jl implements monotone triangular maps following
[marzouk2016, baptista2023](@cite). The [Introduction](@ref)
presents the change-of-variables formula and derives the fitting objectives for
densities and samples. A broader tutorial is given in [ramgraber2025](@cite).
[grashorn2024](@cite) presents an application to Bayesian inference in
structural health monitoring.

The manuals describe [polynomial bases](@ref "Basis Functions"),
[quadrature rules](@ref "Quadrature Methods"), and
[optimization](@ref "Optimization of the Map Coefficients").
The implementation supports automatic differentiation through
`DifferentiationInterface.jl` and multithreaded map evaluation.

[`TransportMapDistribution`](@ref) represents the fitted approximation to the
target as a continuous multivariate distribution. The same interface works for
maps fitted from a density or from samples, including compositions with linear
or Laplace maps.
The [distribution API](@ref "Transport Maps as Distributions") covers sampling, density evaluation,
support checks, moments, and entropy.

## Related implementations

- [ATM](https://github.com/baptistar/ATM) implements adaptive transport maps in MATLAB [baptista2023](@cite).
- [MParT](https://github.com/MeasureTransport/MParT) is a C++ library for transport maps [parno2022](@cite).
- [TransportBasedInference.jl](https://github.com/mleprovost/TransportBasedInference.jl) implements adaptive transport maps and Kalman filters in Julia.
- [SequentialMeasureTransport.jl](https://github.com/benjione/SequentialMeasureTransport.jl) fits transport maps from sum-of-squares densities in Julia [zanger2024](@cite).
- [Triangular-Transport-Toolbox](https://github.com/MaxRamgraber/Triangular-Transport-Toolbox) provides the Python code for the triangular transport tutorial [ramgraber2025](@cite).
