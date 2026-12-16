module TransportMaps

using ADTypes
using DifferentiationInterface
using Distributions
using FastGaussQuadrature
using ForwardDiff
using FiniteDiff
using LinearAlgebra
using Optim
using QuasiMonteCarlo
using Random
using StatsFuns
using Statistics

import Distributions:
    mean, mode, cov, cor, var, std, entropy, MvNormal, pdf, logpdf, gradlogpdf, support,
    insupport

# Abstract type definitions
abstract type AbstractBasisFunction end
abstract type AbstractPolynomialBasis <: AbstractBasisFunction end
abstract type AbstractHermiteBasis <: AbstractPolynomialBasis end # abstract type with basis supported on (-∞, +∞)
abstract type AbstractLegendreBasis <: AbstractPolynomialBasis end # abstract type with basis supported on [a, b]
abstract type AbstractMapComponent end
abstract type AbstractTransportMap end
abstract type AbstractTriangularMap <: AbstractTransportMap end
abstract type AbstractMultivariateBasis end
abstract type AbstractRectifierFunction end
abstract type AbstractQuadratureWeights end
abstract type AbstractMapDensity end
abstract type AbstractComposedMap <: AbstractTransportMap end
abstract type AbstractLinearMap <: AbstractTriangularMap end
abstract type AbstractQuadratureKnots end

# Export abstract types
export AbstractBasisFunction
export AbstractPolynomialBasis
export AbstractHermiteBasis
export AbstractLegendreBasis
export AbstractMapComponent
export AbstractTransportMap
export AbstractTriangularMap
export AbstractRectifierFunction
export AbstractQuadratureWeights
export AbstractMapDensity
export AbstractComposedMap
export AbstractLinearMap
export AbstractQuadratureKnots

# Export functions/methods
# Basis functions and evaluation
export Psi
export basisfunction
export basisfunction_derivative
export basistype
export evaluate
export f
export hermite_polynomial
export hermite_derivative
export multivariate_indices

export legendre_polynomial
export legendre_derivative
export shifted_legendre_polynomial
export shifted_legendre_derivative

# Map operations
export DiagonalMap
export NoMixedMap
export HyperbolicMap
export gradient_coefficients
export gradient_z
export gradient_zk
export forwarddirection
export jacobian
export logabsdetjacobian
export inverse
export inverse_jacobian
export partial_derivative_z
export partial_derivative_zk
export pullback
export pushforward
export logpullback
export logpushforward

# Coefficient utilities
export setcoefficients!
export setparameters!
export getcoefficients
export numbercoefficients
export numberdimensions
export getmultiindexsets

# Quadrature and optimization
export gaussquadrature
export kldivergence
export kldivergence_gradient
export optimize!
export variance_diagnostic
export reduced_margin
export optimize_adaptive_transportmap
export optimize_adaptive_transportmapcomponent
export OptimizationHistory
export OptimizationResult
export MapOptimizationResult

# Conditional densities and samples
export conditional_density
export conditional_sample
export multivariate_conditional_density
export multivariate_conditional_sample

# Utilities
export hybridrootfinder

# Export structs/types
export IdentityRectifier
export HermiteBasis
export LegendreBasis
export ShiftedLegendreBasis
export LinearizedHermiteBasis
export CubicSplineHermiteBasis
export GaussianWeightedHermiteBasis

export MultivariateBasis
export LinearMap
export LaplaceMap
export ComposedMap
export MarginalMap
export PolynomialMapComponent
export PolynomialMap
export InverseMap
export Softplus
export ShiftedELU
export MapTargetDensity
export MapReferenceDensity
export PrecomputedBasis
export PrecomputedMapBasis
export ExpRectifier

# Quadrature
export TensorProductWeights
export GaussHermiteWeights
export GaussLegendreWeights
export SparseSmolyakWeights
export MonteCarloWeights
export LatinHypercubeWeights
export QuasiMonteCarloWeights

export GaussHermiteKnots
export GaussLegendreKnots
export ClenshawCurtisKnots

# Laplace Map
export mean
export cov
export mode
export MvNormal

# Map Density
export pdf
export logpdf
export grad_logpdf

export TransportMapDistribution
# Include files
include("util/mapdensity.jl")
include("plotting/plotting.jl")

include("mapcomponents/univariatebases/hermitebasis.jl")
include("mapcomponents/univariatebases/legendrebasis.jl")
include("mapcomponents/univariatebases/linearizedhermitebasis.jl")
include("mapcomponents/univariatebases/cubicsplinehermitebasis.jl")
include("mapcomponents/univariatebases/gaussianweighthermitebasis.jl")

include("mapcomponents/multivariatebasis.jl")
include("mapcomponents/multivariateindices.jl")
include("mapcomponents/polynomialmapcomponent.jl")
include("mapcomponents/rectifier.jl")

include("triangularmap/polynomialmap.jl")
include("triangularmap/conditionaldensities.jl")
include("triangularmap/linearmap.jl")
include("triangularmap/laplacemap.jl")
include("triangularmap/inversemap.jl")
include("triangularmap/composedmap.jl")
include("triangularmap/marginalmap.jl")

include("mapcomponents/precomputed_basis.jl")

include("optimization/mapfromdensity.jl")
include("optimization/mapfromsamples.jl")
include("optimization/optimizationhistory.jl")
include("optimization/adaptivetransportmap.jl")
include("optimization/adaptivetransportmap_density.jl")

include("quadrature/grids.jl")
include("quadrature/quadratureknots.jl")
include("quadrature/quadratureweights.jl")

include("util/gaussquadrature.jl")
include("util/hybridrootfinder.jl")

include("distributions/transportmapdistribution.jl")

end
