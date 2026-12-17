# Implementation of various quadrature rules for numerical integration

"""
    TensorProductWeights{T <: AbstractQuadratureKnots}

Multi-dimensional quadrature rule constructed from a tensor-product of one-dimensional
quadrature knots. The `level` parameter controls accuracy.

# Fields
- `points::Matrix{Float64}`: Quadrature points (tensor grid)
- `weights::Vector{Float64}`: Quadrature weights
- `knots::AbstractQuadratureKnots`: The 1D quadrature knots, e.g., `GaussHermiteKnots` or `GaussLegendreKnots`

# Constructors
- `TensorProductWeights(level::Int64, dim::Int64, knots::AbstractQuadratureKnots)`
- `TensorProductWeights(level::Int64, map::AbstractTransportMap)`

See also [`GaussHermiteWeights`](@ref) and [`GaussLegendreWeights`](@ref).
For sparse grids, use [`SparseSmolyakWeights`](@ref).
"""
struct TensorProductWeights{T <: AbstractQuadratureKnots} <: AbstractQuadratureWeights
    points::Matrix{Float64}
    weights::Vector{Float64}
    knots::AbstractQuadratureKnots

    # Generic full tensor product basis
    function TensorProductWeights(level::Int64, dim::Int64, knots::AbstractQuadratureKnots)
        T = typeof(knots)
        points, weights = full_tensor_points(dim, level, knots)
        return new{T}(points, weights, knots)
    end

    function TensorProductWeights(level::Int64, map::AbstractTransportMap)
        dim = numberdimensions(map)
        knots = _determine_knots_from_reference(map)
        T = typeof(knots)

        points, weights = full_tensor_points(dim, level, knots)
        points = _reference_quadrature_points(map, points)
        return new{T}(points, weights, knots)
    end
end

Base.eltype(::Type{TensorProductWeights{T}}) where {T <: AbstractQuadratureKnots} = T

"""
    GaussHermiteWeights(level::Int64, dim::Int64)

Tensor-product Gauss-Hermite weights for integration with respect to standard Gaussian.
Returns a [`TensorProductWeights`](@ref) object.
"""
function GaussHermiteWeights(level::Int64, dim::Int64)
    # convenience constructor and compatibility
    return TensorProductWeights(level, dim, GaussHermiteKnots())
end

"""
    GaussHermiteWeights(level::Int64, map::AbstractTransportMap)

Tensor-product Gauss-Hermite weights for integration with respect to the normal
reference density configured on `map`, including its mean and standard deviation.
Composed maps also support correlated multivariate normal references.
Returns a [`TensorProductWeights`](@ref) object.
"""
function GaussHermiteWeights(level::Int64, map::AbstractTransportMap)
    if map isa ComposedMap && map.reference isa Distributions.AbstractMvNormal
        return TensorProductWeights(level, map)
    end
    if !(_reference_marginal(map) isa Normal)
        error("GaussHermiteWeights requires Normal reference distribution, got $(typeof(_reference_marginal(map)))")
    end

    return TensorProductWeights(
        level,
        numberdimensions(map),
        GaussHermiteKnots(_reference_marginal(map)),
    )
end

"""
    GaussLegendreWeights(level::Int64, dim::Int64, domain = [0, 1])

Tensor-product Gauss-Legendre weights for integration with respect to Uniform[0,1].
Returns a [`TensorProductWeights`](@ref) object.
"""
function GaussLegendreWeights(level::Int64, dim::Int64, domain::Vector{<:Real} = [0, 1])
    return TensorProductWeights(level, dim, GaussLegendreKnots(domain))
end

"""
    GaussLegendreWeights(level::Int64, map::AbstractTransportMap)

Tensor-product Gauss-Legendre weights for integration with respect to Uniform[a,b]
constructed from the transport map `map` with uniform reference density.
Returns a [`TensorProductWeights`](@ref) object.
"""
function GaussLegendreWeights(level::Int64, map::AbstractTransportMap)

    if !(_reference_marginal(map) isa Uniform)
        error("GaussLegendreWeights requires Uniform reference distribution, got $(typeof(_reference_marginal(map)))")
    end

    return TensorProductWeights(level, numberdimensions(map), _determine_knots_from_reference(map))
end

"""
    SparseSmolyakWeights{T <: AbstractQuadratureKnots}

Multi-dimensional quadrature rule constructed using a sparse Smolyak grid of one-dimensional
quadrature knots. The `level` parameter controls accuracy.

# Fields
- `points::Matrix{Float64}`: Quadrature points (sparse grid)
- `weights::Vector{Float64}`: Quadrature weights
- `knots::AbstractQuadratureKnots`: The 1D quadrature knots, e.g., `GaussHermiteKnots` or `GaussLegendreKnots`

# Constructors
- `SparseSmolyakWeights(level::Int64, dim::Int64, knots=GaussHermiteKnots())`: Construct sparse Smolyak grid with specified `level`, `dim` and `knots`.
- `SparseSmolyakWeights(level::Int64, map::AbstractTransportMap)`: Construct sparse Smolyak grid with the help of the transport map. The knots are chosen based on the reference distribution ([`GaussHermiteKnots`](@ref) for a Normal reference and [`GaussLegendreKnots`](@ref) for a Uniform reference).

See also [`TensorProductWeights`](@ref).
"""
struct SparseSmolyakWeights{T <: AbstractQuadratureKnots} <: AbstractQuadratureWeights
    points::Matrix{Float64}
    weights::Vector{Float64}
    knots::AbstractQuadratureKnots

    function SparseSmolyakWeights(level::Int64, dim::Int64, knots::AbstractQuadratureKnots = GaussHermiteKnots(); sparse::Bool = true)
        T = typeof(knots)
        points, weights = smolyak_points(dim, level, knots, sparse)
        return new{T}(points, weights, knots)
    end

    function SparseSmolyakWeights(level::Int64, map::AbstractTransportMap; sparse::Bool = true)
        dim = numberdimensions(map)
        knots = _determine_knots_from_reference(map)
        T = typeof(knots)
        points, weights = smolyak_points(dim, level, knots, sparse)
        points = _reference_quadrature_points(map, points)

        return new{T}(points, weights, knots)
    end
end

Base.eltype(::Type{SparseSmolyakWeights{T}}) where {T <: AbstractQuadratureKnots} = T

function _determine_knots_from_reference(map::AbstractTransportMap)
    if map isa ComposedMap && map.reference isa Distributions.AbstractMvNormal
        return GaussHermiteKnots()
    end
    ref = _reference_marginal(map)
    if ref isa Normal
        return GaussHermiteKnots(ref)
    elseif ref isa Uniform
        return GaussLegendreKnots(support(ref))
    end
    throw(ArgumentError("Automatic quadrature requires a Normal, Uniform, or multivariate normal reference; supply quad explicitly"))
end

_reference_quadrature_points(map::AbstractTransportMap, points) = points

function _reference_quadrature_points(map::ComposedMap, points)
    reference = map.reference
    reference isa Distributions.AbstractMvNormal || return points
    return _reference_quadrature_points(reference, points)
end

function _reference_quadrature_points(reference::Distributions.AbstractMvNormal, points)
    return points * cholesky(cov(reference)).L' .+ mean(reference)'
end

"""
    MonteCarloWeights

Monte Carlo quadrature using random samples from a reference distribution.
All points receive uniform weights ``w_i=1/N``, where ``N`` is `numberpoints`.

# Fields
- `points::Matrix{Float64}`: Quadrature points (random samples)
- `weights::Vector{Float64}`: Quadrature weights (uniform)
- `distribution::Union{Distributions.Distribution, Nothing}`: Reference distribution, or `nothing` for custom points and weights

# Constructors
- `MonteCarloWeights(numberpoints::Int64, dimension::Int64, distr::Distributions.UnivariateDistribution=Normal())`: Construct weights with random sampling from `distr` (defaults to `Normal()`).
- `MonteCarloWeights(numberpoints::Int64, map::AbstractTransportMap)`: Get number of dimensions and sample from the map's reference density.
- `MonteCarloWeights(points::Matrix{Float64}, weights::Vector{Float64}=Float64[])`: Construct from custom points and weights.
"""
struct MonteCarloWeights <: AbstractQuadratureWeights
    points::Matrix{Float64}
    weights::Vector{Float64}
    distribution::Union{Distributions.Distribution, Nothing}

    function MonteCarloWeights(numberpoints::Int64, dimension::Int64, dist::Distributions.UnivariateDistribution = Normal())
        points, weights = montecarlo_weights(numberpoints, dimension, dist)
        return new(points, weights, dist)
    end

    function MonteCarloWeights(numberpoints::Int64, map::AbstractTransportMap)
        # Generate random points in the reference space
        points, weights = montecarlo_weights(numberpoints, numberdimensions(map), _reference_marginal(map))

        return new(points, weights, _reference_marginal(map))
    end

    function MonteCarloWeights(numberpoints::Int64, map::ComposedMap)
        reference = map.reference isa MapReferenceDensity ? map.reference.densitytype : map.reference
        reference isa Distributions.Distribution ||
            throw(ArgumentError("Monte Carlo quadrature requires a sampleable reference distribution"))
        points, weights = montecarlo_weights(numberpoints, numberdimensions(map), reference)
        return new(points, weights, reference)
    end

    function MonteCarloWeights(points::Matrix{Float64}, weights::Vector{Float64} = Float64[])
        if isempty(weights)
            # If no weights are provided, assume uniform weights
            weights = 1 / size(points, 1) * ones(size(points, 1))
        end
        return new(points, weights, nothing)
    end
end

function montecarlo_weights(numberpoints::Int64, dimension::Int64, dist::Distributions.UnivariateDistribution)
    points = rand(dist, numberpoints, dimension)
    weights = 1 / numberpoints * ones(numberpoints)
    return points, weights
end

function montecarlo_weights(numberpoints::Int64, dimension::Int64, dist::Distributions.MultivariateDistribution)
    length(dist) == dimension || throw(DimensionMismatch("Reference and map dimensions must agree"))
    points = permutedims(rand(dist, numberpoints))
    return points, fill(1 / numberpoints, numberpoints)
end

"""
    QuasiMonteCarloWeights(n, d, dist = Normal(); sampler = LatinHypercubeSample())
    QuasiMonteCarloWeights(n, map; sampler = LatinHypercubeSample())

Generate `n` equally weighted points using a QuasiMonteCarlo.jl sampling algorithm.
Each row of `points` holds one sample. The rule stores the reference in `distribution`
and the algorithm in `sampler`. Both `n` and the dimension `d` must be positive.

For a univariate reference, transform each coordinate with its quantile function.
For a multivariate normal reference, transform independent standard normal coordinates
using the Cholesky factor of the covariance. The map constructor uses the map's
dimension and reference, including correlated normal references on composed maps.

A sampler that includes 0 or 1 can produce infinite quantiles for unbounded
references. The constructor throws an `ArgumentError` for non-finite points.
See also [`LatinHypercubeWeights`](@ref) and [`MonteCarloWeights`](@ref).
"""
struct QuasiMonteCarloWeights{
        D <: Union{Distributions.UnivariateDistribution, Distributions.AbstractMvNormal},
        S <: QuasiMonteCarlo.SamplingAlgorithm,
    } <: AbstractQuadratureWeights
    points::Matrix{Float64}
    weights::Vector{Float64}
    distribution::D
    sampler::S

    function QuasiMonteCarloWeights(
            n::Int64, d::Int64,
            dist::Union{Distributions.UnivariateDistribution, Distributions.AbstractMvNormal},
            sampler::QuasiMonteCarlo.SamplingAlgorithm
        )
        n > 0 || throw(ArgumentError("Number of points must be positive"))
        d > 0 || throw(ArgumentError("Dimension must be positive"))
        if dist isa Distributions.AbstractMvNormal && length(dist) != d
            throw(DimensionMismatch("Reference and quadrature dimensions must agree"))
        end

        samples = QuasiMonteCarlo.sample(n, d, sampler)
        # VanDerCorputSample returns a vector instead of a one-row matrix.
        if d == 1 && samples isa AbstractVector
            samples = reshape(samples, 1, n)
        end
        size(samples) == (d, n) ||
            throw(DimensionMismatch("Expected a ($d, $n) sample matrix, got $(size(samples))"))

        # QuasiMonteCarlo stores points in columns. Map evaluation expects rows.
        marginal = dist isa Distributions.AbstractMvNormal ? Normal() : dist
        points = quantile.(marginal, transpose(samples))
        if dist isa Distributions.AbstractMvNormal
            points = _reference_quadrature_points(dist, points)
        end
        points = convert(Matrix{Float64}, points)
        all(isfinite, points) || throw(
            ArgumentError(
                "$(typeof(sampler)) produced non-finite points for $dist. Choose a sampler that avoids 0 and 1."
            )
        )
        return new{typeof(dist), typeof(sampler)}(points, fill(1 / n, n), dist, sampler)
    end
end

function QuasiMonteCarloWeights(
        n::Int64, d::Int64,
        dist::Union{Distributions.UnivariateDistribution, Distributions.AbstractMvNormal} = Normal();
        sampler::QuasiMonteCarlo.SamplingAlgorithm = LatinHypercubeSample()
    )
    return QuasiMonteCarloWeights(n, d, dist, sampler)
end

function QuasiMonteCarloWeights(
        n::Int64, map::AbstractTransportMap;
        sampler::QuasiMonteCarlo.SamplingAlgorithm = LatinHypercubeSample()
    )
    dist = map isa ComposedMap && map.reference isa Distributions.AbstractMvNormal ?
        map.reference : _reference_marginal(map)
    return QuasiMonteCarloWeights(n, numberdimensions(map), dist, sampler)
end

function QuasiMonteCarloWeights(n::Int64, map::AbstractTransportMap, sampler::QuasiMonteCarlo.SamplingAlgorithm)
    return QuasiMonteCarloWeights(n, map; sampler)
end

"""
    LatinHypercubeWeights(n, d, dist = Normal())
    LatinHypercubeWeights(n, map)

Alias for [`QuasiMonteCarloWeights`](@ref) with a Latin hypercube sampler.
Each input coordinate visits each of the `n` equal-probability strata once.
For correlated normal references, stratification applies before the correlation
transform. Use this alias in constructors and method signatures.
"""
const LatinHypercubeWeights = QuasiMonteCarloWeights{D, S} where {
    D <: Union{Distributions.UnivariateDistribution, Distributions.AbstractMvNormal},
    S <: LatinHypercubeSample,
}

function LatinHypercubeWeights(
        n::Int64, d::Int64,
        dist::Union{Distributions.UnivariateDistribution, Distributions.AbstractMvNormal} = Normal()
    )
    return QuasiMonteCarloWeights(n, d, dist; sampler = LatinHypercubeSample())
end

function LatinHypercubeWeights(n::Int64, map::AbstractTransportMap)
    return QuasiMonteCarloWeights(n, map; sampler = LatinHypercubeSample())
end

# Display methods for TensorProductWeights
function Base.show(io::IO, w::TensorProductWeights{T}) where {T <: AbstractQuadratureKnots}
    npts, dim = size(w.points)
    domain = support(w.knots)
    print(io, "TensorProductWeights{$T}(number_pts=$npts, dim=$dim, support=$(domain))")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", w::TensorProductWeights)
    npts, dim = size(w.points)

    println(io, "TensorProductWeights:")
    println(io, "  Number of points: $npts")
    println(io, "  Dimensions: $dim")
    print(io, "  Knots: $(w.knots)")
    return nothing
end

# Display methods for MonteCarloWeights
function Base.show(io::IO, w::MonteCarloWeights)
    npts, dim = size(w.points)
    print(io, "MonteCarloWeights($npts points, $dim dimensions, $(w.distribution))")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", w::MonteCarloWeights)
    npts, dim = size(w.points)
    d = isnothing(w.distribution) ? "nothing; Samples from data" : w.distribution

    println(io, "MonteCarloWeights:")
    println(io, "  Number of points: $npts")
    println(io, "  Dimensions: $dim")
    print(io, "  Distribution: $d")
    return nothing
end

# Display methods for QuasiMonteCarloWeights
function Base.show(io::IO, w::QuasiMonteCarloWeights)
    npts, dim = size(w.points)
    print(io, "QuasiMonteCarloWeights($npts points, $dim dimensions, $(w.distribution), $(w.sampler))")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", w::QuasiMonteCarloWeights)
    npts, dim = size(w.points)

    println(io, "QuasiMonteCarloWeights:")
    println(io, "  Number of points: $npts")
    println(io, "  Dimensions: $dim")
    println(io, "  Distribution: $(w.distribution)")
    print(io, "  Sampler: $(w.sampler)")
    return nothing
end

function Base.show(io::IO, w::SparseSmolyakWeights)
    npts, dim = size(w.points)
    print(io, "SparseSmolyakWeights($npts points, $dim dimensions, $(w.knots))")
    return nothing
end

function Base.show(io::IO, ::MIME"text/plain", w::SparseSmolyakWeights)
    npts, dim = size(w.points)

    println(io, "SparseSmolyakWeights:")
    println(io, "  Number of points: $npts")
    println(io, "  Dimensions: $dim")
    print(io, "  Knots: $(w.knots)")
    return nothing
end

function numberdimensions(quad::AbstractQuadratureWeights)
    return size(quad.points, 2)
end
