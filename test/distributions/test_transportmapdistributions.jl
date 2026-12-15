@testsnippet TransportMapDistributionSetup begin
    using TransportMaps
    using Test
    using Distributions
    using LinearAlgebra
    using Random
    using Statistics
    using Optim
end

@testitem "LinearMap distribution" setup = [TransportMapDistributionSetup] begin

    L = LinearMap([1.0, -2.0], [2.0, 3.0])
    d = TransportMapDistribution(L)
    expected = MvNormal(L.μ, Diagonal(L.σ .^ 2))
    X = [0.0 0.0; 1.0 -2.0; -0.5 0.3]
    @test length(d) == 2
    @test mean(d) ≈ mean(expected)
    @test var(d) ≈ var(expected)
    @test std(d) ≈ std(expected)
    @test cov(d) ≈ cov(expected)
    @test cor(d) ≈ cor(expected)
    @test entropy(d) ≈ entropy(expected)
    @test pdf(d, permutedims(X)) ≈ pdf(expected, permutedims(X))
    @test loglikelihood(d, permutedims(X)) ≈ loglikelihood(expected, permutedims(X))
    @test insupport(d, X') == trues(3)
    @test !insupport(d, [Inf, 0.0])
    @test logpdf(d, [Inf, 0.0]) == -Inf
    @test isempty(logpdf(d, zeros(2, 0)))
    @test_throws DimensionMismatch logpdf(d, zeros(3))

    rng = MersenneTwister(101)
    expected_point = inverse(L, rand(MersenneTwister(101), MvNormal(zeros(2), I)))
    point = fill(NaN, 2)
    @test rand!(rng, d, point) === point
    @test point ≈ expected_point
    @test size(rand(MersenneTwister(1), d, 7)) == (2, 7)
    output = fill(NaN, 2, 5)
    expected_samples = inverse(L, permutedims(rand(MersenneTwister(2), MvNormal(zeros(2), I), 5)))'
    @test rand!(MersenneTwister(2), d, output) === output
    @test output ≈ expected_samples
    buffer = fill(NaN, 2, 6)
    @test rand!(MersenneTwister(3), d, view(buffer, :, 2:4)) === view(buffer, :, 2:4)
    @test all(isfinite, buffer[:, 2:4])
    @test all(isnan, buffer[:, [1, 5, 6]])
    @test mean(d; quad = GaussHermiteWeights(2, L)) ≈ mean(expected)

    signed = TransportMapDistribution(LinearMap([1.0, -2.0], [-2.0, 3.0]))
    @test logpdf(signed, X') ≈ logpdf(expected, X')
    @test cov(signed) ≈ cov(expected)
    large = LinearMap(zeros(2), fill(1.0e200, 2))
    @test logpdf(TransportMapDistribution(large), zeros(2)) ≈ -log(2π) - 400log(10)
    @test entropy(TransportMapDistribution(large)) ≈ log(2π * exp(1)) + 400log(10)
    @test_throws ArgumentError TransportMapDistribution(LinearMap())
    @test_throws ArgumentError TransportMapDistribution(LinearMap([0.0], [0.0]))
    @test_throws ArgumentError TransportMapDistribution(LinearMap([0.0], [Inf]))
    @test_throws DimensionMismatch TransportMapDistribution(LinearMap([0.0], [1.0, 2.0]))
end

@testitem "LinearMap exact statistics" setup = [TransportMapDistributionSetup] begin

    L = LinearMap([1.0e16, -2.0], [-2.0, 3.0])
    d = TransportMapDistribution(L)
    @test mean(d) == L.μ
    @test var(d) == [4.0, 9.0]
    @test std(d) == [2.0, 3.0]
    @test cov(d) == [4.0 0.0; 0.0 9.0]
    @test cor(d) == Matrix{Float64}(I, 2, 2)
    @test entropy(d) ≈ 2entropy(Normal()) + log(6)

    # Returned locations cannot mutate the fitted map; later parameter changes
    # must still be reflected in the wrapper.
    location = mean(d)
    location[1] = 0.0
    @test L.μ[1] == 1.0e16
    L.μ[1] = 1.0
    @test mean(d) == [1.0, -2.0]
    quad = GaussHermiteWeights(2, L)
    for statistic in (mean, var, std, cov, cor, entropy)
        @test statistic(d; quad = quad) ≈ statistic(d)
    end
    biased_rule = MonteCarloWeights([2.0 -1.0], [1.0])
    for statistic in (mean, var, std, cov, cor, entropy)
        @test statistic(d; quad = biased_rule) == statistic(d)
    end

    # Exact standard deviations and correlations do not square extreme scales.
    extreme = TransportMapDistribution(LinearMap(zeros(2), [-1.0e200, 1.0e-200]))
    @test std(extreme) == [1.0e200, 1.0e-200]
    @test cor(extreme) == Matrix{Float64}(I, 2, 2)
    @test entropy(extreme) ≈ 2entropy(Normal())

    highdim = TransportMapDistribution(LinearMap(64))
    @test mean(highdim) == zeros(64)
    @test var(highdim) == ones(64)
    @test entropy(highdim) ≈ 64entropy(Normal())
end

@testitem "LaplaceMap distribution" setup = [TransportMapDistributionSetup] begin
    samples = [-1.0 0.2; 0.2 0.8; 1.2 -0.4; 0.4 0.1]
    L = LaplaceMap(samples)
    d = TransportMapDistribution(L)
    expected = MvNormal(L)
    X = [0.0 0.0; 1.0 -2.0; -0.5 0.3]
    @test mean(d) ≈ mean(expected)
    @test var(d) ≈ var(expected)
    @test std(d) ≈ std(expected)
    @test cov(d) ≈ cov(expected)
    @test cor(d) ≈ cor(expected)
    @test entropy(d) ≈ entropy(expected)
    @test logpdf(d, X') ≈ logpdf(expected, X')
    @test insupport(d, X') == trues(3)
    @test !insupport(d, [NaN, 0.0])
    @test logpdf(d, [NaN, 0.0]) == -Inf
    @test mean(d; quad = SparseSmolyakWeights(2, L)) ≈ mean(expected)
    point = fill(NaN, 2)
    @test rand!(MersenneTwister(5), d, point) === point
    @test point ≈ inverse(L, rand(MersenneTwister(5), MvNormal(zeros(2), I)))
    output = fill(NaN, 2, 5)
    @test rand!(MersenneTwister(6), d, output) === output
    @test output ≈ inverse(L, permutedims(rand(MersenneTwister(6), MvNormal(zeros(2), I), 5)))'
    @test isempty(logpdf(d, zeros(2, 0)))
    @test_throws DimensionMismatch logpdf(d, zeros(3))
end

@testitem "Polynomial distribution quadrature" setup = [TransportMapDistributionSetup] begin
    map = PolynomialMap(1, 1, Normal(), IdentityRectifier(), HermiteBasis())
    setcoefficients!(map, [1.0, 2.0])
    d = TransportMapDistribution(map)
    quad = MonteCarloWeights(reshape([-1.0, 0.0, 2.0], :, 1), [0.2, 0.3, 0.5])
    reference_mean, reference_variance = 0.8, 1.56
    for direction in (:target, :reference)
        TransportMaps.setforwarddirection!(map, direction)
        shift, scale = direction == :target ? (1.0, 2.0) : (-0.5, 0.5)
        expected_mean = shift + scale * reference_mean
        expected_variance = scale^2 * reference_variance
        @test mean(d; quad = quad) ≈ [expected_mean]
        @test var(d; quad = quad) ≈ [expected_variance]
        @test std(d; quad = quad) ≈ [sqrt(expected_variance)]
        @test cov(d; quad = quad) ≈ fill(expected_variance, 1, 1)
        @test cor(d; quad = quad) ≈ ones(1, 1)
        @test entropy(d; quad = quad) ≈ entropy(Normal()) + log(scale)
        @test mean(d) ≈ [shift]
        @test var(d) ≈ [scale^2]
    end
end

@testitem "LaplaceMap exact statistics" setup = [TransportMapDistributionSetup] begin
    L = LaplaceMap([-1.0 0.2; 0.2 0.8; 1.2 -0.4; 0.4 0.1])
    d = TransportMapDistribution(L)
    expected = MvNormal(L)
    for statistic in (mean, var, std, cov, cor, entropy)
        @test statistic(d) ≈ statistic(expected)
        @test statistic(d; quad = GaussHermiteWeights(2, L)) ≈ statistic(expected)
    end
    location = mean(d)
    location[1] = 100.0
    @test L.mode[1] != 100.0
    L.mode[1] = 1.0e16
    @test mean(d) == L.mode
    @test var(d) ≈ var(expected)
    biased_rule = MonteCarloWeights([2.0 -1.0], [1.0])
    for statistic in (mean, var, std, cov, cor, entropy)
        @test statistic(d; quad = biased_rule) == statistic(d)
    end

    expected_std, expected_cor, expected_entropy = std(d), cor(d), entropy(d)
    L.chol .*= 1.0e200
    @test std(d) ≈ 1.0e200 .* expected_std
    @test cor(d) ≈ expected_cor
    @test entropy(d) ≈ expected_entropy + 400log(10)

    highdim_map = LaplaceMap(randn(MersenneTwister(10), 80, 32))
    highdim = TransportMapDistribution(highdim_map)
    @test mean(highdim) == highdim_map.mode
    @test cov(highdim) ≈ cov(highdim_map)
    @test entropy(highdim) ≈ entropy(MvNormal(highdim_map))
end

@testitem "ComposedMap distribution" setup = [TransportMapDistributionSetup] begin

    linear = LinearMap([0.5, -1.0], [2.0, 3.0])
    laplace = LaplaceMap([-1.0 0.2; 0.2 0.8; 1.2 -0.4; 0.4 0.1])
    A = [1.5 0.0; 0.3 0.8]
    b = [0.5, -0.2]
    reference = Normal(0.4, 1.7)
    X = [0.0 0.0; 1.0 -1.0; -0.5 0.2]

    for L in (linear, laplace, LinearMap(), LinearMap([0.5, -1.0], [-2.0, 3.0]))
        pm = PolynomialMap(2, 1, reference, IdentityRectifier(), HermiteBasis())
        setcoefficients!(pm[1], [b[1], A[1, 1]])
        setcoefficients!(pm[2], [b[2], A[2, 1], A[2, 2]])
        B = L isa LaplaceMap ? inv(L.chol) :
            (numberdimensions(L) == 0 ? Matrix{Float64}(I, 2, 2) : Matrix(Diagonal(inv.(L.σ))))
        location = L isa LaplaceMap ? L.mode : (numberdimensions(L) == 0 ? zeros(2) : L.μ)
        W = A * B
        shift = b - W * location
        for direction in (:target, :reference)
            TransportMaps.setforwarddirection!(pm, direction)
            C = ComposedMap(L, pm)
            d = TransportMapDistribution(C)
            μ = direction == :target ? W * fill(0.4, 2) + shift : W \ (fill(0.4, 2) - shift)
            transform = direction == :target ? W : inv(W)
            expected = MvNormal(μ, 1.7^2 * transform * transform')
            @test length(d) == 2
            @test mean(d) ≈ mean(expected) atol = 1.0e-7
            @test var(d) ≈ var(expected) atol = 1.0e-7
            @test std(d) ≈ std(expected) atol = 1.0e-7
            @test cov(d) ≈ cov(expected) atol = 1.0e-7
            @test cor(d) ≈ cor(expected) atol = 1.0e-7
            @test entropy(d) ≈ entropy(expected) atol = 1.0e-7
            @test pdf(d, X') ≈ pdf(expected, X') atol = 1.0e-10
            @test logpdf(d, X') ≈ logpdf(expected, X') atol = 1.0e-10
            @test insupport(d, X') == trues(3)
            @test mean(d; quad = GaussHermiteWeights(2, C)) ≈ mean(expected) atol = 1.0e-7
            @test isempty(logpdf(d, zeros(2, 0)))
            @test !insupport(d, [Inf, 0.0])
            @test logpdf(d, [Inf, 0.0]) == -Inf
            @test_throws DimensionMismatch logpdf(d, zeros(3))

            Z = rand(MersenneTwister(7), product_distribution(fill(reference, 2)), 5)
            expected_samples = direction == :target ? evaluate(C, Z') : inverse(C, Z')
            output = fill(NaN, 2, 5)
            @test rand!(MersenneTwister(7), d, output) === output
            @test output ≈ expected_samples' atol = 1.0e-8
            @test all(insupport(d, output))
            point = fill(NaN, 2)
            @test rand!(MersenneTwister(8), d, point) === point
            z = rand(MersenneTwister(8), product_distribution(fill(reference, 2)))
            @test point ≈ (direction == :target ? evaluate(C, z) : inverse(C, z)) atol = 1.0e-8
        end
    end
end

@testitem "ComposedMap bounded endpoint reference" setup = [TransportMapDistributionSetup] begin

    linear = LinearMap([0.5, -1.0], [2.0, 3.0])
    laplace = LaplaceMap([-1.0 0.2; 0.2 0.8; 1.2 -0.4; 0.4 0.1])
    for L in (linear, laplace, LinearMap(), LinearMap([0.5, -1.0], [-2.0, 3.0]))
        # M(y) = y, so the reference endpoints belong to the whole composition,
        # rather than the intermediate standardized coordinates L(z).
        pm = PolynomialMap(2, 1, Uniform(0.0, 1.0), IdentityRectifier())
        setcoefficients!(pm[1], [0.5, 0.5])
        setcoefficients!(pm[2], [0.5, 0.0, 0.5])
        for direction in (:target, :reference)
            TransportMaps.setforwarddirection!(pm, direction)
            C = ComposedMap(L, pm)
            d = TransportMapDistribution(C)
            transform(z) = direction == :target ? evaluate(C, z) : inverse(C, z)
            logdet = logabsdetjacobian(C, zeros(2))
            expected_logdensity = direction == :target ? -logdet : logdet
            expected_entropy = -expected_logdensity
            @test entropy(d) ≈ expected_entropy atol = 1.0e-8
            @test mean(d; quad = GaussLegendreWeights(2, C)) ≈ transform(fill(0.5, 2)) atol = 1.0e-7
            for z in ([0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5])
                x = transform(z)
                @test insupport(d, x)
                @test logpdf(d, x) ≈ expected_logdensity atol = 1.0e-8
            end
            for z in ([1.1, 0.5], [0.5, -0.1])
                x = transform(z)
                @test !insupport(d, x)
                @test logpdf(d, x) == -Inf
                @test pdf(d, x) == 0.0
            end
            @test all(insupport(d, rand(MersenneTwister(9), d, 8)))
        end
    end
end

@testitem "ComposedMap nonlinear distribution support" setup = [TransportMapDistributionSetup] begin

    laplace = LaplaceMap([-1.0 0.2; 0.2 0.8; 1.2 -0.4; 0.4 0.1])
    for L in (
            LinearMap([0.5, -1.0], [2.0, 3.0]), laplace,
            LinearMap([0.5, -1.0], [-2.0, 3.0]),
        )
        # Polynomial shear M(y) = (y₁, y₂ + y₁²) has determinant one.
        pm = PolynomialMap(2, 2, Uniform(-1.0, 1.0), IdentityRectifier())
        setcoefficients!(pm[1], [0.0, 1.0, 0.0])
        terms = [basis.multiindexset for basis in pm[2].basisfunctions]
        coefficients = zeros(length(terms))
        coefficients[findfirst(==([0, 0]), terms)] = 1 / 3
        coefficients[findfirst(==([2, 0]), terms)] = 2 / 3
        coefficients[findfirst(==([0, 1]), terms)] = 1.0
        setcoefficients!(pm[2], coefficients)
        for direction in (:target, :reference)
            TransportMaps.setforwarddirection!(pm, direction)
            C = ComposedMap(L, pm)
            d = TransportMapDistribution(C)
            transform(z) = direction == :target ? evaluate(C, z) : inverse(C, z)
            logdet = logabsdetjacobian(C, zeros(2))
            expected = -2log(2) + (direction == :target ? -logdet : logdet)
            for z in ([-1.0, -1.0], [1.0, 1.0], [0.5, -0.5], [-0.2, 0.3])
                x = transform(z)
                @test insupport(d, x)
                @test logpdf(d, x) ≈ expected atol = 1.0e-8
            end
            for z in ([1.1, 0.0], [0.0, -1.1])
                x = transform(z)
                @test !insupport(d, x)
                @test logpdf(d, x) == -Inf
            end
            @test entropy(d) ≈ -expected atol = 1.0e-8
            @test cov(d) ≈ cov(d; quad = GaussLegendreWeights(3, C)) atol = 1.0e-7
            @test var(d) ≈ diag(cov(d)) atol = 1.0e-10
        end
    end
end

@testitem "General ComposedMap distributions and joint references" setup = [TransportMapDistributionSetup] begin
    L = LinearMap([0.5, -1.0], [-2.0, 3.0])
    D = LinearMap([-0.2, 0.7], [0.5, 1.5])
    E = LinearMap([0.4, 0.3], [1.2, -0.8])
    references = (Normal(0.4, 1.7), MvNormal([0.3, -0.7], [1.4 0.3; 0.3 0.8]))
    X = [0.2 -0.3; -1.0 0.5; 0.0 0.0]'
    for layers in ((L,), (LinearMap(), L, D, E)), reference in references,
            direction in (:reference, :target)
        C = ComposedMap(ComposedMap(layers); reference = reference, forwarddirection = direction)
        d = TransportMapDistribution(C)
        # Compose the affine transformations independently of map evaluation.
        W, b = Matrix{Float64}(I, 2, 2), zeros(2)
        for layer in layers
            numberdimensions(layer) == 0 && continue
            W = Diagonal(inv.(layer.σ)) * W
            b = (b - layer.μ) ./ layer.σ
        end
        joint = reference isa Normal ? product_distribution(fill(reference, 2)) : reference
        μ = direction === :target ? W * mean(joint) + b : W \ (mean(joint) - b)
        A = direction === :target ? W : inv(W)
        expected = MvNormal(μ, A * cov(joint) * A')
        for statistic in (mean, var, std, cov, cor, entropy)
            @test statistic(d) ≈ statistic(expected) atol = 1.0e-10
            @test statistic(d; quad = TensorProductWeights(2, C)) ≈ statistic(expected) atol = 1.0e-10
        end
        @test mean(d; quad = GaussHermiteWeights(2, C)) ≈ μ
        @test pdf(d, X) ≈ pdf(expected, X)
        @test logpdf(d, X) ≈ logpdf(expected, X)
        @test loglikelihood(d, X) ≈ loglikelihood(expected, X)
        @test logpdf(d, X) ≈ logpullback(C, X')
        @test all(insupport(d, X))
        @test !insupport(d, [NaN, 0.0])
        @test !insupport(d, zeros(3))
        @test logpdf(d, [Inf, 0.0]) == -Inf
        @test_throws DimensionMismatch logpdf(d, zeros(3))
        Z = rand(MersenneTwister(37), joint, 5)
        samples = direction === :target ? W * Z .+ b : W \ (Z .- b)
        @test rand(MersenneTwister(37), d, 5) ≈ samples
        @test rand(MersenneTwister(37), d) ≈ samples[:, 1]
        buffer = fill(NaN, 2, 7)
        @test rand!(MersenneTwister(37), d, view(buffer, :, 2:6)) ≈ samples
        @test all(isnan, buffer[:, [1, 7]])
        @test size(rand(MersenneTwister(37), d, 0)) == (2, 0)
        mc = MonteCarloWeights(20, C)
        @test size(mc.points) == (20, 2)
        @test all(z -> insupport(joint, z), eachrow(mc.points))
    end
end

@testitem "ComposedMap distribution settings stay fixed" setup = [TransportMapDistributionSetup] begin
    P = PolynomialMap(1, 1, Normal(), IdentityRectifier(), HermiteBasis())
    Q = PolynomialMap(1, 1, Normal(), IdentityRectifier(), HermiteBasis())
    setcoefficients!(P, [1.0, 2.0])
    setcoefficients!(Q, [-0.5, 1.5])
    reference = Normal(0.4, 1.7)
    C = ComposedMap(P, Q, LinearMap(1); reference = reference, forwarddirection = :target)
    d = TransportMapDistribution(C)
    expected = Normal(3mean(reference) + 1, 3std(reference))
    for statistic in (mean, var, std)
        @test only(statistic(d)) ≈ statistic(expected)
    end
    @test entropy(d) ≈ entropy(expected)
    TransportMaps.setforwarddirection!(P, :reference)
    TransportMaps.setforwarddirection!(Q, :reference)
    @test C.forwarddirection === :target
    @test C.reference.densitytype === reference
    @test only(mean(d)) ≈ mean(expected)
    @test logpdf(d, [0.7]) ≈ logpdf(expected, 0.7)
    setcoefficients!(P, [2.0, 2.0])
    @test only(mean(d)) ≈ mean(expected) + 1.5
end

@testitem "ComposedMap distribution with custom nonlinear layers" setup = [TransportMapDistributionSetup, ComposedCustomLayer] begin
    for direction in (:reference, :target)
        C = ComposedMap(LinearMap(), CubicLayer(), LinearMap(2); forwarddirection = direction)
        d = TransportMapDistribution(C)
        reference = product_distribution(fill(Normal(), 2))
        z = [0.3, -0.2]
        x = direction === :target ? evaluate(C, z) : inverse(C, z)
        expected = logpdf(reference, z) + (direction === :target ? -1 : 1) * logabsdetjacobian(C, direction === :target ? z : x)
        @test logpdf(d, x) ≈ expected
        @test logpdf(d, x) ≈ logpullback(C, x)
        @test insupport(d, x)
        @test all(insupport(d, rand(MersenneTwister(38), d, 4)))
        if direction === :target
            @test mean(d) ≈ [0.0, 0.2] atol = 1.0e-10
            @test cov(d) ≈ [22.0 0.0; 0.0 1.08] atol = 1.0e-10
        end
    end
end

@testitem "ComposedMap distribution with marginal transformations" setup = [TransportMapDistributionSetup] begin
    P = MarginalMap([Uniform(-2.0, 4.0), LogNormal(0.2, 0.7)])
    C = ComposedMap(LinearMap(2), P, LinearMap([1.0, 0.0], [2.0, 3.0]); forwarddirection = :target)
    d = TransportMapDistribution(C)
    expected = product_distribution([Uniform(-1.5, 1.5), LogNormal(0.2 - log(3), 0.7)])
    X = [0.0 0.2; 0.5 1.0; -1.0 2.0]'
    @test logpdf(d, X) ≈ logpdf(expected, X)
    @test all(insupport(d, X))
    @test mean(d) ≈ mean(expected) atol = 1.0e-5
    @test cov(d; quad = GaussHermiteWeights(4, C)) ≈ cov(expected) atol = 1.0e-5
    @test entropy(d) ≈ entropy(expected) atol = 1.0e-5
    for x in ([-2.0, 1.0], [2.0, 1.0], [0.0, -1.0], [0.0, 0.0], [NaN, 1.0])
        @test !insupport(d, x)
        @test logpdf(d, x) == -Inf
        @test pdf(d, x) == 0.0
    end
    @test all(insupport(d, rand(MersenneTwister(39), d, 10)))

    # A source-domain restriction must also be handled when traversing forwards.
    bounded = MarginalMap([Uniform(-2.0, 4.0)]; reference = Uniform(0.0, 1.0))
    reverse = TransportMapDistribution(ComposedMap(bounded; forwarddirection = :reference, reference = Uniform(-2.0, 4.0)))
    @test logpdf(reverse, [0.4]) ≈ 0.0
    @test logpdf(reverse, [-0.1]) == -Inf
    @test !insupport(reverse, [1.1])

    marginal = MarginalMap([Uniform(-2.0, 4.0)])
    inverse_distribution = TransportMapDistribution(ComposedMap(inv(marginal)))
    @test logpdf(inverse_distribution, [0.5]) ≈ logpdf(Uniform(-2.0, 4.0), 0.5)
    for x in ([-3.0], [-2.0], [4.0], [5.0])
        @test !insupport(inverse_distribution, x)
        @test logpdf(inverse_distribution, x) == -Inf
    end
    target_distribution = TransportMapDistribution(
        ComposedMap(inv(marginal); forwarddirection = :target, reference = Uniform(-2.0, 4.0)),
    )
    @test logpdf(target_distribution, [0.5]) ≈ logpdf(Normal(), 0.5)
end

@testitem "ComposedMap distribution validates layers and references" setup = [TransportMapDistributionSetup] begin
    @test logpdf(TransportMapDistribution(ComposedMap(LinearMap(2))), zeros(2)) ≈ -log(2π)
    @test_throws ArgumentError TransportMapDistribution(ComposedMap(LinearMap()))
    @test_throws ArgumentError TransportMapDistribution(ComposedMap(LinearMap([0.0], [0.0])))
    @test_throws DimensionMismatch TransportMapDistribution(ComposedMap(LinearMap(2); reference = MvNormal(zeros(3), I)))
    @test_throws ArgumentError TransportMapDistribution(ComposedMap(LinearMap(2); reference = Poisson()))
    @test_throws ArgumentError TransportMapDistribution(ComposedMap(LinearMap(2); reference = product_distribution(fill(Poisson(), 2))))
    @test_throws ArgumentError TransportMapDistribution(ComposedMap(LinearMap(2); reference = MapTargetDensity(x -> -sum(abs2, x))))

    joint = product_distribution([Uniform(0.0, 1.0), Uniform(2.0, 4.0)])
    C = ComposedMap(LinearMap(2); reference = joint)
    d = TransportMapDistribution(C)
    @test logpdf(d, [0.5, 3.0]) ≈ logpdf(joint, [0.5, 3.0])
    @test !insupport(d, [-0.1, 3.0])
    @test all(insupport(d, rand(MersenneTwister(40), d, 5)))
    @test_throws ArgumentError mean(d)
    quad = MonteCarloWeights([0.0 2.0; 1.0 4.0], [0.5, 0.5])
    @test mean(d; quad = quad) ≈ [0.5, 3.0]
    @test entropy(d; quad = quad) ≈ log(2)
    @test size(MonteCarloWeights(10, C).points) == (10, 2)

    # An inverse must terminate for a point outside a polynomial layer's image.
    bounded = PolynomialMap(1, 3, Normal(), ExpRectifier(), HermiteBasis())
    setcoefficients!(bounded, [0.0, -1.0, 0.0, -1 / 3])
    d = TransportMapDistribution(ComposedMap(LinearMap(1), bounded; forwarddirection = :target))
    @test insupport(d, [0.25])
    @test !insupport(d, [10.0])
    @test logpdf(d, [10.0]) == -Inf

    for map in (bounded, ComposedMap(bounded))
        inverse_distribution = TransportMapDistribution(ComposedMap(inv(map)))
        @test logpdf(inverse_distribution, [0.25]) ≈ logpdf(d, [0.25])
        @test insupport(inverse_distribution, [0.25])
        @test !insupport(inverse_distribution, [10.0])
        @test logpdf(inverse_distribution, [10.0]) == -Inf
        @test pdf(inverse_distribution, [10.0]) == 0.0
        batch = logpdf(inverse_distribution, [0.25 10.0])
        @test batch[1] ≈ logpdf(d, [0.25])
        @test batch[2] == -Inf
    end

    invalid_linear = LinearMap([0.0], [0.0])
    for map in (inv(invalid_linear), inv(ComposedMap(invalid_linear)), InverseMap(InverseMap(invalid_linear)))
        @test_throws ArgumentError TransportMapDistribution(ComposedMap(map))
    end
    invalid_laplace = LaplaceMap(reshape([-1.0, 0.0, 1.0], :, 1))
    invalid_laplace.chol[1, 1] = 0.0
    @test_throws ArgumentError TransportMapDistribution(ComposedMap(inv(invalid_laplace)))

    inner = ComposedMap(LinearMap([1.0], [2.0]); reference = MapTargetDensity(x -> -sum(abs2, x)))
    outer = TransportMapDistribution(ComposedMap(inv(inner); reference = Normal()))
    @test logpdf(outer, [1.6]) ≈ logpdf(Normal(1.0, 2.0), 1.6)
end

@testitem "Distributions interface uses column batches" setup = [TransportMapDistributionSetup] begin
    pm = PolynomialMap(2, 1, Normal(0.4, 1.7), IdentityRectifier(), HermiteBasis())
    setcoefficients!(pm[1], [1.0, 1.5])
    setcoefficients!(pm[2], [-0.5, 0.3, 0.8])
    X = evaluate(pm, [0.0 0.0; 0.3 -0.7; 1.2 0.5])
    @testset "Distributions interface uses column batches" begin
        for direction in (:target, :reference)
            TransportMaps.setforwarddirection!(pm, direction)
            distribution = TransportMapDistribution(pm)
            @test logpdf(distribution, X[1, :]) ≈ logpullback(pm, X[1, :])
            @test logpdf(distribution, permutedims(X)) ≈ logpullback(pm, X)
            @test pdf(distribution, permutedims(X)) ≈ pullback(pm, X)
            @test loglikelihood(distribution, permutedims(X)) ≈ sum(logpullback(pm, X))
            @test_throws DimensionMismatch logpdf(distribution, [0.0])
            @test_throws DimensionMismatch logpdf(distribution, X)
        end
    end
end

@testitem "Explicit indices retain reference metadata" setup = [TransportMapDistributionSetup] begin
    indices = [[[0], [1]]]
    configurations = (
        (Uniform(-1.0, 1.0), LegendreBasis(), [0.0, 1.0]),
        (Uniform(0.0, 1.0), ShiftedLegendreBasis(), [0.5, 0.5]),
        (Normal(2.0, 3.0), HermiteBasis(), [0.0, 1.0]),
    )
    for (reference, basis, coefficients) in configurations
        map = PolynomialMap(indices, IdentityRectifier(), basis, reference)
        setcoefficients!(map, coefficients)
        @test map.reference.densitytype == reference
        @test map.forwarddirection == :target
        distribution = TransportMapDistribution(map)
        @test mean(distribution) ≈ [mean(reference)] atol = 1.0e-10
        @test var(distribution) ≈ [var(reference)] atol = 1.0e-10
        @test entropy(distribution) ≈ entropy(reference) atol = 1.0e-10
        for x in (-2.0, 0.25, 0.75, 2.0)
            @test logpdf(distribution, [x]) ≈ logpdf(reference, x) atol = 1.0e-10
        end
        generated = rand(MersenneTwister(919), distribution, 10)
        @test all(insupport(distribution, generated))
        @test all(value -> insupport(reference, value), generated)
    end
end

@testitem "Distribution log-density remains finite in the tails" setup = [TransportMapDistributionSetup] begin
    pm = DiagonalMap(1, 1, Normal(), IdentityRectifier(), HermiteBasis())
    setcoefficients!(pm, [0.0, 1.0])
    for direction in (:target, :reference)
        TransportMaps.setforwarddirection!(pm, direction)
        @test logpdf(TransportMapDistribution(pm), [40.0]) ≈ logpdf(Normal(), 40.0) atol = 1.0e-9
    end
end

@testitem "Transport-map support" setup = [TransportMapDistributionSetup] begin
    @testset "Shifted uniform support" begin
        for direction in (:target, :reference)
            pm = PolynomialMap(1, 1, Uniform(0.0, 1.0), IdentityRectifier(), ShiftedLegendreBasis())
            coefficients = direction == :target ? [11.0, 1.0] : [-4.75, 0.25]
            setcoefficients!(pm, coefficients)
            TransportMaps.setforwarddirection!(pm, direction)
            distribution = TransportMapDistribution(pm)

            for x in (10.0, 10.5, 11.0, 12.0)
                @test insupport(distribution, [x])
                @test logpdf(distribution, [x]) ≈ -log(2) atol = 1.0e-10
                @test logpullback(pm, [x]) ≈ -log(2) atol = 1.0e-10
            end
            for x in (0.0, 1.0, 9.0, 10.0 - 1.0e-10, 12.0 + 1.0e-10, 13.0, NaN, Inf, -Inf)
                @test !insupport(distribution, [x])
                @test logpdf(distribution, [x]) == -Inf
                @test pdf(distribution, [x]) == 0.0
                @test logpullback(pm, [x]) == -Inf
            end
            @test !insupport(distribution, Float64[])
            @test !insupport(distribution, [11.0, 11.0])
            @test insupport(distribution, [11])
            @test insupport(distribution, view([0.0, 11.0, 0.0], 2:2))
            @test insupport(distribution, [9.0 10.0 11.0 12.0 13.0]) ==
                [false, true, true, true, false]
            @test_throws DimensionMismatch insupport(distribution, zeros(2, 3))
        end
    end

    @testset "Triangular support is not a bounding box" begin
        for direction in (:target, :reference)
            pm = PolynomialMap(2, 1, Uniform(-1.0, 1.0), IdentityRectifier(), LegendreBasis())
            sign = direction == :target ? 1.0 : -1.0
            setcoefficients!(pm[1], [0.0, 1.0])
            setcoefficients!(pm[2], [0.0, sign, 1.0])
            TransportMaps.setforwarddirection!(pm, direction)
            distribution = TransportMapDistribution(pm)

            for x in ([0.0, 0.0], [0.5, 1.25], [-0.5, -1.25], [1.0, 2.0], [-1.0, -2.0])
                @test insupport(distribution, x)
            end
            for x in ([0.9, -0.9], [-0.9, 0.9], [0.0, 1.5], [1.1, 1.1])
                @test !insupport(distribution, x)
                @test logpdf(distribution, x) == -Inf
                @test pullback(pm, x) == 0.0
            end
        end
    end

    @testset "Curved conditional boundaries" begin
        for direction in (:target, :reference)
            pm = PolynomialMap(2, 2, Uniform(-1.0, 1.0), IdentityRectifier(), LegendreBasis())
            sign = direction == :target ? 1.0 : -1.0
            setcoefficients!(pm[1], [0.0, 1.0, 0.0])
            terms = [basis.multiindexset for basis in pm[2].basisfunctions]
            coefficients = zeros(length(terms))
            coefficients[findfirst(==([0, 0]), terms)] = sign / 3
            coefficients[findfirst(==([2, 0]), terms)] = 2 * sign / 3
            coefficients[findfirst(==([0, 1]), terms)] = 1.0
            setcoefficients!(pm[2], coefficients)
            TransportMaps.setforwarddirection!(pm, direction)
            distribution = TransportMapDistribution(pm)

            for x in ([0.0, 0.0], [0.5, 1.2], [0.5, -0.5], [1.0, 2.0], [-1.0, 0.0])
                @test insupport(distribution, x)
                @test logpdf(distribution, x) ≈ -2 * log(2) atol = 1.0e-10
            end
            for x in ([0.0, 1.5], [0.5, -0.9], [1.1, 1.0])
                @test !insupport(distribution, x)
                @test logpdf(distribution, x) == -Inf
                @test pullback(pm, x) == 0.0
            end
        end
    end

    @testset "Unbounded reference" begin
        pm = PolynomialMap(1, 1, Normal(), IdentityRectifier(), HermiteBasis())
        setcoefficients!(pm, [10.0, 2.0])
        distribution = TransportMapDistribution(pm)
        for direction in (:target, :reference)
            TransportMaps.setforwarddirection!(pm, direction)
            @test insupport(distribution, [-40.0])
            @test insupport(distribution, [40.0])
            @test insupport(distribution, [1.0e4])
            @test !insupport(distribution, [NaN])
            @test !insupport(distribution, [Inf])
            @test !insupport(distribution, [-Inf])
        end

        # This map has derivative exp(-z²), hence a bounded image despite its
        # normal reference. Points outside the image must terminate and fail.
        bounded_map = PolynomialMap(1, 3, Normal(), ExpRectifier(), HermiteBasis())
        setcoefficients!(bounded_map, [0.0, -1.0, 0.0, -1 / 3])
        bounded_distribution = TransportMapDistribution(bounded_map)
        @test insupport(bounded_distribution, [0.0])
        @test insupport(bounded_distribution, [0.25])
        @test !insupport(bounded_distribution, [10.0])
        @test !insupport(bounded_distribution, [-10.0])
        @test logpdf(bounded_distribution, [0.0]) ≈ logpdf(Normal(), 0.0)
        for x in ([10.0], [-10.0])
            @test logpdf(bounded_distribution, x) == -Inf
            @test pdf(bounded_distribution, x) == 0.0
            @test logpullback(bounded_map, x) == -Inf
            @test pullback(bounded_map, x) == 0.0
        end
        X = reshape([-10.0, 0.0, 10.0], :, 1)
        expected = [-Inf, logpdf(Normal(), 0.0), -Inf]
        @test logpullback(bounded_map, X) ≈ expected
        @test logpdf(bounded_distribution, permutedims(X)) ≈ expected


    end
end

@testitem "Shared inversion and centered variance" setup = [TransportMapDistributionSetup] begin

    struct InverseCountingRectifier <: AbstractRectifierFunction
        calls::Base.RefValue{Int}
    end
    function (rectifier::InverseCountingRectifier)(x::Real)
        rectifier.calls[] += 1
        return x
    end

    @testset "Log-density solves the inverse once" begin
        calls = Ref(0)
        pm = PolynomialMap(1, 1, Normal(), InverseCountingRectifier(calls), HermiteBasis())
        setcoefficients!(pm, [1.0, 2.0])
        distribution = TransportMapDistribution(pm)
        @test insupport(distribution, [2.5])
        support_calls = calls[]
        calls[] = 0
        result = logpdf(distribution, [2.5])
        # Density evaluation adds one diagonal-Jacobian evaluation to the same
        # inverse solve performed by insupport, without a second root search.
        @test calls[] == support_calls + 1
        @test result ≈ logpdf(Normal(1.0, 2.0), 2.5) atol = 1.0e-12
    end

    @testset "Variance is stable under large translations" begin
        scales = [2.0, 3.0]
        for reference in (Normal(0.4, 1.7), Uniform(-1.0, 1.0))
            basis = reference isa Normal ? HermiteBasis() : LegendreBasis()
            for offset in (1.0e8, 1.0e10), direction in (:target, :reference)
                pm = DiagonalMap(2, 1, reference, IdentityRectifier(), basis)
                setcoefficients!(pm[1], [offset, scales[1]])
                setcoefficients!(pm[2], [-offset, scales[2]])
                TransportMaps.setforwarddirection!(pm, direction)
                distribution = TransportMapDistribution(pm)
                expected = direction == :target ?
                    var(reference) .* scales .^ 2 : var(reference) ./ scales .^ 2
                tensor_quad = TensorProductWeights(2, pm)
                for quad in (SparseSmolyakWeights(3, pm), tensor_quad)
                    variances = var(distribution; quad = quad)
                    @test variances ≈ expected rtol = 1.0e-5 atol = 1.0e-6
                    @test variances ≈ diag(cov(distribution; quad = quad)) atol = 1.0e-12
                    @test std(distribution; quad = quad) ≈ sqrt.(expected) rtol = 1.0e-5 atol = 1.0e-6
                end
                @test var(distribution) ≈ expected rtol = 1.0e-5 atol = 1.0e-6
            end
        end
    end
end

@testitem "Guarded inversion at extreme scales" setup = [TransportMapDistributionSetup] begin
    using Logging

    @testset "Small residuals and reference coordinates" begin
        for (scale, reference, target) in (
                (1.0e-20, Normal(), 5.0e-21),
                (1.0e200, Normal(0.0, 1.0e-200), 1.0),
            )
            pm = PolynomialMap(1, 1, reference, IdentityRectifier(), HermiteBasis())
            setcoefficients!(pm, [0.0, scale])
            expected = [target / scale]
            reference_point = @test_logs min_level = Logging.Warn TransportMaps._reference_point_in_support(pm, [target])
            @test reference_point ≈ expected rtol = 1.0e-14 atol = 0.0
            expected_logpdf = logpdf(reference, only(expected)) - log(scale)
            @test logpullback(pm, [target]) ≈ expected_logpdf atol = 1.0e-12
            @test logpdf(TransportMapDistribution(pm), [target]) ≈ expected_logpdf atol = 1.0e-12

            # Polynomial layers in a composition use the same guarded inverse.
            composed = ComposedMap(LinearMap(1), pm; reference = reference, forwarddirection = :target)
            @test logpdf(TransportMapDistribution(composed), [target]) ≈ expected_logpdf atol = 1.0e-12
        end
    end

    @testset "Asymmetric endpoint residuals" begin
        for sign in (-1.0, 1.0)
            pm = PolynomialMap(1, 2, Uniform(-1.0, 1.0), ExpRectifier(), LegendreBasis())
            setcoefficients!(pm, sign .* [25 / 3, 0.0, 50 / 3])
            # M(0) = 0, while one endpoint has an output of order 1e20.
            # Its residual must not make the opposite endpoint look like a root.
            @test evaluate(pm, [0.0]) == [0.0]
            @test TransportMaps._reference_point_in_support(pm, [0.0]) == [0.0]
            @test logpullback(pm, [0.0]) ≈ -log(2.0) atol = 1.0e-12
            @test logpdf(TransportMapDistribution(pm), [0.0]) ≈ -log(2.0) atol = 1.0e-12
        end
    end
end

@testitem "BOD posterior density inversion" setup = [TransportMapDistributionSetup] begin
    using Logging

    times = [1, 2, 3, 4, 5]
    observations = [0.18, 0.32, 0.42, 0.49, 0.54]
    noise = sqrt(1.0e-3)
    function logposterior(θ)
        A = 0.4 + (1.2 - 0.4) * cdf(Normal(), θ[1])
        B = 0.01 + (0.31 - 0.01) * cdf(Normal(), θ[2])
        likelihood = sum(
            logpdf(Normal(A * (1 - exp(-B * t)), noise), value)
                for (t, value) in zip(times, observations)
        )
        return likelihood + logpdf(Normal(), θ[1]) + logpdf(Normal(), θ[2])
    end
    map = PolynomialMap(2, 3, Normal(), Softplus(), LinearizedHermiteBasis())
    optimize!(map, MapTargetDensity(logposterior), GaussHermiteWeights(3, map))
    posterior = TransportMapDistribution(map)

    # This is the plotting grid from the BOD documentation example. Previously
    # several inversions oscillated at round-off accuracy for 10,000 iterations.
    values = @test_logs min_level = Logging.Warn [
        pdf(posterior, [θ₁, θ₂])
            for θ₁ in range(-0.5, 1.5; length = 100), θ₂ in range(-0.5, 3.0; length = 100)
    ]
    @test all(isfinite, values)
    @test all(>=(0.0), values)
    @test maximum(values) > 0.0

    for point in ([-0.4393939393939394, 0.7727272727272727], [-0.03535353535353535, 0.13636363636363635])
        reference_point = TransportMaps._reference_point_in_support(map, point)
        @test !isnothing(reference_point)
        @test evaluate(map, reference_point) ≈ point atol = 1.0e-13
    end
end

@testitem "Density refitting updates distribution direction" setup = [TransportMapDistributionSetup] begin
    samples = reshape(collect(range(-2.0, 2.0; length = 101)), :, 1)
    expected = Normal(2.0, 3.0)
    target = MapTargetDensity(x -> logpdf(expected, x[1]))
    for use_precomputed in (false, true)
        map = PolynomialMap(1, 1)
        sample_result = optimize!(map, samples)
        @test Optim.converged(sample_result.optimization_results[1])
        @test map.forwarddirection == :reference
        # Retain the wrapper across refitting: it must follow the new direction.
        distribution = TransportMapDistribution(map)
        quadrature = GaussHermiteWeights(3, map)
        fitting_rule = use_precomputed ?
            PrecomputedMapBasis(map, quadrature.points, quadrature.weights) : quadrature
        result = optimize!(map, target, fitting_rule)
        @test Optim.converged(result)
        @test map.forwarddirection == :target
        @test mean(distribution) ≈ [mean(expected)] atol = 1.0e-5
        @test var(distribution) ≈ [var(expected)] atol = 1.0e-5
        @test entropy(distribution) ≈ entropy(expected) atol = 1.0e-5
        for x in (-1.0, 2.0, 5.0)
            @test logpdf(distribution, [x]) ≈ logpdf(expected, x) atol = 1.0e-5
        end
        generated = rand(MersenneTwister(918), distribution, 5000)
        @test size(generated) == (1, 5000)
        @test mean(generated) ≈ mean(expected) atol = 0.15
        @test std(generated) ≈ std(expected) atol = 0.15
    end
end

@testitem "Constructor 1: from fitted map" setup = [TransportMapDistributionSetup] begin
    # Test the basic constructor from a pre-fitted map

    # Test with PolynomialMap
    pmap = PolynomialMap(2, 2, Normal(), Softplus())
    d = TransportMapDistribution(pmap)
    @test d isa TransportMapDistribution
    @test length(d) == 2
    @test numberdimensions(d.map) == 2

    # Test with LinearMap
    lmap = LinearMap([1.0, 2.0], [0.5, 1.5])
    d_linear = TransportMapDistribution(lmap)
    @test d_linear isa TransportMapDistribution
    @test length(d_linear) == 2

    # Test with ComposedMap
    poly = PolynomialMap(2, 2)
    composed = ComposedMap(lmap, poly)
    d_composed = TransportMapDistribution(composed)
    @test d_composed isa TransportMapDistribution
    @test length(d_composed) == 2

    # Test error for zero-dimensional map
    @test_throws ArgumentError TransportMapDistribution(LinearMap())
    @test_throws ArgumentError TransportMapDistribution(LinearMap([0.0], [0.0]))
end

@testitem "Constructor 2: from samples (fixed-order)" setup = [TransportMapDistributionSetup] begin
    # Test fixed-order map construction from samples
    Random.seed!(42)

    # Simple 2D samples
    samples = randn(100, 2)

    # Test fixed-order construction (adaptive=false requires Integer order)
    d = TransportMapDistribution(samples, 3, false)
    @test d isa TransportMapDistribution
    @test length(d) == 2

    # Should be able to sample and evaluate densities
    new_samples = rand(d, 10)
    @test size(new_samples) == (2, 10)

    # Test with different orders
    d2 = TransportMapDistribution(samples, 5, false)
    @test d2 isa TransportMapDistribution
    @test length(d2) == 2

    # Test with use_linear_map=false
    d_no_linear = TransportMapDistribution(samples, 3, false; use_linear_map = false)
    @test d_no_linear isa TransportMapDistribution
    @test length(d_no_linear) == 2

    # Test with different reference distribution
    d_uniform = TransportMapDistribution(samples, 3, false; reference = Uniform(0, 1))
    @test d_uniform isa TransportMapDistribution
end

@testitem "Constructor 3: from samples (adaptive)" setup = [TransportMapDistributionSetup] begin
    # Test adaptive map construction from samples
    Random.seed!(43)

    samples = randn(100, 2)

    # Test adaptive construction with vector order
    d = TransportMapDistribution(samples, [5, 5], true; k_folds = 3)
    @test d isa TransportMapDistribution
    @test length(d) == 2

    # Should be able to sample and evaluate densities
    new_samples = rand(d, 10)
    @test size(new_samples) == (2, 10)

    test_point = [0.5, -0.3]
    logdens = logpdf(d, test_point)
    @test isfinite(logdens)

    # Test with use_linear_map=false
    d_no_linear = TransportMapDistribution(samples, [5, 5], true; use_linear_map = false, k_folds = 3)
    @test d_no_linear isa TransportMapDistribution
    @test length(d_no_linear) == 2

    # Test with different k_folds
    d_kfold = TransportMapDistribution(samples, [5, 5], true; k_folds = 5)
    @test d_kfold isa TransportMapDistribution

    # Test with 1D samples (adaptive)
    samples_1d = randn(100, 1)
    d_1d = TransportMapDistribution(samples_1d, 5, true; k_folds = 3)
    @test d_1d isa TransportMapDistribution
    @test length(d_1d) == 1
end

@testitem "Constructor 4: from target density (fixed-order)" setup = [TransportMapDistributionSetup] begin
    # Test fixed-order map construction from target density

    # Simple target density: standard normal in 2D
    logtarget(x) = logpdf(Normal(), x[1]) + logpdf(Normal(), x[2])

    # Create quadrature rule
    quadr = GaussHermiteWeights(3, 2)

    # Test fixed-order construction
    d = TransportMapDistribution(logtarget, quadr, 3, false)
    @test d isa TransportMapDistribution
    @test length(d) == 2

    # Should be able to sample and evaluate densities
    new_samples = rand(d, 10)
    @test size(new_samples) == (2, 10)

    # Test density evaluation
    test_point = [0.5, -0.3]
    logdens = logpdf(d, test_point)
    @test isfinite(logdens)
    dens = pdf(d, test_point)
    @test isfinite(dens) && dens >= 0

    # Test moments computation
    μ = mean(d)
    @test length(μ) == 2
    @test all(isfinite, μ)

    σ = std(d)
    @test length(σ) == 2
    @test all(isfinite, σ) && all(>(0), σ)

    # Test with different quadrature
    quadr_smolyak = SparseSmolyakWeights(3, 2)
    d_smolyak = TransportMapDistribution(logtarget, quadr_smolyak, 3, false)
    @test d_smolyak isa TransportMapDistribution
end

@testitem "Constructor 5: from target density (adaptive)" setup = [TransportMapDistributionSetup] begin
    # Test adaptive map construction from target density

    # Target density: banana-like shape
    logtarget(x) = logpdf(Normal(), x[1]) + logpdf(Normal(), x[2] - x[1]^2)

    # Create quadrature rule
    quadr = SparseSmolyakWeights(3, 2)

    # Test adaptive construction
    d = TransportMapDistribution(logtarget, quadr, 15, true)
    @test d isa TransportMapDistribution
    @test length(d) == 2

    # Should be able to sample and evaluate densities
    new_samples = rand(d, 10)
    @test size(new_samples) == (2, 10)

    # Test density evaluation
    test_point = [0.5, -0.3]
    logdens = logpdf(d, test_point)
    @test isfinite(logdens)

    # Test moments
    μ = mean(d)
    @test length(μ) == 2
    @test all(isfinite, μ)

    # Test support
    @test insupport(d, test_point)
    @test !insupport(d, [Inf, 0.0])

    # Test with validation quadrature different from optimization quadrature
    validation_quad = GaussHermiteWeights(2, 2)
    d_validation = TransportMapDistribution(
        logtarget, quadr, 12, true;
        validation = validation_quad
    )
    @test d_validation isa TransportMapDistribution
    @test length(d_validation) == 2
end

@testitem "Fitting constructors preserve reference and basis" setup = [TransportMapDistributionSetup] begin
    samples = reshape(collect(range(-3.0, 5.0; length = 60)), :, 1)
    reference = Normal(2, 3)
    target(x) = logpdf(Normal(1, 2), x[1])
    quadrature = GaussHermiteWeights(6, PolynomialMap(1, 1, reference))

    for adaptive in (false, true), use_linear_map in (false, true)
        d = TransportMapDistribution(
            samples, 2, adaptive; reference, basis = HermiteBasis(), use_linear_map, k_folds = 2,
        )
        polynomial = d.map isa ComposedMap ? d.map.polynomialmap : d.map
        @test d.map.reference.densitytype == reference
        @test TransportMaps.getbasis(polynomial[1]) isa HermiteBasis
        @test mean(evaluate(d.map, samples)) ≈ mean(reference) atol = 1.0e-5
        @test all(isfinite, logpdf(d, samples'))
    end

    for adaptive in (false, true)
        d = TransportMapDistribution(
            target, quadrature, 3, adaptive; reference, basis = HermiteBasis(),
        )
        @test d.map.reference.densitytype == reference
        @test TransportMaps.getbasis(d.map[1]) isa HermiteBasis
        @test all(isfinite, rand(MersenneTwister(105), d, 3))
    end

    # Keep the sample extrema in the training data for both folds.
    cv_samples = vcat(samples, repeat(samples[[1, end], :], 5))
    Random.seed!(105)
    d = TransportMapDistribution(cv_samples, [2], true; reference = Uniform(0, 1), k_folds = 2)
    @test d.map.reference.densitytype == Uniform(0, 1)
    @test TransportMaps.getbasis(d.map.polynomialmap[1]) isa ShiftedLegendreBasis
    @test all(isfinite, logpdf(d, samples'))

    uniform_quadrature = GaussLegendreWeights(8, 1)
    d_target = TransportMapDistribution(target, uniform_quadrature, 2; reference = Uniform(0, 1))
    @test d_target.map.reference.densitytype == Uniform(0, 1)
    @test TransportMaps.getbasis(d_target.map[1]) isa ShiftedLegendreBasis
end

@testitem "Constructor consistency checks" setup = [TransportMapDistributionSetup] begin
    # Verify that different constructors work together correctly
    Random.seed!(44)

    samples = randn(200, 2)

    # Constructor 2: from samples (fixed)
    d_samples_fixed = TransportMapDistribution(samples, 4, false)

    # Constructor 3: from samples (adaptive)
    d_samples_adaptive = TransportMapDistribution(samples, [4, 4], true; k_folds = 3)

    # All should produce valid distributions
    for d in [d_samples_fixed, d_samples_adaptive]
        # Test sampling works
        samps = rand(d, 5)
        @test size(samps) == (2, 5)

        # Test density evaluation works
        logdens = logpdf(d, [0.5, -0.3])
        @test isfinite(logdens)

        # Test moments work
        m = mean(d)
        @test length(m) == 2 && all(isfinite, m)
    end

    # Constructor 4 & 5: from target density
    logtarget(x) = logpdf(Normal(), x[1]) + logpdf(Normal(), x[2])
    quadr = GaussHermiteWeights(3, 2)

    d_target_fixed = TransportMapDistribution(logtarget, quadr, 4, false)
    d_target_adaptive = TransportMapDistribution(logtarget, quadr, 12, true)

    for d in [d_target_fixed, d_target_adaptive]
        samps = rand(d, 5)
        @test size(samps) == (2, 5)

        logdens = logpdf(d, [0.5, -0.3])
        @test isfinite(logdens)

        m = mean(d)
        @test length(m) == 2 && all(isfinite, m)
    end
end

@testitem "Constructor 2: edge cases for samples" setup = [TransportMapDistributionSetup] begin
    # Test edge cases and error conditions
    Random.seed!(45)

    samples_2d = randn(50, 2)
    samples_1d = randn(50, 1)

    # Test 1D samples with fixed order
    d_1d_fixed = TransportMapDistribution(samples_1d, 3, false)
    @test length(d_1d_fixed) == 1

    # Test 1D samples with adaptive (should convert int to vector)
    d_1d_adaptive = TransportMapDistribution(samples_1d, 5, true; k_folds = 2)
    @test length(d_1d_adaptive) == 1

    # Test with minimal samples
    small_samples = randn(10, 2)
    d_small = TransportMapDistribution(small_samples, 2, false)
    @test length(d_small) == 2

    # Test different rectifier functions
    d_softplus = TransportMapDistribution(samples_2d, 3, false; rectifier = Softplus())
    @test d_softplus isa TransportMapDistribution
end

@testitem "Constructor 4: edge cases for target density" setup = [TransportMapDistributionSetup] begin
    # Test edge cases for target-based constructors

    # Test with 1D target
    logtarget_1d(x) = logpdf(Normal(), x[1])
    quadr_1d = GaussHermiteWeights(3, 1)

    d_1d_fixed = TransportMapDistribution(logtarget_1d, quadr_1d, 3, false)
    @test length(d_1d_fixed) == 1

    d_1d_adaptive = TransportMapDistribution(logtarget_1d, quadr_1d, 8, true)
    @test length(d_1d_adaptive) == 1

    # Test with higher dimensions (3D)
    logtarget_3d(x) = logpdf(Normal(), x[1]) + logpdf(Normal(), x[2]) + logpdf(Normal(), x[3])
    quadr_3d = GaussHermiteWeights(3, 3)

    d_3d = TransportMapDistribution(logtarget_3d, quadr_3d, 2, false)
    @test length(d_3d) == 3

    # Test with non-standard target (uniform components)
    logtarget_mixed(x) = logpdf(Normal(), x[1]) + logpdf(Uniform(-1, 1), x[2])
    quadr_mixed = GaussHermiteWeights(3, 2)

    d_mixed = TransportMapDistribution(logtarget_mixed, quadr_mixed, 3, false)
    @test d_mixed isa TransportMapDistribution
end

@testitem "MarginalMap densities" setup = [TransportMapDistributionSetup] begin

    marginal = Normal(2.0, 3.0)
    P = MarginalMap([marginal])  # standard normal reference
    target = MapTargetDensity(x -> logpdf(marginal, x[1]))
    x = [2.0]
    @test logpullback(P, x) ≈ logpdf(marginal, x[1])

    z = [0.5]
    # The target mapped back to reference coordinates is standard normal.
    @test logpushforward(P, target, z) ≈ logpdf(Normal(), z[1])

end
