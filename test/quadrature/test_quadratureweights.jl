@testsnippet QuadratureWeightsSetup begin
    using TransportMaps
    using Test
    using Distributions
    import TransportMaps.QuasiMonteCarlo as QMC

end

@testitem "QuadratureWeights" setup = [QuadratureWeightsSetup] begin

    @testset "TensorProductWeights" begin

        @testset "GaussHermite" begin
            tp_gh = TensorProductWeights(2, 2, GaussHermiteKnots())
            @test isa(tp_gh, TensorProductWeights{GaussHermiteKnots})
            n = 2^2 + 1
            @test size(tp_gh.points, 1) == n^2  # n^d points for d=2
            @test size(tp_gh.points, 2) == 2
            @test length(tp_gh.weights) == n^2

            @test all(tp_gh.weights .> 0)
            @test all(isfinite.(tp_gh.weights))

            # GaussHermiteWeights constructor
            gh = GaussHermiteWeights(2, 2)
            @test isa(gh, TensorProductWeights{GaussHermiteKnots})
            @test size(gh.points, 1) == n^2  # n^d points for d=2
            @test size(gh.points, 2) == 2
            @test length(gh.weights) == n^2

            # Knots from map
            P = PolynomialMap(2, 2) # Normal reference
            weights = TensorProductWeights(2, P) # Normal
            @test eltype(weights) == GaussHermiteKnots

            # Knots from map with GaussHermiteWeights constructor
            gh_map = GaussHermiteWeights(2, P)
            @test size(gh_map.points, 1) == n^2  # n^d points for d=2
            @test size(gh_map.points, 2) == 2
            @test length(gh_map.weights) == n^2

            # Map-derived quadrature must use the configured Normal parameters.
            P_nonstandard = PolynomialMap(1, 2, Normal(2, 3), Softplus(), HermiteBasis())
            gh_nonstandard = GaussHermiteWeights(2, P_nonstandard)
            @test sum(gh_nonstandard.weights .* gh_nonstandard.points[:, 1]) ≈ 2.0
            @test sum(
                gh_nonstandard.weights .* (gh_nonstandard.points[:, 1] .- 2.0) .^ 2
            ) ≈ 9.0

            tensor_nonstandard = TensorProductWeights(2, P_nonstandard)
            @test tensor_nonstandard.points == gh_nonstandard.points
            @test tensor_nonstandard.weights == gh_nonstandard.weights

            # Knots from map with uniform density
            P_uniform = PolynomialMap(2, 2, Uniform(), Softplus(), ShiftedLegendreBasis())
            @test_throws "GaussHermiteWeights requires Normal" GaussHermiteWeights(2, P_uniform)
        end

        @testset "GaussLegendre" begin
            tp_gl = TensorProductWeights(2, 2, GaussLegendreKnots())
            @test isa(tp_gl, TensorProductWeights{GaussLegendreKnots})
            n = 2^2 + 1
            @test size(tp_gl.points, 1) == n^2  # n^d points for d=2
            @test size(tp_gl.points, 2) == 2
            @test length(tp_gl.weights) == n^2

            @test all(tp_gl.weights .> 0)
            @test all(isfinite.(tp_gl.weights))

            # GaussLegendreWeights constructor
            gl = GaussLegendreWeights(2, 2)
            @test isa(gl, TensorProductWeights{GaussLegendreKnots})
            @test size(gl.points, 1) == n^2  # n^d points for d=2
            @test size(gl.points, 2) == 2
            @test length(gl.weights) == n^2

            # Knots from map
            P_uniform = PolynomialMap(2, 2, Uniform(), Softplus(), ShiftedLegendreBasis())
            weights = GaussLegendreWeights(2, P_uniform) # Normal
            @test eltype(weights) == GaussLegendreKnots

            # Knots from map with GaussLegendreWeights constructor
            gh_map = GaussLegendreWeights(2, P_uniform)
            @test size(gh_map.points, 1) == n^2  # n^d points for d=2
            @test size(gh_map.points, 2) == 2
            @test length(gh_map.weights) == n^2

            # Knots from map with normal density
            P_normal = PolynomialMap(2, 2, Normal())
            @test_throws "GaussLegendreWeights requires Uniform" GaussLegendreWeights(2, P_normal)

        end

    end

    @testset "SparseSmolyakWeights" begin

        sparse = SparseSmolyakWeights(2, 2)
        @test isa(sparse, SparseSmolyakWeights{GaussHermiteKnots})
        @test size(sparse.points, 2) == 2
        @test length(sparse.weights) == size(sparse.points, 1)
        @test sum(sparse.weights) ≈ 1.0 atol = 1.0e-10

        sparse_tm = SparseSmolyakWeights(2, PolynomialMap(2, 2))
        @test isa(sparse_tm, SparseSmolyakWeights{GaussHermiteKnots})

        sparse_legendre = SparseSmolyakWeights(2, 2, GaussLegendreKnots())
        @test isa(sparse_legendre, SparseSmolyakWeights{GaussLegendreKnots})

        sparse_tm_2 = SparseSmolyakWeights(2, PolynomialMap(1, 2, Uniform(), Softplus(), ShiftedLegendreBasis()))
        @test isa(sparse_legendre, SparseSmolyakWeights{GaussLegendreKnots})

    end

    @testset "MonteCarloWeights" begin
        # Test basic construction
        mcw = MonteCarloWeights(100, 3)
        @test mcw isa AbstractQuadratureWeights
        @test size(mcw.points, 1) == 100  # Number of points
        @test size(mcw.points, 2) == 3  # Dimension
        @test length(mcw.weights) == 100

        # Test uniform weights
        @test all(mcw.weights .≈ 1 / 100)

        # Test different dimensions
        mcw_1d = MonteCarloWeights(50, 1)
        @test size(mcw_1d.points, 1) == 50
        @test size(mcw_1d.points, 2) == 1
        @test all(mcw_1d.weights .≈ 1 / 50)

        mcw_5d = MonteCarloWeights(200, 5)
        @test size(mcw_5d.points, 1) == 200
        @test size(mcw_5d.points, 2) == 5
        @test all(mcw_5d.weights .≈ 1 / 200)

        mcw_tm = MonteCarloWeights(30, PolynomialMap(2, 2))
        @test all(mcw_tm.weights .> 0)
        @test isa(mcw_tm.distribution, Normal)

        mcw_tm = MonteCarloWeights(30, PolynomialMap(2, 2, Uniform(), Softplus(), ShiftedLegendreBasis()))
        @test all(mcw_tm.weights .> 0)
        @test isa(mcw_tm.distribution, Uniform)

        mcw_samp = MonteCarloWeights(randn(10, 2))
        @test all(mcw_samp.weights .> 0)
    end

    @testset "QuasiMonteCarloWeights" begin
        sampler = QMC.SobolSample()
        rule = QuasiMonteCarloWeights(16, 2; sampler)
        @test rule.sampler === sampler
        @test rule.distribution == Normal()
        @test rule.weights == fill(1 / 16, 16)
        @test rule.points == quantile.(Normal(), permutedims(QMC.sample(16, 2, sampler)))
        @test occursin("SobolSample", sprint(show, rule))

        is_lhs(::QuasiMonteCarloWeights) = false
        is_lhs(::LatinHypercubeWeights) = true
        @test !is_lhs(rule)
        @test is_lhs(QuasiMonteCarloWeights(16, 2))
        @test is_lhs(LatinHypercubeWeights(16, 2))

        dist = Normal(2, 3)
        map = PolynomialMap(2, 2, dist, Softplus(), HermiteBasis())
        mapped = QuasiMonteCarloWeights(16, map; sampler)
        @test mapped.distribution == dist
        @test mapped.points ≈ 2 .+ 3 .* rule.points
        @test QuasiMonteCarloWeights(16, map, sampler).points == mapped.points
        @test QuasiMonteCarloWeights(16, 2, dist, sampler).points == mapped.points

        # A vector of eight samples represents eight rows in one dimension.
        vdc = QMC.VanDerCorputSample(base = 2)
        one_d = QuasiMonteCarloWeights(8, 1, Uniform(); sampler = vdc)
        @test size(one_d.points) == (8, 1)
        @test vec(one_d.points) == vec(QMC.sample(8, 1, vdc))

        # Lattice rules include the origin, which is valid on bounded supports.
        lattice = QMC.LatticeRuleSample()
        @test_throws "non-finite" QuasiMonteCarloWeights(16, 2; sampler = lattice)
        bounded = QuasiMonteCarloWeights(16, 2, Uniform(); sampler = lattice)
        @test bounded.points[1, :] == zeros(2)
        @test_throws ArgumentError QuasiMonteCarloWeights(0, 2; sampler)
        @test_throws ArgumentError QuasiMonteCarloWeights(16, 0; sampler)

        reference = MvNormal([1.0, -2.0], [4.0 2.0; 2.0 10.0])
        composed = ComposedMap(LinearMap(2); reference)
        correlated = QuasiMonteCarloWeights(16, composed; sampler)
        @test correlated.distribution == reference
        @test correlated.points ≈ rule.points * [2 1; 0 3] .+ [1 -2]
        @test LatinHypercubeWeights(16, composed) isa LatinHypercubeWeights
        @test_throws DimensionMismatch QuasiMonteCarloWeights(16, 3, reference)
    end

    @testset "LatinHypercubeWeights" begin
        # Test basic construction
        lhw = LatinHypercubeWeights(20, 2)
        @test lhw isa AbstractQuadratureWeights
        @test size(lhw.points, 1) == 20  # Number of points
        @test size(lhw.points, 2) == 2  # Dimension
        @test length(lhw.weights) == 20

        # Test uniform weights
        @test all(lhw.weights .≈ 1 / 20)

        # Test 1D case
        lhw_1d = LatinHypercubeWeights(15, 1)
        @test size(lhw_1d.points, 1) == 15
        @test size(lhw_1d.points, 2) == 1
        @test all(lhw_1d.weights .≈ 1 / 15)

        # Test higher dimensions
        lhw_4d = LatinHypercubeWeights(25, 4)
        @test size(lhw_4d.points, 1) == 25
        @test size(lhw_4d.points, 2) == 4
        @test all(lhw_4d.weights .≈ 1 / 25)

        lhw_tm = LatinHypercubeWeights(30, PolynomialMap(2, 2))
        @test all(lhw_tm.weights .> 0)
        @test isa(lhw_tm.distribution, Normal)

        lhw_tm = LatinHypercubeWeights(30, PolynomialMap(2, 2, Uniform(), Softplus(), ShiftedLegendreBasis()))
        @test all(lhw_tm.weights .> 0)
        @test isa(lhw_tm.distribution, Uniform)

        # Each coordinate must hit every equal-probability stratum exactly once.
        for rule in (lhw_1d, lhw_4d, lhw_tm, LatinHypercubeWeights(50, 2))
            n = size(rule.points, 1)
            for coordinate in eachcol(rule.points)
                strata = floor.(Int, n .* cdf.(rule.distribution, coordinate))
                @test sort(strata) == 0:(n - 1)
            end
        end
    end


    @testset "Show" begin
        ghw = GaussHermiteWeights(3, 1)
        @test_nowarn sprint(show, ghw)
        @test_nowarn sprint(print, ghw)
        @test_nowarn display(ghw)

        mcw = MonteCarloWeights(10, 1)
        @test_nowarn sprint(show, mcw)
        @test_nowarn sprint(print, mcw)
        @test_nowarn display(mcw)

        lhw = LatinHypercubeWeights(5, 1)
        @test_nowarn sprint(show, lhw)
        @test_nowarn sprint(print, lhw)
        @test_nowarn display(lhw)

        ssw = SparseSmolyakWeights(2, 1)
        @test_nowarn sprint(show, ssw)
        @test_nowarn sprint(print, ssw)
        @test_nowarn display(ssw)
    end


end
