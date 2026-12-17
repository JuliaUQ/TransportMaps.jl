using TransportMaps, Distributions, Random
Random.seed!(42)
logtarget(x) = logpdf(Normal(), x[1]) + logpdf(Normal(), x[2] - x[1]^2)
target = MapTargetDensity(logtarget)

# Density fit: reference -> target
T = PolynomialMap(2, 2)
quadrature = SparseSmolyakWeights(2, T)
density_result = optimize!(T, target, quadrature)
Z = randn(1000, 2)
Xgenerated = evaluate(T, Z)

# Sample fit: target -> reference
Random.seed!(42)
U = randn(500, 2)
X = hcat(U[:, 1], U[:, 2] .+ U[:, 1] .^ 2)
L = LinearMap(X)
S = PolynomialMap(2, 2)
sample_result = optimize!(S, X, L)
C = S ∘ L
Zmapped = evaluate(C, X)

# Sparse and adaptive fits for Figure 3
using QuasiMonteCarlo: LatinHypercubeSample
total = PolynomialMap(2, 4)
hyperbolic = HyperbolicMap(2, 4, 0.5)
sampler = LatinHypercubeSample(Xoshiro(43))
quad = QuasiMonteCarloWeights(200, 2; sampler)
Tadaptive, density_history = optimize_adaptive_transportmap(target, quad, 12)
Random.seed!(44)
Sadaptive, sample_histories, terms, folds =
    optimize_adaptive_transportmap(X, [3, 6], 5, L)

# Density at the origin and draws from the fitted distribution
d_density = TransportMapDistribution(T)
d_samples = TransportMapDistribution(C)
x = [0.0, 0.0]
p_density = pdf(d_density, x)
p_samples = pdf(d_samples, x)
@info "Banana density at the origin" exact = 1 / (2π) p_density p_samples
X_new = rand(MersenneTwister(2026), d_samples, 5)
