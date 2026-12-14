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

diagonal = DiagonalMap(2, 3)
no_mixed = NoMixedMap(2, 3)
hyperbolic = HyperbolicMap(2, 3, 0.5)
quad = LatinHypercubeWeights(50, 2)
Tadaptive, density_history = optimize_adaptive_transportmap(target, quad, 12)
Sadaptive, sample_histories, terms, folds = optimize_adaptive_transportmap(X, [3, 6], 5, L)

d_density = TransportMapDistribution(T)
d_samples = TransportMapDistribution(C)
x = [0.0, 0.0]
p_density = pdf(d_density, x)
p_samples = pdf(d_samples, x)
X_new = rand(MersenneTwister(2026), d_samples, 5)
