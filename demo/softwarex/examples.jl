using TransportMaps, Distributions, Optim, Random, Statistics
using CairoMakie
using LaTeXStrings

# Set figure export path
const figure_dir = joinpath(@__DIR__, "figures")
mkpath(figure_dir)

# Define figure sizes
const inch = 96
const pt = 4 / 3
const cm = inch / 2.54;

# Set theme
plot_theme = merge(
    Theme(;
        fonts = (; regular = "Rotis Sans"), fontsize = 9, Axis = (; titlefont = :regular, titlesize = 11)
    ),
    transportmap_theme()
)
set_theme!(plot_theme)


# The same seed, samples, and fitting calls as Listings 1 and 2.
Random.seed!(42)
logbanana(x) = logpdf(Normal(), x[1]) + logpdf(Normal(), x[2] - x[1]^2)
banana = MapTargetDensity(logbanana)
T = PolynomialMap(2, 2)
quadrature = SparseSmolyakWeights(2, T)
density_result = optimize!(T, banana, quadrature)
Z = randn(1000, 2)
Xgenerated = evaluate(T, Z)

Random.seed!(42)
U = randn(500, 2)
X = hcat(U[:, 1], U[:, 2] .+ U[:, 1] .^ 2)
L = LinearMap(X)
S = PolynomialMap(2, 2)
sample_result = optimize!(S, X, L)
C = ComposedMap(L, S)
Zmapped = evaluate(C, X)
Xnew = inverse(C, randn(500, 2))
Sadaptive, sample_histories, terms, folds = optimize_adaptive_transportmap(X, [3, 6], 5, L)
quad = LatinHypercubeWeights(50, 2)
Tadaptive, density_history = optimize_adaptive_transportmap(banana, quad, 12)
@assert all(isfinite, Xgenerated) && all(isfinite, Zmapped) && all(isfinite, Xnew)

function map_transition!(position, label; arrow = L"\longrightarrow", width = 32, arrowstrokewidth = 0.0)
    transition = GridLayout(
        position; width, height = 40, halign = :center, valign = :center,
        tellwidth = false, tellheight = false,
    )
    Label(transition[1, 1], label; fontsize = 12, tellwidth = false, tellheight = false)
    with_theme(Theme(Text = (; strokewidth = arrowstrokewidth, strokecolor = theme(:textcolor)[]))) do
        Label(transition[2, 1], arrow; fontsize = 12, tellwidth = false, tellheight = false)
    end
    rowsize!(transition, 1, 12)
    rowsize!(transition, 2, 12)
    rowgap!(transition, 0)
    return transition
end

## Figure 2: forward density-fit grids and reverse sample-fit diagnostics.
rng = MersenneTwister(2026)
V = randn(rng, 500, 2)
Xvalidation = hcat(V[:, 1], V[:, 2] .+ V[:, 1] .^ 2)
reference_validation = evaluate(C, Xvalidation)
generated_validation = inverse(C, randn(rng, 500, 2))
banana_fig = Figure(size = (9cm, 9cm))
ref_limits = ((-3, 3), (-3, 3))
target_limits = ((-3, 3), (-3, 7))
ref_grid_ax = Axis(
    banana_fig[1, 1]; title = "Density fit: reference grid",
    xlabel = "z₁", ylabel = "z₂", limits = ref_limits, aspect = 1
)
target_grid_ax = Axis(
    banana_fig[1, 3]; title = "Density fit: mapped grid",
    xlabel = "x₁", ylabel = "x₂", limits = target_limits, aspect = 1
)
grid = range(-2, 2; length = 101)
mappingplot!(
    ref_grid_ax, LinearMap(zeros(2), ones(2)), (grid, grid);
    gridlines = 9, color = :steelblue, linewidth = 1
)
mappingplot!(
    target_grid_ax, T, (grid, grid);
    gridlines = 9, color = :orange, linewidth = 1
)
ref_sample_ax = Axis(
    banana_fig[2, 1]; title = "Sample fit: mapped validation",
    xlabel = "z₁", ylabel = "z₂", limits = ref_limits, aspect = 1
)
target_sample_ax = Axis(
    banana_fig[2, 3]; title = "Sample fit: generated draws",
    xlabel = "x₁", ylabel = "x₂", limits = target_limits, aspect = 1
)
sampleplot!(ref_sample_ax, reference_validation; color = (:orange, 0.5), markersize = 5)
xs, ys = range(-3, 3; length = 101), range(-3, 3; length = 101)
# contour!(ref_sample_ax, xs, ys, [pushforward(S, banana, [x,y]) for x in xs, y in ys];
#     levels=[0.02, 0.06, 0.12], color=:black, linewidth=1.5)
sampleplot!(target_sample_ax, generated_validation; color = (:steelblue, 0.5), markersize = 5)
xs, ys = range(-3, 3; length = 101), range(-3, 7; length = 101)
contour!(
    target_sample_ax, xs, ys, [pullback(C, [x, y]) for x in xs, y in ys];
    levels = [0.02, 0.06, 0.12], color = :black, linewidth = 1, linestyle = :dash,
)
map_transition!(banana_fig[1, 2], L"T"; width = 18, arrowstrokewidth = 0.25)
map_transition!(banana_fig[2, 2], L"S"; arrow = L"\longleftarrow", width = 18, arrowstrokewidth = 0.25)
Legend(
    banana_fig[3, 1:3],
    [
        [
            [
                LineElement(color = color, linewidth = 1),
                MarkerElement(color = (color, 0.5), marker = :circle, markersize = 5),
            ]
                for color in (:steelblue, :orange)
        ]...,
        LineElement(color = :black, linewidth = 1, linestyle = :dash),
    ],
    ["Map input", "Mapped output", "Approximated density"];
    orientation = :horizontal, framevisible = false, tellwidth = false,
)
colsize!(banana_fig.layout, 2, 18)
colgap!(banana_fig.layout, 2)
rowgap!(banana_fig.layout, 4)
# display(banana_fig)
save(joinpath(figure_dir, "banana-workflows.pdf"), banana_fig)

## Figure 3: explicit sparse index geometry and actual adaptive histories.
# Check the effect of quadrature while holding the selected basis fixed.
refitted = deepcopy(Tadaptive)
refit_result = optimize!(refitted, banana, GaussHermiteWeights(4, 2))
grid_asymmetry(M) = abs(evaluate(M, [-2.0, 0.0])[2] - evaluate(M, [2.0, 0.0])[2])
@info "Adaptive density-fit grid asymmetry" latin_hypercube = grid_asymmetry(Tadaptive) gauss_hermite = grid_asymmetry(refitted) converged = Optim.converged(refit_result)

index_maps = (PolynomialMap(2, 4), HyperbolicMap(2, 4, 0.5), Tadaptive, Sadaptive.polynomialmap)
optimize!(index_maps[1], banana, quadrature)
optimize!(index_maps[2], banana, quadrature)
index_sets = map(M -> getmultiindexsets(M[2]), index_maps)
index_max = max(4, maximum(maximum, index_sets))
adaptive_fig = Figure(size = (16cm, 13.5cm))
index_labels = ("Total order", "Hyperbolic, q = 0.5", "Adaptive density fit", "Adaptive sample fit")
for i in eachindex(index_sets)
    indices = index_sets[i]
    ax = Axis(
        adaptive_fig[1, i]; title = "$(index_labels[i])\n$(size(indices, 1)) terms",
        xlabel = "α₁", ylabel = "α₂", aspect = DataAspect(),
        limits = ((-0.5, index_max + 0.5), (-0.5, index_max + 0.5)),
        xticks = 0:index_max, yticks = 0:index_max
    )
    scatter!(ax, indices[:, 1], indices[:, 2]; color = :steelblue, markersize = 10)
    ax2 = Axis(
        adaptive_fig[2, i];
        xlabel = "x₁", ylabel = "x₂", aspect = DataAspect(),
        limits = ((-3, 3), (-3, 7)), xticks = -3:3, yticks = 0:2:6
    )
    mappingplot!(
        ax2, i == 4 ? Sadaptive^-1 : index_maps[i], (range(-2, 2; length = 101), range(-2, 2; length = 101));
        gridlines = 9, color = i == 4 ? :steelblue : :orange, linewidth = 1
    )
end
history_layout = GridLayout(adaptive_fig[3, 1:4])
density_ax = Axis(
    history_layout[1, 1]; title = "Density fit",
    xlabel = "Enrichment step", ylabel = "Density-fit objective", xticks = 1:2:length(density_history.maps)
)
convergenceplot!(density_ax, density_history, linewidth = 1)
sample_ax = Axis(
    history_layout[1, 2]; title = "Sample fit: component 2",
    xlabel = "Number of terms", ylabel = "Negative log-likelihood", xticks = 1:8
)
best_fold = folds[2]
res_best = sample_histories[2][best_fold]
convergenceplot!(sample_ax, res_best; show_test = true, linewidth = 1)
axislegend(sample_ax; position = :rt)
save(joinpath(figure_dir, "sparse-adaptive.pdf"), adaptive_fig)


## Figure 4: Sequential Inference
b, h, L = 0.2, 0.1, 10.0 # m
E = 210.0e9 # Pa
I = b * h^3 / 12 # m^4
beam_model(θ) = θ[2] * (θ[1] * L)^2 * (3 * L - θ[1] * L) / (6 * E * I)

sequential_prior = MarginalMap([Beta(10, 3), Normal(1000, 300)])
sequential_reference = sequential_prior.reference
logprior(θ) = logpdf(sequential_prior, θ)

σ = 0.01 # m
observations = [
    0.04700676518380301,
    0.05567472107255563,
    0.06033689503633009,
    0.035675890874077895,
]

loglikelihood(θ, y) = logpdf(Normal(beam_model(θ), σ), y)
logposterior(θ, k) = logprior(θ) +
    sum(loglikelihood(θ, observations[i]) for i in 1:k; init = 0.0)

function assimilate_observation(
        previous, observation, quadrature; degree = 2,
    )
    # Express the new likelihood in reference coordinates.
    logupdate(z) = logpdf(sequential_reference, z) +
        loglikelihood(evaluate(previous, z), observation)
    update_target = MapTargetDensity(logupdate)

    # Fit a fresh correction, keeping the previous transport fixed.
    correction = PolynomialMap(
        2, degree, Normal(), ShiftedELU(), HermiteBasis(),
    )
    result = optimize!(
        correction, update_target, quadrature;
        options = Optim.Options(iterations = 250, g_tol = 1.0e-7),
        δ = 0.0,
    )

    # The new correction acts first in evaluation order.
    posterior = ComposedMap(
        correction, previous; forwarddirection = :target,
    )
    return posterior, result
end

prior_map = ComposedMap(sequential_prior; forwarddirection = :target)
posterior_maps = ComposedMap[prior_map]
fit_results = []
quadrature = GaussHermiteWeights(4, 2)

for observation in observations
    posterior, result = assimilate_observation(
        posterior_maps[end], observation, quadrature,
    )
    push!(posterior_maps, posterior)
    push!(fit_results, result)
end

reference_samples = randn(MersenneTwister(42), 1200, 2)
reference_map = ComposedMap(LinearMap(2); forwarddirection = :target)
all_stage_maps = [reference_map; posterior_maps]
# Keep every update in the inference, but omit the intermediate panels.
shown_stages = [1, 2, 3, length(all_stage_maps)]
plot_maps = all_stage_maps[shown_stages]
stage_samples = map(M -> evaluate(M, reference_samples), plot_maps)

stage_titles = ["Reference", "Prior", ["Posterior $k" for k in eachindex(observations)]...][shown_stages]
transition_labels = [L"P", "1 update", "$(length(observations) - 1) updates"]
transition_arrows = [L"\longrightarrow", L"\longrightarrow", L"\longrightarrow\;\cdots\;\longrightarrow"]
transition_widths = [18, 48, 54]
plot_columns = length(plot_maps)
stage_colors = clamp.(reference_samples[:, 1], -2.5, 2.5)
plot_limits = (0.2, 1.0, 0.0, 2500.0)
stage_limits = [k == 1 ? (-3.0, 3.0, -3.0, 3.0) : plot_limits for k in eachindex(plot_maps)]
stage_density_grids = map(eachindex(plot_maps)) do k
    stage = shown_stages[k]
    limits = stage_limits[k]
    xs = range(limits[1], limits[2]; length = 101)
    ys = range(limits[3], limits[4]; length = 101)
    logdensity = [stage == 1 ? logpdf(sequential_reference, [x, y]) : logposterior([x, y], stage - 2) for x in xs, y in ys]
    density = exp.(logdensity .- maximum(logdensity))
    (; xs, ys, density)
end
function sequential_plot_frame()
    fig = Figure(size = (16cm, 5cm))
    panels = map(eachindex(plot_maps)) do k
        ax = Axis(fig[1, 2k - 1]; title = stage_titles[k], xlabel = k == 1 ? L"z_1" : L"a", ylabel = k == 1 ? L"z_2" : L"F\;[\mathrm{N}]", aspect = 1, xticks = k == 1 ? (-3:3:3) : (0.2:0.4:1.0), yticks = k == 1 ? (-3:3:3) : (0:1000:2000), xgridvisible = true, ygridvisible = true, xminorgridvisible = false, yminorgridvisible = false)
        ax.ylabelvisible = k <= 2
        ax.yticklabelsvisible = k <= 2
        limits!(ax, stage_limits[k]...)
        ax
    end
    for k in eachindex(transition_labels)
        map_transition!(
            fig[1, 2k], transition_labels[k];
            arrow = transition_arrows[k], width = transition_widths[k],
            arrowstrokewidth = 0.25,
        )
    end
    for column in 1:plot_columns
        colsize!(fig.layout, 2column - 1, Auto(1))
        column < plot_columns && colsize!(fig.layout, 2column, transition_widths[column])
    end
    colgap!(fig.layout, 2)
    rowgap!(fig.layout, 4)
    return fig, panels
end

beam_fig, panels = sequential_plot_frame()
for k in eachindex(plot_maps)
    grid_plt = stage_density_grids[k]
    scatter!(panels[k], stage_samples[k][:, 1], stage_samples[k][:, 2]; color = stage_colors, colormap = :viridis, markersize = 2.5, colorrange = (-2.5, 2.5))
    contour!(panels[k], grid_plt.xs, grid_plt.ys, grid_plt.density; levels = [0.1, 0.35, 0.7], color = (theme(:textcolor)[], 0.65), linewidth = 1.4)
end

save(joinpath(figure_dir, "beam-sequential.pdf"), beam_fig)
