# SoftwareX examples

Run these commands from the TransportMaps.jl repository root. Both scripts
use the documentation environment.

Set up the environment once with the local checkout of TransportMaps.jl.

```sh
julia --project=docs -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
```

To run the code from Listings 1–3 and the distribution calls, use

```sh
julia --project=docs demo/softwarex/snippets.jl
```

To regenerate Figures 2, 3 and 5 as PDFs in `demo/softwarex/figures/`, run

```sh
julia --project=docs demo/softwarex/examples.jl
```

The plotting script includes `snippets.jl`. In Figure 3 the sample data use
seed 42 and the five cross-validation folds use seed 44. Listing 3 passes
`LatinHypercubeSample(Xoshiro(43))` to `QuasiMonteCarloWeights` so the
200-point design is independent of those draws. The script checks the
strata, compares the density fit with Gauss–Hermite quadrature and plots
training and validation losses averaged over all five folds.

For Figure 5 the script compares posterior means from 1,200 mapped draws
with direct integration over the load magnitude and position.
