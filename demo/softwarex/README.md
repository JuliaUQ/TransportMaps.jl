# SoftwareX examples

Run these commands from the TransportMaps.jl repository root. Both scripts
use the documentation environment and can be run independently.

Set up the environment once with the local checkout of TransportMaps.jl.

```sh
julia --project=docs -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
```

To run the code from Listings 1–4, use

```sh
julia --project=docs demo/softwarex/snippets.jl
```

To regenerate Figures 2–4 as PDFs in `demo/softwarex/figures/`, run

```sh
julia --project=docs demo/softwarex/examples.jl
```
