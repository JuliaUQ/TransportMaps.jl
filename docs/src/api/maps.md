# Maps

In Julia, `names(TransportMaps)` lists the package's exported names. Use REPL
help mode to look up a binding, as in `?TransportMaps.jacobian`.

## Index

```@index
Pages = ["maps.md"]
```

## Types

```@docs
PolynomialMap
PolynomialMapComponent
LinearMap
LaplaceMap
ComposedMap
MarginalMap
```

## Functions

```@docs
Base.:∘(::AbstractTransportMap, ::AbstractTransportMap)
evaluate
inverse
forwarddirection
jacobian
inverse_jacobian
logabsdetjacobian
gradient_z
logpushforward
logpullback
pushforward
pullback
setcoefficients!
getcoefficients
setparameters!
numbercoefficients
numberdimensions
getmultiindexsets
conditional_density
conditional_sample
multivariate_conditional_density
multivariate_conditional_sample
```
