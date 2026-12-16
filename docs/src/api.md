# API Reference

```@meta
CurrentModule = SlicedWasserstein
```

## Measures

```@docs
DiscreteMeasure
dimension
total_mass
sort_1d
```

## Projections

```@docs
sample_directions
radon_project
radon_project!
```

## One-dimensional optimal transport

```@docs
ot1d
OT1dResult
```

## Sliced optimal transport

```@docs
sliced_wasserstein
```

## Barycenters

```@docs
sw_gradient
sw_barycenter
```

## Clustering

```@docs
sw_kmeans
```

## Display helpers

```@docs
print_full
```

## Plotting

When Plots.jl is loaded, a `DiscreteMeasure` can be plotted directly with
`plot(μ)`, `plot!(μ)`, `plot!(plt, μ)` or `scatter(μ)`. The support is drawn as
a scatter plot with marker sizes proportional to the weights (`markersize` is
the size of a point of average weight). The keyword `dims` selects the
coordinates: `dims=(1, 2)` (default) for a 2D plot, `dims=(i,)` for a 1D plot.

```julia
using Plots
plot(μ; dims=(1, 2), markersize=4, color=:red, label="μ")
plot!(ν; label="ν")
```

## Interoperability

The conversions below are available when the corresponding package is loaded
(they are package extensions: no dependency is added otherwise).

- [Distributions.jl](https://github.com/JuliaStats/Distributions.jl):
  `DiscreteMeasure(d::DiscreteNonParametric)` and
  `DiscreteNonParametric(μ::DiscreteMeasure)` for 1D measures
  (the weights are normalized and repeated support points merged).
- [OptimalTransport.jl](https://github.com/JuliaOptimalTransport/OptimalTransport.jl)
  (more precisely ExactOptimalTransport.jl, which it loads):
  `discretemeasure(μ::DiscreteMeasure)` gives the measure types used by
  OptimalTransport.jl (a `DiscreteNonParametric` in 1D, a `FiniteDiscreteMeasure`
  otherwise), and `DiscreteMeasure(m)` converts a `FiniteDiscreteMeasure` back.
  This is useful e.g. to compare the sliced cost with the exact or entropic
  Wasserstein cost.

## Deprecated

The names of v0.1 still work, with a deprecation warning.

| v0.1 | v0.2 |
|:-----|:-----|
| `OT1d` | [`ot1d`](@ref) |
| `SOT` | [`sliced_wasserstein`](@ref) |
| `grad` | [`sw_gradient`](@ref) |
| `SWBarycenters_free_supp` | [`sw_barycenter`](@ref) |
| `SWk_means` | [`sw_kmeans`](@ref) (returns a named tuple) |
| keyword `seed=s` | keyword `rng=Xoshiro(s)` |

```@docs
OT1d
SOT
grad
SWBarycenters_free_supp
SWk_means
```
