# SlicedWasserstein.jl

`SlicedWasserstein.jl` is a lightweight Julia package for computations with
finite discrete measures using sliced optimal transport.

The package currently provides:

- a `DiscreteMeasure` type for finite weighted measures;
- one-dimensional optimal transport for discrete measures;
- Monte Carlo estimates of sliced Wasserstein costs;
- free-support sliced Wasserstein barycenters;
- sliced Wasserstein k-means clustering.

!!! note
    The package is currently released as `v0.2`. The public API is still
    evolving; the names of `v0.1` still work with a deprecation warning
    (see [Deprecated](@ref)).

## Installation

```julia
using Pkg
Pkg.add("SlicedWasserstein")
```

## Quick start

```@example quickstart
using SlicedWasserstein, Random

rng = Xoshiro(42)
μ = DiscreteMeasure(randn(rng, 2, 50))
ν = DiscreteMeasure(randn(rng, 2, 50) .+ 1)

sliced_wasserstein(μ, ν; M = 100, rng = Xoshiro(1))  # SW₂²(μ, ν)
```

Barycenters and clustering:

```@example quickstart
measures = [DiscreteMeasure(randn(rng, 2, 50) .+ c) for c in (-3, -3, 3, 3)]

bar = sw_barycenter(measures; rng = Xoshiro(2))

result = sw_kmeans(measures, 2; rng = Xoshiro(3))
result.assignments
```

## Further reading

See [Background and methodology](background.md) for a short introduction to the
optimal transport and sliced Wasserstein ideas used by the package.

See [API Reference](api.md) for the documented public interface.

## Contents

```@contents
Pages = ["index.md", "background.md", "api.md"]
Depth = 2
```
