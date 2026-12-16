# SlicedWasserstein.jl

[![CI](https://github.com/gianlucacovini/SlicedWasserstein.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/gianlucacovini/SlicedWasserstein.jl/actions/workflows/CI.yml)
[![Documentation](https://github.com/gianlucacovini/SlicedWasserstein.jl/actions/workflows/Documentation.yml/badge.svg)](https://github.com/gianlucacovini/SlicedWasserstein.jl/actions/workflows/Documentation.yml)
[![codecov](https://codecov.io/gh/gianlucacovini/SlicedWasserstein.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/gianlucacovini/SlicedWasserstein.jl)
[![DOI](https://zenodo.org/badge/1164942647.svg)](https://doi.org/10.5281/zenodo.20540578)
[![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)

`SlicedWasserstein.jl` is a lightweight Julia package for computations with
finite discrete measures using sliced optimal transport.

The package currently provides:

- finite weighted discrete measures;
- one-dimensional optimal transport for discrete measures;
- Monte Carlo estimates of sliced Wasserstein costs;
- free-support sliced Wasserstein barycenters;
- sliced Wasserstein k-means clustering;
- plot recipes for Plots.jl and conversions to/from Distributions.jl and
  OptimalTransport.jl (loaded only when those packages are).

The package is currently in an early `v0.2` stage, and the public API may still
evolve. The names of `v0.1` (`SOT`, `OT1d`, `SWBarycenters_free_supp`,
`SWk_means`, ...) still work with a deprecation warning; see
[NEWS.md](NEWS.md).

## Installation

```julia
using Pkg
Pkg.add("SlicedWasserstein")
```

## Quick start

```julia
using SlicedWasserstein, Random

rng = Xoshiro(42)
μ = DiscreteMeasure(randn(rng, 2, 50))
ν = DiscreteMeasure(randn(rng, 2, 50) .+ 1)

sw2 = sliced_wasserstein(μ, ν; M = 100, rng = Xoshiro(1))  # SW₂²(μ, ν)

# barycenter and k-means of a collection of measures
measures = [DiscreteMeasure(randn(rng, 2, 50) .+ c) for c in (-3, -3, 3, 3)]
bar = sw_barycenter(measures; rng = Xoshiro(2))
assignments, centroids = sw_kmeans(measures, 2; rng = Xoshiro(3))
```

Sliced costs and gradients use Julia threads, including when called by the
barycenter and clustering routines. With the same inputs and random seed,
their results do not depend on the number of Julia threads.

## Documentation

The package includes Documenter-based documentation in the `docs/` directory.

To build the documentation locally from the repository root, run:

```bash
julia --project=docs -e 'using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate()'
julia --project=docs docs/make.jl
```

The documentation contains:

- a short background section on optimal transport and sliced Wasserstein methods;
- examples for the main functionality;
- an API reference for exported functions and types.

## Examples and benchmarks

Run the examples from the repository root with their own environment. The
runner saves the figures to `examples/plots/`.

```bash
julia --project=examples -e 'using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate()'
julia --project=examples examples/run_demos.jl
```

Use the benchmark environment to measure the local checkout.

```bash
julia --project=benchmark -e 'using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate()'
julia --threads auto --project=benchmark benchmark/benchmark_all.jl
```

Run `benchmark/profile_SOT.jl` with the same environment for a text profile.
Pass `--gui` after the script name to open the ProfileView window.

## Status

This package is under active development. It is intended for computations with
finite discrete measures and currently focuses on clarity, reproducibility, and
a small dependency footprint.

## Use of generative AI

Some documentation and repository-maintenance changes were prepared with
assistance from generative AI tools. Generative AI tools were also consulted
in the deployment part, especially for tests and examples. All code,
documentation, and package metadata are reviewed and validated by the human
maintainer, who takes responsibility for the contents of the package.

## References

- G. Peyré and M. Cuturi. *Computational Optimal Transport*. Foundations and
  Trends in Machine Learning, 2019.
- K. Nguyen. *An Introduction to Sliced Optimal Transport*. Foundations and
  Trends in Computer Graphics and Vision, 2025.
- N. Bonneel, G. Peyré, M. Cuturi, et al. *Sliced and Radon Wasserstein
  Barycenters of Measures*. Journal of Mathematical Imaging and Vision, 2015.
