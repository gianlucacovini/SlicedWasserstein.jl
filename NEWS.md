# SlicedWasserstein.jl release notes

## v0.2.0

### Breaking changes

- Functions follow the Julia naming conventions. The old names still work and
  emit a deprecation warning (visible with `--depwarn=yes`, e.g. in tests):

  | v0.1 | v0.2 |
  |:-----|:-----|
  | `OT1d` | `ot1d` |
  | `SOT` | `sliced_wasserstein` |
  | `grad` | `sw_gradient` |
  | `SWBarycenters_free_supp` | `sw_barycenter` |
  | `SWk_means` | `sw_kmeans` |

- The `seed` keyword is deprecated: pass `rng=Xoshiro(seed)` instead.
- `sw_barycenter`:
  - the gradient step is preconditioned, so that the step size `η` is
    dimensionless (default `1.0`) and convergence no longer slows down with
    the number of support points `n_supp` and with the dimension;
  - `save_it` is replaced by `callback=(i, ϕ) -> ...`; the function always
    returns a `DiscreteMeasure`;
  - the stopping criterion `tol` is on the root-mean-square displacement of
    the support points;
  - measures with equal but non-unit total mass are supported (`normalize=false`).
- `sw_kmeans` returns a named tuple `(assignments, centroids, cost, iterations,
  converged)` (it can still be destructured as `assignments, centroids = ...`);
  the keyword `M_SOT` is now `M`.
- The 2-argument `show(io, μ)` of a `DiscreteMeasure` is now a compact one-line
  summary; the detailed form is used by the REPL (`display`).
- `DiscreteMeasure` constructors always return a floating-point element type.
- Plotting is provided by a plot recipe (RecipesBase.jl) instead of methods of
  `Plots.plot`: `plot!(μ)` and `scatter(μ)` now work too.

### Bug fixes

- `sliced_wasserstein` and `sw_gradient` work with `Float32` and `BigFloat`
  measures (they used to throw a `MethodError`).
- `DiscreteMeasure` with integer points and weights no longer throws an
  `InexactError` when normalizing.
- The functions can be called from inside a user's `Threads.@threads` loop
  (they used to fail with "`@threads :static` cannot be used concurrently or nested").
- `sw_kmeans` no longer fails when all measures coincide, and keeps the mass of
  unnormalized measures.
- The 1D transport merge preserves small residual weights when mixing numeric types.
- `sw_kmeans` reports the cost of the returned centroids and detects stable assignments
  after refilling empty clusters.
- Documentation of default values (`tol`) and of `normalize` corrected.

### New features and improvements

- Faster sliced costs: projections by matrix products, no per-direction
  allocation of measures, and a fast path for uniform weights of equal size.
- `sw_kmeans` estimates all the measure–centroid distances of an iteration with
  the same directions, projecting and sorting each measure once per direction.
- Results do not depend on the number of threads.
- `length(μ)`, `dimension(μ)`, `total_mass(μ)`; measures broadcast as scalars
  (`sliced_wasserstein.(μ, measures)`).
- Package extensions for Distributions.jl (`DiscreteNonParametric`) and
  OptimalTransport.jl (`FiniteDiscreteMeasure`).
- Quality assurance tests with Aqua.jl; CI runs the tests with 2 threads and
  reports coverage.
