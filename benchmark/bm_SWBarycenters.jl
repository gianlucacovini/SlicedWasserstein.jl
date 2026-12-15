using Random
using BenchmarkTools
using LinearAlgebra
using SlicedWasserstein

rng = Xoshiro(1)

X1 = randn(rng, 2, 600) .+ [-2.0; 0.0]
X2 = randn(rng, 2, 600) .+ [ 2.0; 0.0]
X3 = randn(rng, 2, 600) .+ [ 0.0; 2.0]

μ1 = DiscreteMeasure(X1)
μ2 = DiscreteMeasure(X2)
μ3 = DiscreteMeasure(X3)

measures = [μ1, μ2, μ3]
w = [0.2, 0.5, 0.3]

seed = 123

println("Threads: ", Threads.nthreads())
println("sw_barycenter() benchmarks")

# Warm-up
sw_barycenter(measures;
    w=w, n_supp=200, itmax=3, tol=0.0, M=5,
    rng=Xoshiro(seed)
)

# Core component benchmarks (helpful to interpret barycenter runtime)
println("Benchmark: one sliced_wasserstein call (bar vs μ1), M=100")
bar0 = DiscreteMeasure(randn(rng, 2, 200))  # just a stand-in barycenter measure
sliced_wasserstein(bar0, μ1; M=10, rng=Xoshiro(seed))              # warm-up
display(@benchmark sliced_wasserstein($bar0, $μ1; M=100, rng=Xoshiro($seed)))

println("Benchmark: one sw_gradient call (bar vs μ1), M=100")
sw_gradient(bar0, μ1; M=10, rng=Xoshiro(seed))             # warm-up
display(@benchmark sw_gradient($bar0, $μ1; M=100, rng=Xoshiro($seed)))

# Barycenter
println("Short run: itmax=10, M=50")
display(@benchmark sw_barycenter($measures;
    w=$w, n_supp=200, itmax=10, tol=0.0, M=50,
    rng=Xoshiro($seed)
))

println("Longer run: itmax=50, M=100")
display(@benchmark sw_barycenter($measures;
    w=$w, n_supp=400, itmax=50, tol=0.0, M=100,
    rng=Xoshiro($seed)
))
