using Test
using Random
using SlicedWasserstein

@testset "Deprecated v0.1 API" begin
    rng = Xoshiro(1)
    μ = DiscreteMeasure(randn(rng, 2, 10))
    ν = DiscreteMeasure(randn(rng, 2, 10))

    @test (@test_deprecated SOT(μ, ν; M=10, seed=3)) == sliced_wasserstein(μ, ν; M=10, rng=Xoshiro(3))
    @test (@test_deprecated grad(μ, ν; M=10, seed=3)) == sw_gradient(μ, ν; M=10, rng=Xoshiro(3))

    μ1 = DiscreteMeasure([0.0, 1.0])
    ν1 = DiscreteMeasure([0.0, 2.0])
    @test (@test_deprecated OT1d(μ1, ν1)).cost == ot1d(μ1, ν1).cost

    bar = @test_deprecated SWBarycenters_free_supp([μ, ν]; itmax=2, M=10, seed=1)
    @test bar isa DiscreteMeasure
    iters, bar2 = @test_deprecated SWBarycenters_free_supp([μ, ν]; itmax=25, tol=0.0, M=10, seed=1, save_it=true)
    @test length(iters) == 2
    @test bar2 isa DiscreteMeasure

    assignments, centroids = @test_deprecated SWk_means([μ, ν, μ], 2; itmax=2, M_SOT=10, M_bary=10, itmax_bary=2, seed=1)
    @test length(assignments) == 3
    @test length(centroids) == 2
end

nothing
