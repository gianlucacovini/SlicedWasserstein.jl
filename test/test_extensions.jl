using Test
using Random
using SlicedWasserstein
using RecipesBase
using Distributions
using ExactOptimalTransport

# defined by the plotting package (e.g. Plots.jl), which is not loaded here
RecipesBase.is_key_supported(::Symbol) = true

@testset "Extensions" begin
    @testset "plot recipe" begin
        X = [0.0 1.0 2.0;
             0.0 1.0 0.0]
        μ = DiscreteMeasure(X, [1.0, 1.0, 2.0])

        rec = only(RecipesBase.apply_recipe(Dict{Symbol, Any}(), μ))
        @test rec.args == (X[1, :], X[2, :])
        @test rec.plotattributes[:seriestype] == :scatter
        @test rec.plotattributes[:markersize] ≈ 6 .* [0.75, 0.75, 1.5]

        rec1 = only(RecipesBase.apply_recipe(Dict{Symbol, Any}(:dims => (2,), :markersize => 2), μ))
        @test rec1.args == (X[2, :], zeros(3))
        @test rec1.plotattributes[:markersize] ≈ 2 .* [0.75, 0.75, 1.5]

        @test_throws ArgumentError RecipesBase.apply_recipe(Dict{Symbol, Any}(:dims => (1, 3)), μ)
    end

    @testset "Distributions" begin
        d = DiscreteNonParametric([3.0, 1.0, 2.0], [0.5, 0.2, 0.3])
        μ = DiscreteMeasure(d)
        @test vec(μ.X) == [1.0, 2.0, 3.0]
        @test μ.w == [0.2, 0.3, 0.5]

        # repeated points are merged, weights normalized
        ν = DiscreteMeasure([2.0, 1.0, 2.0], [1.0, 1.0, 2.0]; normalize=false)
        dν = DiscreteNonParametric(ν)
        @test support(dν) == [1.0, 2.0]
        @test probs(dν) ≈ [0.25, 0.75]

        @test_throws ArgumentError DiscreteNonParametric(DiscreteMeasure(randn(2, 3)))
    end

    @testset "ExactOptimalTransport" begin
        rng = Xoshiro(1)
        μ = DiscreteMeasure(randn(rng, 3, 5), rand(rng, 5))
        m = discretemeasure(μ)
        @test length(m.support) == 5
        @test m.support[2] == μ.X[:, 2]
        @test sum(m.p) ≈ 1

        μ2 = DiscreteMeasure(m)
        @test μ2.X == μ.X
        @test μ2.w ≈ μ.w

        μ1 = DiscreteMeasure([3.0, 1.0, 3.0])
        m1 = discretemeasure(μ1)
        @test m1 isa DiscreteNonParametric
        @test probs(m1) ≈ [1/3, 2/3]
    end
end

nothing
