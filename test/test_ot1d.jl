using Test
using SlicedWasserstein

@testset "ot1d" begin
    @testset "basic value (squared cost)" begin
        μ = DiscreteMeasure([0.0, 1.0], [0.5, 0.5])
        ν = DiscreteMeasure([0.0, 2.0], [0.5, 0.5])
        @test ot1d(μ, ν).cost ≈ 0.5
    end

    @testset "invariance to input ordering" begin
        μ1 = DiscreteMeasure([0.0, 1.0, 3.0], [0.2, 0.5, 0.3]; normalize=false)
        ν1 = DiscreteMeasure([0.0, 2.0, 4.0], [0.2, 0.5, 0.3]; normalize=false)

        μ2 = DiscreteMeasure([3.0, 0.0, 1.0], [0.3, 0.2, 0.5]; normalize=false)
        ν2 = DiscreteMeasure([4.0, 2.0, 0.0], [0.3, 0.5, 0.2]; normalize=false)

        @test ot1d(μ1, ν1).cost ≈ ot1d(μ2, ν2).cost
    end

    @testset "custom cost" begin
        μ = DiscreteMeasure([0.0, 1.0], [0.5, 0.5])
        ν = DiscreteMeasure([0.0, 2.0], [0.5, 0.5])
        c = (x, y) -> abs(x - y)
        @test ot1d(μ, ν; cost=c).cost ≈ 0.5
    end

    @testset "unnormalized equal mass works" begin
        μ = DiscreteMeasure([0.0, 1.0], [1.0, 1.0]; normalize=false)
        ν = DiscreteMeasure([0.0, 2.0], [0.5, 1.5]; normalize=false)
        @test ot1d(μ, ν).cost ≥ 0
    end

    @testset "compute_edge returns consistent plan (unsorted inputs)" begin
        μ = DiscreteMeasure([1.0, 0.0], [0.25, 0.75]; normalize=false)
        ν = DiscreteMeasure([2.0, 0.0], [0.50, 0.50]; normalize=false)

        r = ot1d(μ, ν; compute_edge=true)
        s  = r.cost
        I  = r.I::Vector{Int}
        J  = r.J::Vector{Int}
        Tm = r.Tm::Vector{Float64}

        n, m = size(μ.X, 2), size(ν.X, 2)
        P = zeros(Float64, n, m)
        for k in eachindex(Tm)
            P[I[k], J[k]] += Tm[k]
        end

        @test size(P) == (2, 2)
        @test sum(P) ≈ sum(μ.w) ≈ sum(ν.w)
        @test all(P .>= 0)
        @test vec(sum(P, dims=2)) ≈ μ.w
        @test vec(sum(P, dims=1)) ≈ ν.w

        cost_fn = (x, y) -> (x - y)^2
        s_from_P = sum(P[i,j] * cost_fn(μ.X[1,i], ν.X[1,j]) for i in 1:n, j in 1:m)
        @test s ≈ s_from_P
    end

    @testset "edge list has correct marginals" begin
        μ = DiscreteMeasure([3.0, 0.0, 1.0], [0.3, 0.2, 0.5]; normalize=false)
        ν = DiscreteMeasure([4.0, 2.0, 0.0], [0.3, 0.5, 0.2]; normalize=false)

        r_cost = ot1d(μ, ν)
        r_edge = ot1d(μ, ν; compute_edge=true)

        @test r_edge.cost ≈ r_cost.cost
        I  = r_edge.I::Vector{Int}
        J  = r_edge.J::Vector{Int}
        Tm = r_edge.Tm::Vector{Float64}
        @test length(I) == length(J) == length(Tm)
        @test all(Tm .>= 0)
        @test sum(Tm) ≈ sum(μ.w) ≈ sum(ν.w)

        margμ = zeros(length(μ.w))
        margν = zeros(length(ν.w))
        for k in eachindex(Tm)
            margμ[I[k]] += Tm[k]
            margν[J[k]] += Tm[k]
        end
        @test margμ ≈ μ.w
        @test margν ≈ ν.w
    end

    @testset "errors" begin
        μ = DiscreteMeasure([0.0, 1.0], [0.5, 0.5])
        ν_bad_mass = DiscreteMeasure([0.0, 2.0], [0.25, 0.25]; normalize=false)
        @test_throws ArgumentError ot1d(μ, ν_bad_mass)

        μ2d = DiscreteMeasure([0.0 1.0; 0.0 1.0], [0.5, 0.5])
        ν = DiscreteMeasure([0.0, 2.0], [0.5, 0.5])
        @test_throws ArgumentError ot1d(μ2d, ν)
    end

    @testset "Float32 behavior" begin
        μ = DiscreteMeasure(Float32[0,1], Float32[0.5,0.5])
        ν = DiscreteMeasure(Float32[0,2], Float32[0.5,0.5])
        @test ot1d(μ, ν).cost ≈ 0.5
    end

    @testset "small residual masses preserve both marginals" begin
        δ = 2.0^-18
        μ = DiscreteMeasure(Float32[0, 1000], Float32[0.5, 0.5])
        ν = DiscreteMeasure([0.0, 1000.0], [0.5 - δ, 0.5 + δ])

        for (a, b) in ((μ, ν), (ν, μ))
            r = ot1d(a, b; compute_edge=true)
            source = zeros(length(a))
            target = zeros(length(b))
            for (i, j, mass) in zip(r.I, r.J, r.Tm)
                source[i] += mass
                target[j] += mass
            end
            @test r.cost ≈ δ * 1000^2
            @test source == a.w
            @test target == b.w
        end

        a = DiscreteMeasure([0.0, 10.0], [1e-20, 1e-20]; normalize=false)
        b = DiscreteMeasure([0.0, 10.0], [2e-20, 0.0]; normalize=false)
        @test ot1d(a, b).cost ≈ 1e-18
    end
end

nothing
