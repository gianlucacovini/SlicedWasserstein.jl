using Test
using Random
using LinearAlgebra
using StatsBase

using SlicedWasserstein

@testset "sw_barycenter" begin
    @testset "sw_barycenter argument validation" begin
        rng = Xoshiro(0)
        μ = DiscreteMeasure(randn(rng, 2, 10))
        ν = DiscreteMeasure(randn(rng, 2, 10))

        # wrong length
        @test_throws ArgumentError sw_barycenter([μ, ν]; w=[1.0])

        # does not sum to 1
        @test_throws ArgumentError sw_barycenter([μ, ν]; w=[0.2, 0.2])

        # correct — light run
        bar = sw_barycenter([μ, ν]; w=[0.25, 0.75], itmax=1, M=10, rng=rng)
        @test size(bar.X, 1) == 2
        @test isapprox(sum(bar.w), 1.0; atol=1e-10)
    end

    @testset "sw_barycenter reproducibility with rng" begin
        rng = Xoshiro(999)

        X1 = randn(rng, 2, 40) .+ [-2.0; 0.0]
        X2 = randn(rng, 2, 40) .+ [ 2.0; 0.0]
        μ1 = DiscreteMeasure(X1)
        μ2 = DiscreteMeasure(X2)

        # small M and small itmax to keep test fast but deterministic
        b1 = sw_barycenter([μ1, μ2];
            w=[0.5, 0.5], n_supp=25, itmax=3, tol=0.0, M=30,
            rng=Xoshiro(1234)
        )
        b2 = sw_barycenter([μ1, μ2];
            w=[0.5, 0.5], n_supp=25, itmax=3, tol=0.0, M=30,
            rng=Xoshiro(1234)
        )

        # use approximate equality — threading/FP may create tiny differences
        @test isapprox(b1.X, b2.X; atol=1e-10, rtol=1e-12)
        @test isapprox(b1.w, b2.w; atol=1e-12, rtol=0)
    end

    @testset "sw_barycenter smoke test" begin
        rng = Xoshiro(2024)

        X1 = randn(rng, 2, 80) .+ [-2.0; 0.0]
        X2 = randn(rng, 2, 80) .+ [ 2.0; 0.0]
        μ1 = DiscreteMeasure(X1)
        μ2 = DiscreteMeasure(X2)

        # modest M and itmax for CI; increase M for more accurate runs
        bar = sw_barycenter([μ1, μ2];
            itmax=10, tol=0.0, M=50,
            rng=rng, normalize=true
        )

        @test size(bar.X, 1) == 2
        @test size(bar.X, 2) >= 1
        @test isapprox(sum(bar.w), 1.0; atol=1e-10)
    end

    @testset "Identity: barycenter of identical measures" begin
        rng = Xoshiro(0)
        X = randn(rng, 2, 50)
        μ = DiscreteMeasure(X)

        bar = sw_barycenter(
            [μ, μ, μ]; w=[1/3, 1/3, 1/3], itmax=200, tol=1e-12,
            M=500, rng=Xoshiro(42)
        )
        @test size(bar.X) == size(μ.X)
        @test sliced_wasserstein(bar, μ; M=1_000, rng=Xoshiro(999)) ≤ 0.05
    end

    @testset "Dirac measures: barycenter = weighted mean (analytic)" begin
        rng = Xoshiro(1)

        x1 = [-2.0, 0.0]
        x2 = [ 3.0, 1.0]
        μ1 = DiscreteMeasure(reshape(x1, :, 1))
        μ2 = DiscreteMeasure(reshape(x2, :, 1))

        w = [0.25, 0.75]
        target = w[1]*x1 .+ w[2]*x2

        bar = sw_barycenter([μ1, μ2];
            w=w, n_supp=1, η=0.5, itmax=50, tol=1e-12,
            M=200, rng=Xoshiro(7)
        )

        @test size(bar.X) == (2, 1)
        @test isapprox(vec(bar.X), target; atol=1e-2)
    end

    @testset "Symmetry: mirrored measures -> centered barycenter" begin
        rng = Xoshiro(2024)
        X1 = randn(rng, 2, 200) .+ [-2.0; 0.0]
        X2 = randn(rng, 2, 200) .+ [ 2.0; 0.0]
        μ1 = DiscreteMeasure(X1)
        μ2 = DiscreteMeasure(X2)

        bar = sw_barycenter([μ1, μ2];
            w=[0.5, 0.5], n_supp=50, itmax=40, tol=1e-12,
            M=300, rng=Xoshiro(11)
        )

        m = vec(mean(bar.X; dims=2))
        @test abs(m[1]) ≤ 0.2
        @test abs(m[2]) ≤ 0.2
    end

    @testset "Weight influence: barycenter shifts toward heavier measure" begin
        rng = Xoshiro(10)
        X1 = randn(rng, 2, 150) .+ [-3.0; 0.0]
        X2 = randn(rng, 2, 150) .+ [ 3.0; 0.0]
        μ1 = DiscreteMeasure(X1)
        μ2 = DiscreteMeasure(X2)

        barA = sw_barycenter([μ1, μ2];
            w=[0.8, 0.2], n_supp=40, itmax=30, tol=1e-12,
            M=200, rng=Xoshiro(5)
        )
        barB = sw_barycenter([μ1, μ2];
            w=[0.2, 0.8], n_supp=40, itmax=30, tol=1e-12,
            M=200, rng=Xoshiro(5)
        )

        mxA = mean(barA.X[1, :])
        mxB = mean(barB.X[1, :])

        @test mxA < mxB
    end

    @testset "Objective decreases with more iterations (approx)" begin
        rng = Xoshiro(77)
        X1 = randn(rng, 2, 120) .+ [-2.0; 0.0]
        X2 = randn(rng, 2, 120) .+ [ 2.0; 0.0]
        μ1 = DiscreteMeasure(X1)
        μ2 = DiscreteMeasure(X2)
        w = [0.5, 0.5]

        # light runs for CI; increase M for stronger guarantee outside CI
        bar1 = sw_barycenter([μ1, μ2];
            w=w, n_supp=30, itmax=1, tol=0.0,
            M=150, rng=Xoshiro(9)
        )
        bar10 = sw_barycenter([μ1, μ2];
            w=w, n_supp=30, itmax=10, tol=0.0,
            M=150, rng=Xoshiro(9)
        )

        J(b) = w[1]*sliced_wasserstein(b, μ1; M=300, rng=Xoshiro(123)) + w[2]*sliced_wasserstein(b, μ2; M=300, rng=Xoshiro(123))

        @test J(bar10) ≤ J(bar1) + 1e-5
    end

    @testset "Convergence: translated Gaussians (n_supp independent)" begin
        # the barycenter of N(-5e, I) and N(+5e, I) is (close to) N(0, I)
        rng = Xoshiro(0)
        μ1 = DiscreteMeasure(randn(rng, 2, 200) .+ 5.0)
        μ2 = DiscreteMeasure(randn(rng, 2, 200) .- 5.0)
        ref = DiscreteMeasure(randn(Xoshiro(9), 2, 2000))

        for n_supp in (10, 200)
            bar = sw_barycenter([μ1, μ2]; n_supp=n_supp, M=200, itmax=50, rng=Xoshiro(1))
            @test sliced_wasserstein(bar, ref; M=500, rng=Xoshiro(2)) ≤ 0.2
        end
    end

    @testset "callback records the iterates" begin
        rng = Xoshiro(3)
        μ1 = DiscreteMeasure(randn(rng, 2, 20))
        μ2 = DiscreteMeasure(randn(rng, 2, 20) .+ 1.0)

        history = Matrix{Float64}[]
        its = Int[]
        bar = sw_barycenter([μ1, μ2]; itmax=7, tol=0.0, M=20, rng=rng,
            callback=(i, ϕ) -> (push!(its, i); push!(history, copy(ϕ))))
        @test its == 1:7
        @test history[end] == bar.X
    end

    @testset "Float32 measures" begin
        rng = Xoshiro(4)
        μ1 = DiscreteMeasure(randn(rng, Float32, 2, 20))
        μ2 = DiscreteMeasure(randn(rng, Float32, 2, 20))
        bar = sw_barycenter([μ1, μ2]; itmax=3, M=20, rng=rng)
        @test bar isa DiscreteMeasure{Float32}
    end

    @testset "Unnormalized measures with equal mass" begin
        rng = Xoshiro(5)
        μ1 = DiscreteMeasure(randn(rng, 2, 20), fill(0.5, 20); normalize=false)
        μ2 = DiscreteMeasure(randn(rng, 2, 30), fill(10/30, 30); normalize=false)
        bar = sw_barycenter([μ1, μ2]; itmax=3, M=20, rng=rng, normalize=false)
        @test sum(bar.w) ≈ 10.0

        μ3 = DiscreteMeasure(randn(rng, 2, 20), fill(1.0, 20); normalize=false)
        @test_throws ArgumentError sw_barycenter([μ1, μ3]; normalize=false)
    end

    @testset "More argument validation" begin
        rng = Xoshiro(6)
        μ = DiscreteMeasure(randn(rng, 2, 10))
        ν3 = DiscreteMeasure(randn(rng, 3, 10))
        @test_throws ArgumentError sw_barycenter([μ, ν3])
        @test_throws ArgumentError sw_barycenter([μ]; η=0)
        @test_throws ArgumentError sw_barycenter([μ, μ]; w=[1.5, -0.5])
        @test_throws ArgumentError sw_barycenter(DiscreteMeasure{Float64}[])
    end
end

nothing
