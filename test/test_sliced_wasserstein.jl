using Test
using SlicedWasserstein
using Random

@testset "sliced_wasserstein" begin
    @testset "throws on different total masses" begin
        rng = Xoshiro(1)
        Xμ = rand(rng, 3, 5)
        Xν = rand(rng, 3, 5)
        μ = DiscreteMeasure(Xμ, fill(1.0, 5); normalize=false)
        ν = DiscreteMeasure(Xν, fill(0.9, 5); normalize=false)

        @test_throws ArgumentError sliced_wasserstein(μ, ν; M=10, rng=Xoshiro(123))
    end

    @testset "throws on dimension mismatch" begin
        rng = Xoshiro(10)
        μ = DiscreteMeasure(rand(rng, 3, 10))
        ν = DiscreteMeasure(rand(rng, 4, 10))
        @test_throws ArgumentError sliced_wasserstein(μ, ν; M=10, rng=Xoshiro(1)) 
    end

    @testset "deterministic when rng is fixed (up to floating error)" begin
        rng = Xoshiro(2)
        d, n = 5, 50
        Xμ = rand(rng, d, n)
        Xν = rand(rng, d, n)
        wμ = rand(rng, n); wμ ./= sum(wμ)
        wν = rand(rng, n); wν ./= sum(wν)

        μ = DiscreteMeasure(Xμ, wμ)
        ν = DiscreteMeasure(Xν, wν)

        s1 = sliced_wasserstein(μ, ν; M=200, rng=Xoshiro(777))
        s2 = sliced_wasserstein(μ, ν; M=200, rng=Xoshiro(777))

        @test isapprox(s1, s2; rtol=1e-12, atol=1e-12)
    end

    @testset "identity: sliced_wasserstein(μ,μ) ≈ 0" begin
        rng = Xoshiro(3)
        d, n = 4, 40
        X = rand(rng, d, n)
        w = rand(rng, n); w ./= sum(w)
        μ = DiscreteMeasure(X, w)

        s = sliced_wasserstein(μ, μ; M=200, rng=Xoshiro(1234))
        @test isapprox(s, 0.0; atol=1e-10, rtol=0.0)
    end

    @testset "nonnegativity (squared cost)" begin
        rng = Xoshiro(4)
        d, n = 4, 40
        Xμ = rand(rng, d, n)
        Xν = rand(rng, d, n)
        wμ = rand(rng, n); wμ ./= sum(wμ)
        wν = rand(rng, n); wν ./= sum(wν)

        μ = DiscreteMeasure(Xμ, wμ)
        ν = DiscreteMeasure(Xν, wν)

        s = sliced_wasserstein(μ, ν; M=200, rng=Xoshiro(42))
        @test s ≥ -1e-10
    end

    @testset "d = 1 matches ot1d (squared cost)" begin
        rng = Xoshiro(5)
        n = 30
        x = rand(rng, n)
        y = rand(rng, n)
        wμ = rand(rng, n); wμ ./= sum(wμ)
        wν = rand(rng, n); wν ./= sum(wν)

        μ = DiscreteMeasure(x, wμ)
        ν = DiscreteMeasure(y, wν)

        ot = ot1d(μ, ν).cost::Float64
        sot = sliced_wasserstein(μ, ν; M=500, rng=Xoshiro(7))

        @test isapprox(sot, ot; atol=1e-8, rtol=1e-8)
    end

    @testset "M=0 should throw (recommended behavior)" begin
        rng = Xoshiro(6)
        μ = DiscreteMeasure(rand(rng, 3, 10))
        ν = DiscreteMeasure(rand(rng, 3, 10))
        @test_throws ArgumentError sliced_wasserstein(μ, ν; M=0, rng=Xoshiro(1))
    end

    @testset "matches the average of ot1d over the same directions" begin
        rng = Xoshiro(7)
        # uniform weights, equal sizes (fast path) and general weights / sizes
        pairs = [
            (DiscreteMeasure(randn(rng, 3, 40)), DiscreteMeasure(randn(rng, 3, 40))),
            (DiscreteMeasure(randn(rng, 3, 40)), DiscreteMeasure(randn(rng, 3, 55))),
            (DiscreteMeasure(randn(rng, 3, 40), rand(rng, 40)), DiscreteMeasure(randn(rng, 3, 55), rand(rng, 55))),
        ]
        c = (x, y) -> abs(x - y)
        for (μ, ν) in pairs, cost in (c, (x, y) -> (x - y)^2)
            Z = sample_directions(100, 3; rng=Xoshiro(8))
            ref = sum(ot1d(radon_project(μ, θ), radon_project(ν, θ); cost=cost).cost for θ in eachcol(Z)) / 100
            @test sliced_wasserstein(μ, ν; M=100, cost=cost, rng=Xoshiro(8)) ≈ ref
        end
    end

    @testset "element types" begin
        rng = Xoshiro(9)
        μ32 = DiscreteMeasure(randn(rng, Float32, 2, 20))
        ν32 = DiscreteMeasure(randn(rng, Float32, 2, 20), rand(rng, Float32, 20))
        @test sliced_wasserstein(μ32, ν32; M=10, rng=rng) isa Float32

        μ64 = DiscreteMeasure(randn(rng, 2, 20))
        @test sliced_wasserstein(μ32, μ64; M=10, rng=rng) isa Float64

        μbig = DiscreteMeasure(big.(randn(rng, 2, 5)))
        νbig = DiscreteMeasure(big.(randn(rng, 2, 5)))
        @test sliced_wasserstein(μbig, νbig; M=5, rng=rng) isa BigFloat
    end

    @testset "can be called from a threaded loop" begin
        rng = Xoshiro(10)
        μ = DiscreteMeasure(randn(rng, 2, 30))
        ν = DiscreteMeasure(randn(rng, 2, 30))
        ref = sliced_wasserstein(μ, ν; M=100, rng=Xoshiro(1))
        out = zeros(4)
        Threads.@threads for i in 1:4
            out[i] = sliced_wasserstein(μ, ν; M=100, rng=Xoshiro(1))
        end
        @test all(==(ref), out)
    end

    @testset "mixed precision preserves symmetry for small residual masses" begin
        δ = 2.0^-18
        μ = DiscreteMeasure(Float32[0, 1000], Float32[0.5, 0.5])
        ν = DiscreteMeasure([0.0, 1000.0], [0.5 - δ, 0.5 + δ])
        @test sliced_wasserstein(μ, ν; M=40, rng=Xoshiro(1)) ≈ δ * 1000^2
        @test sliced_wasserstein(ν, μ; M=40, rng=Xoshiro(1)) ≈ δ * 1000^2
        @test vec(sw_gradient(μ, ν; M=40, rng=Xoshiro(1))) ≈ [-2δ * 1000, 0.0]

        rounded = DiscreteMeasure([0.0, 1000.0], fill(0.5 + 2.0^-28, 2); normalize=false)
        @test sliced_wasserstein(μ, rounded; M=40, rng=Xoshiro(1)) ≈ ot1d(μ, rounded).cost
    end

    @testset "broadcasting over measures" begin
        rng = Xoshiro(11)
        μ = DiscreteMeasure(randn(rng, 2, 10))
        νs = [DiscreteMeasure(randn(rng, 2, 10)) for _ in 1:3]
        @test length(sliced_wasserstein.(μ, νs; M=10)) == 3
    end

end

nothing
