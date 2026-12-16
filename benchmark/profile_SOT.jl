using Random, SlicedWasserstein, Profile

rng = Xoshiro(431943)
d, nX, nY = 2, 30, 50
X = rand(rng, d, nX); w = rand(rng, nX)
Y = rand(rng, d, nY); v = rand(rng, nY)
μ = DiscreteMeasure(X, w)
ν = DiscreteMeasure(Y, v)

sliced_wasserstein(μ, ν; M=100, rng=Xoshiro(12345)) # warm up
Profile.clear()
@profile for _ in 1:100
    sliced_wasserstein(μ, ν; M=100, rng=Xoshiro(12345))
end

if "--gui" in ARGS
    import ProfileView
    ProfileView.view()
else
    Profile.print()
end
