using Test
using Aqua
using SlicedWasserstein

@testset "Aqua" begin
    Aqua.test_all(SlicedWasserstein)
end

nothing
