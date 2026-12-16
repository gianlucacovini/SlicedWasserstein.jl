
begin
    for file in readdir(@__DIR__)
        if startswith(file, "bm_") && endswith(file, ".jl")
            Base.include(Module(gensym(:Benchmark)), joinpath(@__DIR__, file))
        end
    end
end

nothing
