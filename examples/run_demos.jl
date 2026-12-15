using Plots

outdir = joinpath(@__DIR__, "plots")
mkpath(outdir)

for file in readdir(@__DIR__)
    if startswith(file, "demo_") && endswith(file, ".jl")
        figure = Base.include(Module(gensym(:Demo)), joinpath(@__DIR__, file))
        savefig(figure, joinpath(outdir, replace(file, ".jl" => ".png")))
    end
end

nothing
