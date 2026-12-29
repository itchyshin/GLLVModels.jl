using DelimitedFiles, GLLVModels, StatsModels, Test

response_file, tree_file = ARGS[1:2]
oracles = ARGS[3:end]
@assert !isempty(oracles)
@assert realpath(pathof(GLLVModels)) == realpath(joinpath(@__DIR__, "..", "..", "src", "GLLVModels.jl"))
rows, header = readdlm(response_file, ',', Any; header=true)
columns = NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(collect.(eachcol(rows))))
wide = merge(columns, (; x=Float64.(columns.x), cluster=string.(columns.cluster)))
long = (unit=repeat(wide.unit; inner=4), cluster=repeat(wide.cluster; inner=4),
        response=repeat(["a", "b", "c", "d"]; outer=length(wide.unit)),
        x=repeat(wide.x; inner=4), value=vec(permutedims(hcat(wide.a, wide.b, wide.c, wide.d))))
long = map(reverse, long)
habitat = [("edge", "core", "open")[mod1(cld(i, 4), 3)] for i in eachindex(long.unit)]
long = merge(long, (; habitat))
tree = strip(read(tree_file, String))
contrasts = Dict(:habitat => EffectsCoding(base="core", levels=["open", "edge", "core"]))

@testset "Ordinary design and measured frame for Gaussian source fits" begin
    for layout in (:wide, :long)
        fit = if layout === :wide
            gllvm(:(responses(a,b,c,d) ~ 1 + shared(x) + phylo_dep(1|cluster,tree=tree,rho=.55)),
                  wide; unit=:unit, kernel_env=(; tree))
        else
            gllvm(:(value ~ 0 + response + x + habitat + phylo_dep(0+response|cluster,tree=tree,rho=.55)),
                  long; response=:response, unit=:unit, kernel_env=(; tree), contrasts)
        end
        @test fit.converged
        frame = modelframe(fit)
        design = modelmatrix(fit)
        @test nobs(fit) == length(frame.value) == size(design, 1) == 256
        @test design * coef(fit) ≈ fitted(fit; re_form=:zero) atol=1e-13 rtol=0
        @test keys(frame) == (layout === :wide ? (:value, :response, :x) : (:value, :response, :x, :habitat))
        @test modelframe(fit; format=:r_table).trait == frame.response
        old_outcome = layout === :wide ? Symbol(".y_wide_") : :value
        @test getproperty(modelframe(fit; format=:r_table), old_outcome) == frame.value
        for oracle in oracles
            actual, _ = readdlm(joinpath(oracle, "$layout-frame.csv"), ',', Any; header=true)
            expected_design = readdlm(joinpath(oracle, "$layout-matrix.tsv"), '\t', Float64)
            expected_df = parse(Int, strip(read(joinpath(oracle, "$layout-df.txt"), String)))
            @test frame.value ≈ Float64.(actual[:, 1]) atol=1e-13 rtol=0
            @test frame.response == string.(actual[:, 2])
            @test frame.x ≈ Float64.(actual[:, 3]) atol=1e-13 rtol=0
            @test design ≈ expected_design atol=1e-13 rtol=0
            @test dof_residual(fit) == expected_df
            if layout === :long
                @test frame.habitat == string.(actual[:, 4])
                @test frame.response == long.response
            end
        end
    end
end
