# Arguments: counts.csv and the pinned R output directory.
using DelimitedFiles, GLLVModels, Random, Test

data = readdlm(ARGS[1], ',', Int; skipstart=1)
ids = data[:,4]
units, responses = string.(ids), ["t1","t2","t3"]
@testset "Saved Poisson quadrature simulation against pinned R" begin
    for layout in ("wide","long")
        Y = Matrix{Union{Missing,Int}}(permutedims(data[:,1:3]))
        if layout == "wide"
            wide = (; unit=ids, t1=Y[1,:], t2=Y[2,:], t3=Y[3,:])
            fit = gllvm(:(responses(t1,t2,t3) ~ 1 + latent(1 | unit,d=1,unique=false)),
                        wide; unit=:unit, family=GLLVModels.Poisson(), aghq=15)
        else
            Y[2,3] = Y[1,6] = missing
            Y[:,end] .= missing
            shuffled = reverse(1:length(Y))
            long = (; unit=repeat(ids,3)[shuffled], response=repeat(responses,inner=length(ids))[shuffled],
                    value=vec(permutedims(Y))[shuffled])
            fit = gllvm(@formula(value ~ 1), long; unit=:unit, response=:response,
                        family=GLLVModels.Poisson(), K=1, aghq=15)
        end
        @test fit.integration.actual === :aghq && fit.converged
        rows, _ = readdlm(joinpath(ARGS[2], "$layout-rows.tsv"), '\t', Any; header=true)
        labels = vec([string(response, ':', unit) for response in responses, unit in units])
        oracle_labels = [string(row[2],':',row[1]) for row in eachrow(rows)]
        positions = Dict(label=>i for (i,label) in pairs(labels))
        row_order = getindex.(Ref(positions), oracle_labels)
        level_order = readlines(joinpath(ARGS[2], "$layout-levels.txt"))
        @test length(level_order) == length(units) && isperm(row_order)
        @test maximum(abs, vec(predict(fit; type=:link))[row_order] - Float64.(rows[:,4])) < 1e-5
        observed = [x === true || x == "TRUE" for x in rows[:,3]]
        @test observed == vec(.!ismissing.(Y))[row_order]
        loading_signs = [sign(fit.Λ[1,1] * Float64(rows[findfirst(==("t1"),rows[:,2]),6]))]
        options = (; seed=384, nsim=3, row_order, response_names=responses, unit_names=units)
        for conditional in (true,false)
            kind = conditional ? "conditional" : "marginal"
            ordinary = conditional ? (;) : (; loading_signs, level_order)
            actual = simulate(fit; condition_on_RE=conditional, format=:r_matrix, options..., ordinary...)
            reference = readdlm(joinpath(ARGS[2], "$layout-$kind.tsv"), '\t', Any)
            expected = map(value -> value == "NA" ? missing : Float64(value), reference)
            @test actual.rownames == oracle_labels
            @test actual.colnames == ("sim_1","sim_2","sim_3")
            @test isequal(Matrix(actual), expected)
            grid = simulate(fit; condition_on_RE=conditional, format=:array, options..., ordinary...)
            @test size(grid) == (3,length(ids),3)
            @test isequal(reshape(grid,length(Y),3)[row_order,:], expected)
            @test all(ismissing, reshape(grid,length(Y),3)[vec(ismissing.(Y)),:])
            println(layout, " ",kind,": ",count(!ismissing, expected)," numeric draws")
        end
        implicit = simulate(fit; options..., level_order, loading_signs)
        @test isequal(implicit, simulate(fit; options..., level_order, loading_signs, condition_on_RE=false))
        Random.seed!(95)
        ref = rand()
        Random.seed!(95)
        simulate(fit; seed=384, condition_on_RE=true)
        @test rand() == ref
        @test_throws ArgumentError simulate(fit; seed=384, rng=MersenneTwister(2))
        @test_throws ArgumentError simulate(fit; row_order=fill(1,length(Y)))
        @test_throws ArgumentError simulate(fit; condition_on_RE=true, loading_signs)
        @test size(simulate(fit; rule=:gllvmtmb_julia, y=Y, seed=384)) == (length(Y),1)
    end
end
