using DelimitedFiles, GLLVModels, Random, Test
using Distributions: Beta, Gamma

const GL=GLLVModels
scalar_root, beta_root, oracle = ARGS

function columns(file, delimiter)
    rows, header = readdlm(file, delimiter, Any; header=true)
    converted = [map(x -> x == "NA" ? missing : x, col) for col in eachcol(rows)]
    return NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(converted))
end

@testset "Pinned fresh simulations for retained grouped families" begin
    for tag in ("nb1","nb2","gamma","beta"), layout in ("wide","long"), policy in ("include","drop")
        family = tag == "nb1" ? nbinom1() : tag == "nb2" ? nbinom2() :
                 tag == "gamma" ? Gamma() : Beta()
        directory = tag == "beta" ? beta_root : scalar_root
        input = columns(joinpath(directory,"$tag-$layout-input.csv"), ',')
        rank = tag == "nb2" ? 0 : 1
        options = (; family, unit=:unit, keep_data=true, missing=miss_control(response=policy))
        tag == "gamma" && (options=merge(options,(; disp_group=:response)))
        fit = if layout == "wide"
            form = rank == 0 ? :(responses(c,b,a) ~ 1) :
                :(responses(c,b,a) ~ 1 + latent(1 | unit, d=1, unique=false))
            gllvm(form,input; options...)
        else
            gllvm(@formula(value ~ 1),input; response=:response,K=rank,options...)
        end
        @test nobs(fit) == 355
        stem = joinpath(oracle, join((tag,layout,policy),"-"))
        expected = columns(stem * ".tsv", '\t')
        grid = (; expected.row, expected.unit, expected.response)
        @test grid.unit[2] == grid.unit[6] && grid.response[2] == grid.response[6]
        reported = predict(fit,grid; format=:r_table)
        @test reported.row == grid.row
        @test maximum(abs, reported.est .- expected.mu) < 3e-4
        dispersions = Dict(string(r) => value for (r, value) in
                           zip(fit.response_labels, GL._bridge_grouped_dispersion(fit.fit)))
        @test maximum(abs, [dispersions[r] for r in grid.response] .- expected.phi) < 3e-4
        η_gap = maximum(abs, predict(fit,grid; type=:link,format=:r_vector) .- expected.eta)
        @test η_gap < 3e-5
        Random.seed!(197)
        next_value = rand()
        Random.seed!(197)
        samples = simulate(fit; newdata=grid,seed=621,nsim=5)
        @test rand() == next_value
        @test samples == simulate(fit; newdata=grid,seed=621,nsim=5,condition_on_RE=true)
        @test samples == simulate(fit; newdata=merge(grid,(; weights=fill(17,6))),seed=621,nsim=5)
        @test size(samples) == (6,5)
        reference = hcat(expected.X1,expected.X2,expected.X3,expected.X4,expected.X5)
        gap = maximum(abs,samples-reference)
        @test gap < (tag in ("nb1","nb2") ? eps() : 3e-4)
        single = (; unit=grid.unit[2:2],response=grid.response[2:2])
        one = simulate(fit; newdata=single,seed=621,nsim=5)
        @test size(one)==(5,1)
        @test maximum(abs,one-readdlm(stem * ".one",'\t',Float64)) <
            (tag in ("nb1","nb2") ? eps() : 3e-4)
        @test simulate(fit; newdata=single,seed=621) == one[1:1,:]
        @test_throws ArgumentError simulate(fit; newdata=(; unit=[1],response=["absent"]),seed=621)
        @test_throws ArgumentError simulate(fit; newdata=(; unit=[1],response=[missing]),seed=621)
        @info "Fresh grouped-family replay" tag layout policy η_gap gap
    end
end
