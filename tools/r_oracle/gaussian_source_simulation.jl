using DelimitedFiles, GLLVModels, LinearAlgebra, Random, StatsModels, Test

response_file, tree_file = ARGS[1:2]
oracles = ARGS[3:end]
@assert !isempty(oracles)
@assert realpath(pathof(GLLVModels)) == realpath(joinpath(@__DIR__, "..", "..", "src", "GLLVModels.jl"))
raw, headers = readdlm(response_file, ',', Any; header=true)
columns = NamedTuple{Tuple(Symbol.(vec(headers)))}(Tuple(collect.(eachcol(raw))))
wide = merge(columns, (; x=Float64.(columns.x), cluster=string.(columns.cluster)))
long = (unit=repeat(wide.unit; inner=4), cluster=repeat(wide.cluster; inner=4),
        response=repeat(["a","b","c","d"]; outer=length(wide.unit)),
        x=repeat(wide.x; inner=4), value=vec(permutedims(hcat(wide.a,wide.b,wide.c,wide.d))))
tree = strip(read(tree_file, String))
phy, tips = GLLVModels._phylo_latent_tree_precision(tree)
kernel_labels = sort(unique(wide.cluster))
indices = [findfirst(==(name),tips)::Int for name in kernel_labels]
A = GLLVModels._response_precision_covariance(phy.Q, phy.species_aug_id[indices])
env = (; tree, A)

@testset "Gaussian relationship simulation and ranks" begin
    for marker in (:phylo_indep,:phylo_dep,:phylo_latent,:animal_dep), layout in (:wide,:long)
        bar = layout === :wide ? :(1 | cluster) : :(0 + response | cluster)
        provider = marker === :animal_dep ? :A : :tree
        term = marker === :phylo_latent ?
            :(phylo_latent(cluster, tree=tree, rho=.55, unique=true)) :
            Expr(:call,marker,bar,Expr(:kw,provider,provider),Expr(:kw,:rho,.55))
        formula = layout === :wide ? :(responses(a,b,c,d) ~ 1+shared(x)+$term) :
                                     :(value ~ 0+response+x+$term)
        order = layout === :wide ? collect(eachindex(long.unit)) : reverse(eachindex(long.unit))
        input = layout === :wide ? wide : map(col->col[order],long)
        fit = gllvm(formula,input;unit=:unit,kernel_env=env,
                    kernel_labels=provider === :A ? kernel_labels : nothing)
        @test fit.converged
        seed, draws = 719, 5
        next_random = rand(copy(Random.default_rng()), UInt64)
        conditional = simulate(fit; nsim=draws, seed, condition_on_RE=true)
        native = simulate(fit, draws; seed)
        @test rand(copy(Random.default_rng()), UInt64) == next_random
        @test size(conditional) == size(native) == (256, draws)
        @test size(simulate(fit; seed), 2) == 1
        @test simulate(fit; nsim=draws, rng=MersenneTwister(17)) ==
              simulate(fit; nsim=draws, rng=MersenneTwister(17))
        @test_throws ArgumentError simulate(fit, 2; nsim=2)
        @test_throws ArgumentError simulate(fit; nsim=0)
        @test_throws ArgumentError simulate(fit; seed, rng=MersenneTwister(17))

        # A unit innovation in the simulation transform determines its covariance.
        # Use the frozen R design row IDs and keep the test independent of a draw count.
        selected_rows = [1, 2, 5, 16, 97, 200, 256]
        factors = GLLVModels._source_marginal_factors(fit)
        covariance = fit.sigma_eps^2 * Matrix{Float64}(I, length(selected_rows), length(selected_rows))
        for (; units, responses) in factors
            cols = kron(units, responses)[fit.prediction_frame.order[selected_rows], :]
            covariance .+= cols * cols'
        end

        ranks = diagnostic_table(residuals(fit; type=:simulation_rank, scale=:uniform,
                                          response=["d","b","d"], nsim=draws, seed))
        full = diagnostic_table(residuals(fit; type=:simulation_rank, scale=:uniform, ndraws=draws, seed))
        @test length(full.u) == 256
        @test ranks.var".row" == findall(in(("b", "d")), full.trait)
        @test all(==(seed), ranks.seed)
        @test ranks.residual == ranks.u
        rebuilt = GLLVModels._coefficient_r_uniforms(seed+1, length(ranks.u))
        @test ranks.u == [(count(<(y), conditional[row,:]) +
                           u * (count(==(y), conditional[row,:]) + 1)) / (draws+1)
                           for (row,y,u) in zip(ranks.var".row", ranks.observed, rebuilt)]

        qq = predictive_check(fit; residual_type=:simulation_rank, response=["b","d"], nsim=draws, seed)
        @test diagnostic_table(qq).u == ranks.u
        @test all(==(true), diagnostic_table(qq).condition_on_RE)

        for oracle in oracles
            path(kind) = joinpath(oracle, "$marker-$layout-$kind.csv")
            frozen, _ = readdlm(path("conditional"), ',', Any; header=true)
            training = predict(fit; format=:table)
            @test training.unit == Int.(frozen[:,1])
            @test training.response == String.(frozen[:,2])
            @test conditional ≈ Float64.(frozen[:,4:8]) atol=2e-5 rtol=0
            fresh, _ = readdlm(path("fresh"), ',', Any; header=true)
            newdata = (unit=Int.(fresh[:,1]), cluster=String.(fresh[:,2]), x=Float64.(fresh[:,3]),
                       response=String.(fresh[:,4]))
            new_draws = simulate(fit; newdata, nsim=draws, seed)
            @test new_draws == simulate(fit; newdata, nsim=draws, seed, condition_on_RE=true)
            @test new_draws ≈ Float64.(fresh[:,6:10]) atol=2e-5 rtol=0
            @test new_draws[1,:] != new_draws[3,:]

            rank_ref, _ = readdlm(path("rank"), ',', Any; header=true)
            @test ranks.u ≈ Float64.(rank_ref[:,5]) atol=1e-14 rtol=0
            @test ranks.var".row" == Int.(rank_ref[:,1])
            @test ranks.trait == String.(rank_ref[:,2])
            @test ranks.observed == Float64.(rank_ref[:,4])
            r_cov, _ = readdlm(path("marginal-cov"), ',', Float64; header=true)
            @test covariance ≈ r_cov atol=2e-5 rtol=0
            r_marginal, _ = readdlm(path("marginal-stream"), ',', Float64; header=true)
            @test maximum(abs, native - r_marginal) > .1
        end
    end
end
