using DelimitedFiles, Distributions, GLLVModels, Random, Test

source, oracle = ARGS
function read_report(path)
    data, keys = readdlm(path, ',', Any; header=true)
    return NamedTuple{Tuple(Symbol.(vec(keys)))}(Tuple(collect.(eachcol(data))))
end
expected = (; (Symbol(name) => read_report(joinpath(oracle, name * ".csv"))
               for name in ("fits", "training", "fresh", "simulation", "se", "vcov"))...)
data, _ = readdlm(source, ',', Any; header=true)
units = Int.(data[:, 1])
labels = String.(data[:, 2])
offsets = Float64.(data[:, 4])
p, n = 4, 100
format_cells(values, idx) = vec(values)[idx]
to_observed(raw) = [x == "NA" ? missing : Float64(x) for x in raw]

@testset "Pinned retained Poisson exposure workflow" begin
    for dataset in ("complete", "masked"), layout in ("wide", "long")
        counts = Union{Int,Missing}[Int(x) for x in data[:, 3]]
        dataset == "masked" && (counts[[17, 142, 396]] .= missing)
        Y = reshape(counts, p, n)
        long = (; unit=units, response=labels, value=counts, log_exposure=offsets)
        wide = (; unit=1:n, a=Y[1, :], b=Y[2, :], c=Y[3, :], d=Y[4, :],
                log_exposure=offsets[1:p:end])
        mask = miss_control(response="include")
        fit = if layout == "wide"
            gllvm(:(responses(a, b, c, d) ~ 1 + latent(1 | unit, d=1, unique=false)), wide;
                  family=Poisson(), unit=:unit, keep_data=true, offset=:log_exposure, missing=mask)
        else
            gllvm(@formula(value ~ 1), long; family=Poisson(), K=1, unit=:unit,
                  response=:response, keep_data=true, offset=:log_exposure, missing=mask)
        end

        pick(table) = findall((table.dataset .== dataset) .& (table.layout .== layout))
        cells(table, rows) = p .* (Int.(table.unit[rows]) .- 1) .+
            [only(findall(==(label), ["a", "b", "c", "d"])) for label in table.response[rows]]
        m = only(pick(expected.fits))
        t = pick(expected.training)
        idx = cells(expected.training, t)
        @test nobs(fit) == expected.fits.nobs[m]
        @test loglikelihood(fit) ≈ expected.fits.loglik[m] atol=1e-5 rtol=0
        @test length(unique(idx)) == length(counts)
        @test isequal(counts[idx], to_observed(expected.training.observed[t]))
        @test offsets[idx] ≈ Float64.(expected.training.log_exposure[t]) atol=1e-14 rtol=0
        conditional_gap = maximum(abs, format_cells(predict(fit; type=:link), idx) .-
                                     Float64.(expected.training.conditional[t]))
        population_gap = maximum(abs, format_cells(predict(fit; type=:link, re_form=:zero), idx) .-
                                    Float64.(expected.training.population[t]))
        mean_gap = maximum(abs, format_cells(fitted(fit), idx) .-
                              Float64.(expected.training.response_mean[t]))
        @info "Poisson offset training errors by cell" dataset layout conditional_gap population_gap mean_gap
        @test conditional_gap < 2e-5
        @test population_gap < 2e-5
        @test mean_gap < 2e-4

        fresh = expected.fresh
        f = pick(fresh)
        grid = (; unit=Int.(fresh.unit[f]), response=String.(fresh.response[f]),
                log_exposure=Float64.(fresh.log_exposure[f]))
        link = predict(fit, grid; type=:link, format=:r_table)
        population = predict(fit, grid; type=:link, re_form=:zero, format=:r_vector)
        means = predict(fit, grid; format=:r_vector)
        @test link.response == grid.response
        @test link.unit == grid.unit
        @test link.est ≈ Float64.(fresh.conditional[f]) atol=2e-5 rtol=0
        @test population ≈ Float64.(fresh.population[f]) atol=2e-5 rtol=0
        @test means ≈ Float64.(fresh.response_mean[f]) atol=2e-4 rtol=0
        @test link.est[end] == population[end]
        @test link.est[3] - link.est[2] ≈ 0.7 atol=1e-12
        bare = (; grid.unit, grid.response)
        @test_throws ArgumentError predict(fit, bare)
        @test predict(fit, bare; offset=grid.log_exposure, format=:r_vector) == means

        s = pick(expected.simulation)
        @test cells(expected.simulation, s) == collect(eachindex(counts))
        observed_draws = simulate(fit; seed=73421, nsim=2, condition_on_RE=true)
        @test isequal(observed_draws, hcat(to_observed(expected.simulation.seed_draw_1[s]),
                                          to_observed(expected.simulation.seed_draw_2[s])))
        if dataset == "complete"
            s = pick(expected.se)
            aligned = cells(expected.se, s)
            link_se = predict(fit; se_fit=true, type=:link).se_fit
            mean_se = predict(fit; se_fit=true, type=:response).se_fit
            @test format_cells(link_se, aligned) ≈ Float64.(expected.se.se_link[s]) atol=2e-5 rtol=0
            @test format_cells(mean_se, aligned) ≈ Float64.(expected.se.se_response[s]) atol=2e-4 rtol=0
            c = pick(expected.vcov)
            covariance = vcov(fit; format=:matrix)
            prefix = layout == "wide" ? "trait" : "response"
            observed_v = [covariance[prefix * expected.vcov.response_1[i],
                                     prefix * expected.vcov.response_2[i]] for i in c]
            @test observed_v ≈ Float64.(expected.vcov.covariance[c]) atol=2e-6 rtol=0
            @test all(isfinite, getLV(fit; se=true).se)
        end
    end
end
