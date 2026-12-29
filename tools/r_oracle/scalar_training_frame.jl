using DelimitedFiles, GLLVModels, Test
using Distributions: Beta, Gamma
using StatsModels: coefnames, modelmatrix, nobs
import StatsModels

function read_scalar_fixture(root, name)
    values, header = readdlm(joinpath(root, name * ".csv"), ',', Any; header = true)
    return values, Tuple(Symbol.(vec(header)))
end

function scalar_input(root, tag, layout)
    values, names = read_scalar_fixture(root, "$tag-$layout-input")
    measurement = tag in ("beta", "gamma") ? Float64 : Int
    columns = map(enumerate(names)) do (j, name)
        name === :unit && return Int.(values[:, j])
        name === :response && return string.(values[:, j])
        return [x == "NA" ? missing : measurement(x) for x in values[:, j]]
    end
    return NamedTuple{names}(Tuple(columns))
end

function scalar_training_fit(data, tag, wide, policy, rank; separate_gamma = true)
    family = tag == "nb1" ? nbinom1() : tag == "nb2" ? nbinom2() : tag == "beta" ? Beta() : Gamma()
    options = (; family, unit = :unit, keep_data = true, missing = miss_control(response = policy))
    if tag == "gamma" && separate_gamma
        options = merge(options, (; disp_group = :response))
    end
    if wide
        formula = rank == 0 ? :(responses(c, b, a) ~ 1) :
            :(responses(c, b, a) ~ 1 + latent(1 | unit, d = 1, unique = false))
        return gllvm(formula, data; options...)
    end
    return gllvm(@formula(value ~ 1), data; response = :response, K = rank, options...)
end

@testset "Retained scalar training design" begin
    root = first(ARGS)
    families = "--beta-only" in ARGS ? ("beta",) : ("nb1", "nb2", "gamma")
    for tag in families, layout in ("wide", "long")
        data = scalar_input(root, tag, layout)
        wide = layout == "wide"
        @test !issorted(data.unit)
        for (rank, policy) in ((0, "include"), (0, "drop"), (1, "include"))
            prefix = "$tag-$layout" * (rank == 0 ? "-" : "-rank-one-") * policy
            @testset "$prefix" begin
                object = scalar_training_fit(data, tag, wide, policy, rank)
                expected, _ = read_scalar_fixture(root, "$prefix-frame")
                design, design_names = read_scalar_fixture(root, "$prefix-matrix")
                metrics, _ = read_scalar_fixture(root, "$prefix-fit")
                frame_names = Tuple(Symbol.(readlines(joinpath(root, "$prefix-frame-names.txt"))))
                term_names = readlines(joinpath(root, "$prefix-terms.txt"))
                native = modelframe(object)
                report = modelframe(object; format = :r_table)
                X = modelmatrix(object)
                effects = terms(object)
                report_terms = terms(object; format = :r_table)

                for accessor in (modelframe, modelmatrix, terms)
                    @test_throws r"stores no formula or training data" accessor(
                        object; rule = :gllvmtmb_julia)
                    @test_throws MethodError accessor(object.fit)
                    @test_throws r"stores no formula or training data" accessor(
                        object.fit; rule = :gllvmtmb_julia)
                end

                @test keys(native) == (:value, :response)
                @test keys(report) == frame_names
                @test Tuple(StatsModels.termvars(effects)) == keys(native)
                @test string.(StatsModels.termvars(report_terms)) == term_names[1:2]
                @test StatsModels.omitsintercept(report_terms) && term_names[3] == "0"
                @test X == Float64.(design)
                @test collect(string.(design_names)) == string.(frame_names[2], coefnames(object))
                @test first(native) == first(report)
                @test first(native) ≈ Float64.(expected[:, 4]) atol=1e-13 rtol=0
                @test string.(native.response) == string.(last(report)) == string.(expected[:, 3])
                @test nobs(object) == metrics[1, 2] == length(first(native)) == size(X, 1) == 355
                @test all(isfinite, first(native))
                @test any(iszero, first(native)) == (tag in ("nb1", "nb2"))
                idx = indexin(string.(native.response), coefnames(object))
                @test X * object.fit.β == [object.fit.β[j] for j in idx]

                if rank == 0 || metrics[1, 3] == "converged"
                    @test object.fit.converged && metrics[1, 3] == "converged"
                    @test loglikelihood(object) ≈ metrics[1, 1] atol=3e-6 rtol=0
                else
                    @test tag == "nb2" && rank == 1 && metrics[1, 3] == "boundary"
                    @info "Fitted training report at convergence boundary" prefix r=metrics[1, 3] julia=object.fit.converged julia_loglik=loglikelihood(object) r_loglik=metrics[1, 1]
                end

                first(native)[1] = -1
                X[1, :] .= -1
                @test first(modelframe(object))[1] ≈ expected[1, 4] atol=1e-13 rtol=0
                @test modelmatrix(object)[1, :] == design[1, :]
                @test_throws ArgumentError modelframe(object; format = :invalid)

                if tag == "beta"
                    observed = .!ismissing.(object.responses)
                    values = coalesce.(object.responses, 0.5)
                    @test fitted(object) == predict(object.fit, values; mask=observed)
                    @test isequal(residuals(object; type=:pearson),
                                  residuals(object.fit, values; mask=observed, type=:pearson))
                    if rank == 0
                        @test getLoadings(object) === nothing
                        @test getLV(object) === nothing
                    else
                        @test getLoadings(object) == object.fit.Λ
                        scores = getLV(object)
                        key_order = Dict(string(unit) => j for (j, unit) in enumerate(object.units))
                        indices = [key_order[label] for label in scores.rownames]
                        raw_scores = getLV(object.fit, values; rotate=false, mask=observed)
                        @test Matrix(scores) == raw_scores[indices, :]
                    end
                    draws = simulate(object; seed=104, nsim=2)
                    observed_count = policy == "include" ? length(observed) : count(observed)
                    @test size(draws) == (observed_count, 2)
                    @test count(!ismissing, draws) == 2count(observed)
                    @test all(x -> 0 < x < 1, skipmissing(draws))
                    ranks = residuals(object; type=:simulation_rank, nsim=2, seed=104)
                    table = diagnostic_table(ranks)
                    @test length(table.trait) == observed_count
                    @test all(==(7), table.family_id)
                    @test count(ismissing, table.residual) == observed_count - count(observed)
                    @test_throws ArgumentError update(object)
                    if rank == 1 && wide
                        @test all(isfinite, getLV(object; se=true).se)
                        @test all(isfinite, vcov(object))
                    end
                end
            end
        end

        if tag == "gamma"
            separate = scalar_training_fit(data, tag, wide, "include", 0)
            shared = scalar_training_fit(data, tag, wide, "include", 0; separate_gamma = false)
            @test all(==(first(shared.fit.α)), shared.fit.α)
            @test length(unique(separate.fit.α)) == 3
            @test modelmatrix(shared) == modelmatrix(separate)
            @test modelframe(shared) == modelframe(separate)
        end
    end
end
