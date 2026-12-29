using DelimitedFiles, GLLVModels, Test
using Distributions: Gamma
using StatsModels: coefnames, modelmatrix, nobs
import StatsModels

function read_scalar_fixture(root, name)
    values, header = readdlm(joinpath(root, name * ".csv"), ',', Any; header = true)
    return values, Tuple(Symbol.(vec(header)))
end

function scalar_input(root, tag, layout)
    values, names = read_scalar_fixture(root, "$tag-$layout-input")
    measurement = tag == "gamma" ? Float64 : Int
    columns = map(enumerate(names)) do (j, name)
        name === :unit && return Int.(values[:, j])
        name === :response && return string.(values[:, j])
        return [x == "NA" ? missing : measurement(x) for x in values[:, j]]
    end
    return NamedTuple{names}(Tuple(columns))
end

function scalar_training_fit(data, tag, wide, policy, rank; separate_gamma = true)
    family = tag == "nb1" ? nbinom1() : tag == "nb2" ? nbinom2() : Gamma()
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

@testset "Retained NB1, NB2 and Gamma training design" begin
    root = only(ARGS)
    for tag in ("nb1", "nb2", "gamma"), layout in ("wide", "long")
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
                @test any(iszero, first(native)) == (tag != "gamma")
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
