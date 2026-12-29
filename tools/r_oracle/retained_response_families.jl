using DelimitedFiles, GLLVModels, StatsModels, Test
using Distributions: Binomial, Gamma

function read_table(root, name)
    data, names = readdlm(joinpath(root, name * ".csv"), ',', Any; header = true)
    return data, Tuple(Symbol.(vec(names)))
end

function oracle_data(root, layout, measurement)
    raw, keys = read_table(root, layout)
    columns = map(enumerate(keys)) do (i, key)
        key === :unit && return Int.(raw[:, i])
        key === :response && return String.(raw[:, i])
        return [x == "NA" ? missing : measurement(x) for x in raw[:, i]]
    end
    return NamedTuple{keys}(Tuple(columns))
end

function retained_formula_fit(tag, rank, layout, policy, wide, long)
    family = tag == "nb1" ? nbinom1() : tag == "gamma" ? Gamma() : Binomial()
    options = (; family, unit = :unit, keep_data = true, missing = miss_control(response = policy))
    options = tag == "gamma" ? (; options..., disp_group = :species) : options
    if layout == "long"
        return tag == "grouped-binomial" ?
               gllvm(:(cbind(value, failure) ~ 1), long; options..., response = :response, K = rank) :
               gllvm(@formula(value ~ 1), long; options..., response = :response, K = rank)
    end
    lhs = tag == "grouped-binomial" ?
          :(responses(a = cbind(a, af), b = cbind(b, bf), c = cbind(c, cf))) :
          :(responses(a, b, c))
    rhs = rank == 0 ? 1 : :(1 + latent(1 | unit, d = 1, unique = false))
    return gllvm(Expr(:call, :~, lhs, rhs), wide; options...)
end

root = only(ARGS)
@testset "Ordinary retained response reports" begin
    for tag in ("nb1", "bernoulli", "grouped-binomial", "gamma")
        @testset "$tag" begin
            directory = joinpath(root, tag)
            measurement = tag == "gamma" ? Float64 : Int
            wide = oracle_data(directory, "wide", measurement)
            long = oracle_data(directory, "long", measurement)
            for rank in 0:1, layout in ("wide", "long"), policy in ("include", "drop")
                fit = retained_formula_fit(tag, rank, layout, policy, wide, long)
                expected, keys = read_table(directory, "$layout-$rank-$policy")
                metrics, _ = read_table(directory, "$layout-$rank-$policy-fit")
                @test fit.fit.converged
                @test nobs(fit) == metrics[1, 2] == (tag == "grouped-binomial" ? 353 : 355)
                @test dof(fit) == metrics[1, 3]
                @test dof_residual(fit) == nobs(fit) - dof(fit)
                @test coefnames(fit) == ["a", "b", "c"]
                @test loglikelihood(fit) ≈ metrics[1, 1] atol=3e-6 rtol=0
                @test loglikelihood(fit; format = :report).nobs == nobs(fit)

                eta = predict_missing(fit; format = :r_table)
                mu = predict_missing(fit; type = :response)
                labels = layout == "wide" ? eta.trait : eta.response
                response_key = layout == "wide" ? :trait : :response
                @test keys == (:original_row, :model_row, :unit, response_key, :est, :mu)
                @test Base.keys(eta) == keys[1:5]
                @test eta.original_row == Int.(expected[:, 1])
                @test eta.model_row == Int.(expected[:, 2])
                @test eta.unit == Int.(expected[:, 3])
                @test string.(labels) == String.(expected[:, 4])
                @test maximum(abs, eta.est - Float64.(expected[:, 5]); init = 0.0) < 5e-6
                @test maximum(abs, mu.est - Float64.(expected[:, 6]); init = 0.0) < 5e-6
                @test mu.response == labels
                expected_mean = tag in ("bernoulli", "grouped-binomial") ? 1 ./ (1 .+ exp.(-eta.est)) : exp.(eta.est)
                @test mu.est ≈ expected_mean
                @test !(22 in mu.unit)
                @test_throws ArgumentError predict_missing(fit; se = true)
                @test_throws ArgumentError predict_missing(fit; se = true, se_route = :boot)
                @test fitted(fit) == predict(fit)
                @test count(isnan, residuals(fit; type = :pearson)) == 360 - nobs(fit)
                if tag in ("nb1", "gamma")
                    disp, _ = read_table(directory, "$layout-$rank-$policy-dispersion")
                    native_dispersion = tag == "nb1" ? fit.fit.φ : fit.fit.α
                    @test native_dispersion ≈ Float64.(disp[:, 2]) atol=3e-4 rtol=0
                elseif tag == "grouped-binomial"
                    @test fit.trials[1, 1] == fit.trials[2, 8] == 0
                    @test !ismissing(fit.responses[1, 22]) && fit.responses[1, 22] == 0
                    @test fit.trials[1, 22] > 1
                    if policy == "include"
                        @test (1, "a") in collect(zip(mu.unit, string.(mu.response)))
                        @test (8, "b") in collect(zip(mu.unit, string.(mu.response)))
                    end
                end
            end
            if tag in ("nb1", "gamma")
                formula = :(responses(a, b, c) ~ 1 + latent(1 | unit, d = 1, unique = false))
                family = tag == "nb1" ? nbinom1() : Gamma()
                policy = miss_control(response = "include")
                old = gllvm(formula, wide; family, unit = :unit, missing = policy, disp_group = :species)
                new = retained_formula_fit(tag, 1, "wide", "include", wide, long)
                @test typeof(old) === typeof(new.fit)
                @test coef(old) == coef(new)
                @test loglikelihood(old) == loglikelihood(new)
                if tag == "gamma"
                    shared = gllvm(formula, wide; family, unit = :unit, missing = policy)
                    retained = gllvm(formula, wide; family, unit = :unit, missing = policy, keep_data = true)
                    @test shared isa GLLVModels.GammaFit
                    @test length(retained.fit.α) == 1
                    @test loglikelihood(retained) ≈ loglikelihood(shared) atol=1e-6 rtol=0
                end
            elseif tag == "grouped-binomial"
                formula = :(responses(a = cbind(a, af), b = cbind(b, bf), c = cbind(c, cf)) ~
                            1 + latent(1 | unit, d = 1, unique = false))
                old = gllvm(formula, wide; family = Binomial(), unit = :unit)
                new = retained_formula_fit(tag, 1, "wide", "include", wide, long)
                @test old isa GLLVModels.BinomialFit
                @test coef(old) == coef(new)
                @test loglikelihood(old) == loglikelihood(new)
                zero_wide = (; wide..., a = copy(wide.a), af = copy(wide.af))
                zero_wide.a[16] = zero_wide.af[16] = 0
                zero = retained_formula_fit(tag, 0, "wide", "include", zero_wide, long)
                @test nobs(zero) == 352
                zero_report = predict_missing(zero)
                @test (16, :a) in collect(zip(zero_report.unit, zero_report.response))
                zero_long = (; long..., value = copy(long.value), failure = copy(long.failure))
                i = findfirst(==((16, "a")), collect(zip(long.unit, long.response)))
                zero_long.value[i] = zero_long.failure[i] = 0
                @test_throws ArgumentError retained_formula_fit(tag, 0, "long", "include", wide, zero_long)

            end
        end
    end
end
