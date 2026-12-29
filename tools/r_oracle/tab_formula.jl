using DelimitedFiles, Distributions, GLLVModels, LinearAlgebra, Test

root = only(ARGS)
read_case(name) = first(readdlm(joinpath(root, "$name.tsv"), '\t', Any; header=true))
asvalue(x) = x == "NA" ? missing : Float64(x)

function check_prediction(fit, expected, measured)
    for (type, column) in ((:link, 3), (:response, 4))
        result = predict(fit; type, format=:table)
        @test collect(zip(result.unit, result.response)) ==
              collect(zip(Int.(expected[:, 1]), string.(expected[:, 2])))
        @test fitted(fit; type) == result.est
        @test maximum(abs, result.est - Float64.(expected[:, column])) <= 1e-6
    end
    @test nobs(fit) == measured
end

@testset "Pinned tail-adjusted cover models" begin
    for (name, cover_family) in (("tab", tab(0.15)), ("zitab", zi_tab(0.1)))
        @testset "$name" begin
            input = read_case("$name-input")
            data = (; unit=Int.(input[:, 1]), response=string.(input[:, 2]), value=Float64.(input[:, 3]))
            fit = gllvm(:(value ~ 1), data; unit=:unit, response=:response, family=cover_family)
            likelihood = read_case("$name-lik")
            @test GLLVModels.is_converged(fit; include_hessian=true)
            @test loglikelihood(fit) ≈ likelihood[1, 1] atol=1e-8 rtol=0
            @test coef(fit) ≈ Float64.(vec(read_case("$name-beta"))) atol=2e-6 rtol=0
            expected_covariance = Float64.(read_case("$name-cov"))
            @test vcov(fit) ≈ expected_covariance atol=3e-5 rtol=0
            intervals = confint(fit)
            half_width = quantile(Normal(), 0.975) .* sqrt.(diag(expected_covariance))
            @test intervals.upper .- intervals.estimate ≈ half_width atol=2e-6 rtol=0
            @test intervals.estimate .- intervals.lower ≈ half_width atol=2e-6 rtol=0
            expected_family = read_case("$name-family")
            @test family(fit).response == string.(expected_family[:, 1])
            @test family(fit).precision ≈ Float64.(expected_family[:, 2]) atol=2e-6 rtol=0
            @test family(fit).zero_inflation ≈ Float64.(expected_family[:, 3]) atol=2e-6 rtol=0
            check_prediction(fit, read_case("$name-prediction"), likelihood[1, 2])

            fresh = read_case("$name-fresh")
            newdata = (; unit=Int.(fresh[:, 1]), response=string.(fresh[:, 2]))
            @test predict(fit, newdata; type=:response) ≈ Float64.(fresh[:, 3]) atol=2e-6 rtol=0
            result = residuals(fit; scale=:uniform, seed=94)
            expected = Float64.(read_case("$name-residual"))
            for (index, values) in enumerate((result.cdf_lower, result.cdf_upper, result.residual))
                @test Float64.(values) ≈ expected[:, index] atol=2e-6 rtol=0
            end
            draws = simulate(fit; nsim=2, seed=82, condition_on_RE=true)
            expected_draws = Float64.(read_case("$name-draw"))
            @test iszero.(draws) == iszero.(expected_draws)
            @test isone.(draws) == isone.(expected_draws)
            @test Float64.(draws) ≈ expected_draws atol=3e-6 rtol=0
            @test_throws ArgumentError simulate(fit; newdata)
            @test_throws ArgumentError gllvm(:(value ~ 1), merge(data, (; value=fill(0.05, nobs(fit))));
                unit=:unit, response=:response, family=cover_family)
        end
    end
    @test zitab === zi_tab

    @testset "Weighted long and wide" begin
        input = read_case("tab-weighted-input")
        wide = (; unit=Int.(input[:, 1]), x=Float64.(input[:, 2]),
                  a=asvalue.(input[:, 3]), b=asvalue.(input[:, 4]))
        raw = read_case("tab-weighted-long-input")
        long = (; unit=Int.(raw[:, 1]), response=string.(raw[:, 2]), value=asvalue.(raw[:, 3]),
                  x=Float64.(raw[:, 4]))
        keep = miss_control(response="include")
        @test_logs (:warn, r"weighted objective") gllvm(:(responses(b, a) ~ 1 + x), wide;
            unit=:unit, weights=Float64.(input[:, 5]), family=tab(0.13), missing=keep)
        fit_w = gllvm(:(responses(b, a) ~ 1 + x), wide;
            unit=:unit, weights=Float64.(input[:, 5]), family=tab(0.13), missing=keep, silent=true)
        fit_l = gllvm(:(value ~ 0 + response + response & x), long;
            unit=:unit, response=:response, weights=Float64.(raw[:, 5]), family=tab(0.13),
            missing=keep, silent=true)
        for (name, fit) in (("tab-weighted-wide", fit_w), ("tab-weighted-long", fit_l))
            expected = read_case("$name-lik")
            @test GLLVModels.is_converged(fit)
            @test fit.loglik ≈ expected[1, 1] atol=1e-8 rtol=0
            check_prediction(fit, read_case("$name-prediction"), expected[1, 2])
            @test count(ismissing, residuals(fit; seed=52).residual) == 4
            @test_throws ArgumentError loglikelihood(fit)
            @test_throws ArgumentError vcov(fit)
            @test_throws ArgumentError confint(fit)
        end
        @test fit_w.loglik ≈ fit_l.loglik atol=1e-8 rtol=0
    end
end
