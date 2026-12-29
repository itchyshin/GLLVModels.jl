using GLLVModels, DelimitedFiles, LinearAlgebra, Test
using Distributions: Normal

const OUT = only(ARGS)
const ONE = :(responses(r1, r2, r3, r4, r5) ~ 1 + latent(1 | unit, d = 1, unique = false))
const TWO = :(responses(r1, r2, r3, r4, r5, r6) ~ 1 + latent(1 | unit, d = 2, unique = false))
const OPTIONS = (; unit = :unit, integration = :va)
read_fixture(tag, kind; type = Any) =
    readdlm(joinpath(OUT, "va-gaussian-fit-$tag-$kind.csv"), ',', type; header = true)

function data_table(tag)
    raw, header = read_fixture(tag, "data")
    names = Tuple(Symbol.(vec(header)))
    columns = ([v == "missing" ? missing : Float64(v) for v in raw[:, j]] for j in 2:size(raw, 2))
    return NamedTuple{names}((String.(raw[:, 1]), columns...))
end

function check_fit(tag, formula, measured; retained = false, family = Normal())
    data = data_table(tag)
    missing_policy = retained ? miss_control(response = "include") : miss_control()
    fit = gllvm(formula, data; OPTIONS..., family, missing = missing_policy)
    reference, _ = read_fixture(tag, "objective"; type = Float64)
    rparams, _ = read_fixture(tag, "parameters")
    rload, _ = read_fixture(tag, "loadings")
    rscore, _ = read_fixture(tag, "scores")
    values(name) = Float64.(rparams[rparams[:, 1] .== name, 2])
    islognormal = family isa Lognormal
    scale_name = islognormal ? "log_sigma_lognormal" : "log_sigma"
    ord = extract_ordination(fit; format = :r_matrix)
    summary_table = summary(fit; format = :table)
    header = summary_table.header
    L, M = Matrix(ord.loadings), Matrix(ord.scores)
    rL, rM = Float64.(rload[:, 2:end]), Float64.(rscore[:, 2:end])
    directions = sign.(vec(sum(L .* rL; dims = 1)))
    shared_covariance_diff = maximum(abs, L * L' - rL * rL')
    marginal_covariance_diff = maximum(abs, L * L' + Diagonal(fit.fit.φ²) -
                                            (rL * rL' + Diagonal(exp.(2 .* values(scale_name)))))
    score_diff = maximum(abs, M * Diagonal(directions) - rM)
    objective_diff = abs(fit.elbo - reference[1, 2])
    units = tag == "drop" ? filter(!=("u026"), data.unit) : data.unit

    @test header.family == (islognormal ? "lognormal" : "gaussian")
    @test header.link == (islognormal ? "log" : "identity")
    @test header.eval_method == "gh" && header.objective_type == "ELBO_GH"
    @test header.q == size(rL, 2)
    @test header.converged && !header.calibrated
    @test nobs(fit) == reference[1, 1]
    @test header.measured == measured
    @test objective_diff < 1e-6
    @test shared_covariance_diff < 1e-4
    @test marginal_covariance_diff < 1e-4
    @test score_diff < 1e-4
    @test maximum(abs, M * L' - rM * rL') < 2e-4
    @test maximum(abs, fit.fit.β - values("beta")) < 1e-4
    @test summary_table.estimates.parameter == rparams[:, 1]
    @test maximum(abs, log.(sqrt.(fit.fit.φ²)) - values(scale_name)) < 1e-4
    @test maximum(abs, vec(fit.cholesky_logdiag) - values("log_L_diag")) < 1e-4
    @test ord.row_id == rscore[:, 1]
    @test ord.loadings.rownames == rload[:, 1]
    @test getLV(fit).rownames == units
    @test getLV(fit) == ord.scores == extract_latent_scores(fit)
    @test getLoadings(fit) == ord.loadings
    @test getLV(fit; level = :unit_obs) === nothing
    objective_label = islognormal ? "exact lognormal marginal" : "exact Gaussian marginal"
    @test occursin(objective_label, sprint(show, MIME"text/plain"(), fit))
    @test_throws ArgumentError loglikelihood(fit)
    @test_throws ArgumentError predict(fit)
    @test_throws ArgumentError weights(fit)
    @test_throws ArgumentError sigma(fit)
    if header.q == 2
        @test maximum(abs, fit.cholesky_off .* prod(directions) - values("L_off")) < 1e-4
    else
        @test isempty(fit.cholesky_off)
    end
    if retained
        sd, _ = read_fixture(tag, "sd")
        posterior = getLV(fit; se = true)
        @test !posterior.calibrated
        @test sd[:, 1] == ord.row_id
        @test maximum(abs, Matrix(posterior.se) - Float64.(sd[:, 2:end])) < 1e-4
        @test posterior.scores["u026", "LV1"] == posterior.scores["u026", "LV2"] == 0
        @test posterior.se["u026", "LV1"] == posterior.se["u026", "LV2"] == 1
    else
        @test_throws ArgumentError getLV(fit; se = true)
    end
    println(tag, " ELBO, shared/marginal covariance and score differences ",
            (objective_diff, shared_covariance_diff, marginal_covariance_diff, score_diff))
    return fit
end

@testset "Public Gaussian and Lognormal variational fits" begin
    one = check_fit("one", ONE, 850)
    check_fit("two", TWO, 1080)
    check_fit("drop", TWO, 1074)
    masked = check_fit("masked", TWO, 1071; retained = true)
    for (tag, formula, measured, gaussian_fit) in (("log-one", ONE, 850, one), ("log-masked", TWO, 1071, masked))
        log_fit = check_fit(tag, formula, measured; retained = tag == "log-masked", family = lognormal())
        table = data_table(tag)
        jacobian = sum(log(v) for column in values(table)[2:end] for v in column if !ismissing(v))
        @test log_fit.elbo + jacobian ≈ gaussian_fit.elbo atol=1e-7 rtol=0
    end
    positive = data_table("log-one")
    @test_throws ArgumentError gllvm(ONE, merge(positive, (; r1 = zeros(length(positive.unit))));
                                     OPTIONS..., family = lognormal())
    two = data_table("two")
    three = :(responses(r1, r2, r3, r4, r5, r6) ~ 1 + latent(1 | unit, d = 3, unique = false))
    @test_throws ArgumentError gllvm(three, two; OPTIONS...)
    @test_throws ArgumentError gllvm(TWO, data_table("masked"); OPTIONS...)
    small = :(responses(r1, r2) ~ 1 + latent(1 | unit, d = 1, unique = false))
    error = try
        gllvm(small, data_table("small"); OPTIONS...)
    catch e
        e
    end
    @test error isa ArgumentError
    @test occursin("Ledermann", sprint(showerror, error))
    @test_throws ArgumentError gllvm(:(responses(r1, r2, r3, r4, r5, r6) ~ 1), two; OPTIONS...)
    @test_throws ArgumentError gllvm(TWO, merge(two, (; r1 = fill(Inf, length(two.unit)))); OPTIONS...)
    ll_fit = gllvm(TWO, two; unit = :unit)
    @test isfinite(loglikelihood(ll_fit))
end
