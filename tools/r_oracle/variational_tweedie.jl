using GLLVModels, DelimitedFiles, LinearAlgebra, Test

const GL = GLLVModels
const OUT = only(ARGS)
const ONE = :(responses(r1, r2, r3, r4, r5) ~ 1 + latent(1 | unit, d = 1, unique = false))
const TWO = :(responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = false))
const INCLUDE = miss_control(response = "include")
read_fixture(tag, key; type = Any) =
    readdlm(joinpath(OUT, "va-tweedie-fit-$tag-$key.csv"), ',', type; header = true)

function read_wide(tag)
    raw, header = read_fixture(tag, "data")
    names = Tuple(Symbol.(vec(header)))
    columns = ([v == "missing" ? missing : Float64(v) for v in raw[:, j]] for j in 2:size(raw, 2))
    return NamedTuple{names}((String.(raw[:, 1]), columns...))
end

function verify_fit(tag, formula, fixed_power, measured; retain = true)
    data = read_wide(tag)
    family = tweedie(p = fixed_power)
    fit = gllvm(formula, data; unit = :unit, family, integration = :va,
                missing = retain ? INCLUDE : miss_control())
    reference, _ = read_fixture(tag, "objective"; type = Float64)
    params, _ = read_fixture(tag, "parameters")
    rscores, _ = read_fixture(tag, "scores")
    rloadings, _ = read_fixture(tag, "loadings")
    values(name) = Float64.(params[params[:, 1] .== name, 2])
    ord, post = extract_ordination(fit; format = :r_matrix), getLV(fit; se = true)
    s = summary(fit; format = :table)
    L, M = Matrix(ord.loadings), Matrix(ord.scores)
    p, q = size(L)
    rL = Float64.(rloadings[:, 2:end])
    rM = Float64.(rscores[:, 2:(q+1)])
    rSD = Float64.(rscores[:, (q+2):end])
    orientation = sign.(vec(sum(L .* rL; dims = 1)))
    objective_error = abs(fit.elbo - reference[1, 2])
    covariance_error = maximum(abs, L * L' - rL * rL')
    score_error = maximum(abs, M * Diagonal(orientation) - rM)
    sd_error = maximum(abs, Matrix(post.se) - rSD)
    logphi = s.estimates.estimate[s.estimates.parameter .== "log_phi_tweedie"]
    raw_power = s.estimates.estimate[s.estimates.parameter .== "logit_p_tweedie"]
    dispersion_error = maximum(abs, exp.(logphi) - exp.(values("log_phi_tweedie")))
    power_error = isempty(raw_power) ? 0.0 : maximum(abs, GL._tweedie_rank_power.(raw_power) - GL._tweedie_rank_power.(values("logit_p_tweedie")))
    @test (s.header.family, s.header.link) == ("tweedie", "log")
    @test s.header.eval_method == "gh" && s.header.objective_type == "ELBO_GH"
    @test s.header.q == q && s.header.p == p && s.header.converged && !s.header.calibrated
    @test nobs(fit) == reference[1, 1] && s.header.measured == measured
    @test objective_error < 1e-6
    @test max(covariance_error, score_error, sd_error, dispersion_error, power_error) < 5e-4
    @test maximum(abs, M * L' - rM * rL') < 2e-4
    @test maximum(abs, fit.fit.β - values("beta")) < 1e-4
    @test s.estimates.parameter == params[:, 1]
    @test length(logphi) == p && fit.family.p === fixed_power
    @test length(raw_power) == (fixed_power === nothing ? p : 0)
    @test isempty(raw_power) || maximum(raw_power) - minimum(raw_power) > 0.1
    @test fit.fit.logshape == vcat(logphi, raw_power)
    @test maximum(abs, vec(fit.cholesky_logdiag) - values("log_L_diag")) < 1e-4
    @test ord.row_id == rscores[:, 1] && ord.loadings.rownames == rloadings[:, 1]
    @test post.scores.rownames == post.se.rownames == data.unit
    @test !post.calibrated
    @test post.scores == ord.scores == extract_latent_scores(fit)
    @test getLoadings(fit) == ord.loadings
    @test occursin("Gauss–Hermite order = 7", sprint(show, MIME"text/plain"(), fit))
    @test_throws ArgumentError loglikelihood(fit)
    @test_throws ArgumentError predict(fit)
    @test_throws ArgumentError weights(fit)
    @test_throws ArgumentError sigma(fit)
    if q == 2
        @test maximum(abs, fit.cholesky_off .* prod(orientation) - values("L_off")) < 1e-4
        @test post.scores["u139", "LV1"] == post.scores["u139", "LV2"] == 0
        @test post.se["u139", "LV1"] == post.se["u139", "LV2"] == 1
    else
        @test isempty(fit.cholesky_off)
    end
    println(tag, " ELBO, covariance, dispersion, power, score and SD differences ",
            (objective_error, covariance_error, dispersion_error, power_error, score_error, sd_error))
    return data, family, rL, values
end

function difference(f, x)
    step = 1e-5
    return map(eachindex(x)) do i
        e = zeros(length(x))
        e[i] = step
        (f(x + e) - f(x - e)) / (2step)
    end
end

function verify_retained(tag, data, family, L, values)
    specs, group, rank, _ = GL._wide_latent_terms(TWO, family)
    Y, _, keep, _ = GL._wide_va_response_data(family, specs, data, group, :unit)
    p, n = size(Y)
    nodes, weights = GL._gauss_hermite(7)
    β, dispersion = values("beta"), values("log_phi_tweedie")
    raw_power = values("logit_p_tweedie")
    params = isempty(raw_power) ? dispersion : hcat(dispersion, raw_power)
    function cell(a, y, μ, v)
        free_power = family.p === nothing
        logphi, power = free_power ? (a[1], GL._tweedie_rank_power(a[2])) : (a, family.p)
        value, dμ, dv, dphi, dp = GL._va_tweedie_cell(logphi, power, y, μ, v, nodes, weights; free_power)
        return value, dμ, dv, free_power ? (dphi, dp * GL._tweedie_rank_dpower(a[2])) : dphi
    end
    phi = hcat(reshape(values("m"), n, rank), reshape(values("log_L_diag"), n, rank), values("L_off"))
    site(G, x, i, b, loading, a, accum...) =
        GL._va_response_scale_site!(cell, G, x, view(Y, :, i), view(keep, :, i), b, loading, a, accum...)
    ref, _ = read_fixture(tag, "objective"; type = Float64)
    @test -sum(site(nothing, view(phi, i, :), i, β, L, params) for i in 1:n) ≈ ref[1, 2] atol=1e-8 rtol=0
    for i in (1, 12, 87, 139)
        x = phi[i, :] .+ [0.1, -0.15, 0.04, -0.05, 0.1]
        gradient = zeros(5)
        site(gradient, x, i, β, L, params)
        @test gradient ≈ difference(z -> site(nothing, z, i, β, L, params), x) atol=2e-7
    end
    rr = GL.rr_theta_len(p, rank)
    θ = vcat(β, GL.pack_lambda(L), vec(params)) .+ 0.02
    unpack(z) = (view(z, 1:p), GL.unpack_lambda(view(z, (p+1):(p+rr)), p, rank),
                 reshape(view(z, (p+rr+1):length(z)), size(params)))
    b, loading, a = unpack(θ)
    gβ, gΛ, gshape = zeros(p), zeros(p, rank), zeros(size(params))
    for i in 1:n
        site(nothing, view(phi, i, :), i, b, loading, a, gβ, gΛ, gshape)
    end
    value(z) = sum(site(nothing, view(phi, i, :), i, unpack(z)...) for i in 1:n)
    @test vcat(gβ, GL.pack_lambda(gΛ), vec(gshape)) ≈ difference(value, θ) atol=2e-5
end

@testset "Wide Tweedie variational fitting" begin
    @test tweedie().link === :log && tweedie().p === nothing
    @test tweedie(p = 1.55) === tweedie("log", 1.55) === tweedie(GL.LogLink(); p = 1.55)
    @test tweedie("identity") === tweedie(GL.IdentityLink())
    for link in ("log", "identity", "logit", "probit", "cloglog", "cauchit", "sqrt", "1/mu^2", "inverse")
        @test tweedie(link).link === Symbol(link)
    end
    @test_throws ArgumentError tweedie("not-a-link")
    for power in (true, 1, 2, Inf, NaN, missing, [1.55])
        @test_throws ArgumentError tweedie(p = power)
    end
    verify_fit("one-complete", ONE, nothing, 875; retain = false)
    verify_fit("one-estimated", ONE, nothing, 873)
    verify_fit("one-fixed", ONE, 1.55, 873)
    for (tag, power) in (("two-estimated", nothing), ("two-fixed", 1.55))
        verify_retained(tag, verify_fit(tag, TWO, power, 1391)...)
    end
    masked = read_wide("one-estimated")
    @test_throws ArgumentError gllvm(ONE, masked; unit = :unit, family = tweedie())
    @test_throws ArgumentError gllvm(ONE, masked; unit = :unit, family = tweedie(), integration = :va)
    @test_throws ArgumentError gllvm(ONE, masked; unit = :unit, family = tweedie("identity"),
                                     integration = :va, missing = INCLUDE)
    invalid = merge(masked, (r1 = [-0.5; masked.r1[2:end]],))
    @test_throws ArgumentError gllvm(ONE, invalid; unit = :unit, family = tweedie(),
                                     integration = :va, missing = INCLUDE)
    three = :(responses(r1, r2, r3, r4, r5) ~ 1 + latent(1 | unit, d = 3, unique = false))
    @test_throws ArgumentError gllvm(three, masked; unit = :unit, family = tweedie(),
                                     integration = :va, missing = INCLUDE)
end
