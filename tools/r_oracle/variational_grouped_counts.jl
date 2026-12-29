using GLLVModels, DelimitedFiles, LinearAlgebra, Test, ForwardDiff

const GL = GLLVModels
const OUT = only(ARGS)
const BB_ONE = :(responses(r1 = cbind(s1, f1), r2 = cbind(s2, f2), r3 = cbind(s3, f3),
                           r4 = cbind(s4, t4 - s4), r5 = cbind(s5, f5)) ~ 1 + latent(1 | unit, d = 1, unique = false))
const BB_MIXED = :(responses(r1 = cbind(s1, f1), r2 = cbind(s2, f2), r3 = cbind(s3, f3),
                             r4 = cbind(s4, t4 - s4), binary) ~ 1 + latent(1 | unit, d = 1, unique = false))
const BB_TWO = :(responses(r1 = cbind(s1, f1), r2 = cbind(s2, f2), r3 = cbind(s3, f3),
                           r4 = cbind(s4, t4 - s4), r5 = cbind(s5, f5), r6 = cbind(s6, f6),
                           r7 = cbind(s7, f7)) ~ 1 + latent(1 | unit, d = 2, unique = false))
const TP_ONE = :(responses(r1, r2, r3, r4, r5) ~ 1 + latent(1 | unit, d = 1, unique = false))
const TP_TWO = :(responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = false))
const INCLUDE = miss_control(response = "include")
read_fixture(tag, key; type = Any) =
    readdlm(joinpath(OUT, "va-grouped-count-$tag-$key.csv"), ',', type; header = true)

function read_wide(tag)
    raw, header = read_fixture(tag, "data")
    names = Tuple(Symbol.(vec(header)))
    columns = ([v == "missing" ? missing : Int(v) for v in raw[:, j]] for j in 2:size(raw, 2))
    return NamedTuple{names}((String.(raw[:, 1]), columns...))
end

function verify_fit(tag, formula, family, measured; retain = true)
    data = read_wide(tag)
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
    grouped_trials = family isa GL.BetaBinom
    @test s.header.family == (grouped_trials ? "betabinomial" : "truncated_poisson")
    @test s.header.link == (grouped_trials ? "logit" : "log")
    @test s.header.eval_method == "gh" && s.header.objective_type == "ELBO_GH"
    @test s.header.q == q && s.header.p == p && s.header.converged && !s.header.calibrated
    @test nobs(fit) == reference[1, 1] && s.header.measured == measured
    @test objective_error < 1e-6
    @test max(covariance_error, score_error, sd_error) < 5e-4
    @test maximum(abs, M * L' - rM * rL') < 2e-4
    @test maximum(abs, fit.fit.β - values("beta")) < 1e-4
    @test s.estimates.parameter == params[:, 1]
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
    precision_error = 0.0
    if grouped_trials
        @test length(fit.fit.logshape) == p
        @test s.estimates.estimate[s.estimates.parameter .== "log_phi_betabinom"] == fit.fit.logshape
        precision_error = maximum(abs, exp.(fit.fit.logshape) - exp.(values("log_phi_betabinom")))
        @test precision_error < 5e-4
        if tag == "bb-mixed"
            @test fit.fit.logshape[end] ≈ 1 atol=2e-12 rtol=0
            @test last(values("log_phi_betabinom")) ≈ 1 atol=2e-12 rtol=0
        end
    else
        @test isempty(fit.fit.logshape)
        @test !any(occursin(r"phi|sigma", name) for name in s.estimates.parameter)
    end

    println(tag, " ELBO, covariance, precision, score, and SD differences ",
            (objective_error, covariance_error, precision_error, score_error, sd_error))
    return data, fit, rL, values
end

@testset "Grouped count variational fits at ranks one and two" begin
    bb, tp = betabinomial(), truncated_poisson()
    one, _, _, _ = verify_fit("bb-one", BB_ONE, bb, 847)
    verify_fit("bb-mixed", BB_MIXED, bb, 847)
    tb, fb, lb, pb = verify_fit("bb-two", BB_TWO, bb, 1320)
    complete, _, _, _ = verify_fit("tp-one", TP_ONE, tp, 850; retain = false)
    tt, ft, lt, pt = verify_fit("tp-two", TP_TWO, tp, 1321)
    @test_throws ArgumentError gllvm(BB_ONE, one; unit = :unit, family = bb, integration = :va)
    @test_throws ArgumentError gllvm(TP_TWO, tt; unit = :unit, family = tp, integration = :va)
    @test_throws ArgumentError gllvm(BB_ONE, one; unit = :unit, family = bb, integration = :va,
                                     missing = INCLUDE, disp_group = nothing)
    @test_throws ArgumentError gllvm(BB_ONE, merge(one, (; s4 = coalesce.(one.t4, 0) .+ 1));
                                     unit = :unit, family = bb, integration = :va, missing = INCLUDE)
    @test_throws ArgumentError gllvm(TP_ONE, merge(complete, (; r1 = zeros(Int, length(complete.unit))));
                                     unit = :unit, family = tp, integration = :va)
    rank_three = :(responses(r1 = cbind(s1, f1), r2 = cbind(s2, f2), r3 = cbind(s3, f3),
                             r4 = cbind(s4, t4 - s4), r5 = cbind(s5, f5)) ~ 1 + latent(1 | unit, d = 3, unique = false))
    @test_throws ArgumentError gllvm(rank_three, one; unit = :unit, family = bb,
                                     integration = :va, missing = INCLUDE)
    native = gllvm(TP_ONE, complete; unit = :unit, family = tp)
    @test native isa GL.TruncatedPoissonFit && isfinite(loglikelihood(native))

    nodes, weights = GL._gauss_hermite(7)
    for (table, fitted, rL, values, family, formula) in
        ((tb, fb, lb, pb, bb, BB_TWO), (tt, ft, lt, pt, tp, TP_TWO))
        specs, group, _, _ = GL._wide_latent_terms(formula, family)
        Y, N, keep, _ = GL._wide_va_response_data(family, specs, table, group, :unit)
        data = N === nothing ? Y : tuple.(Y, N)
        p, n = size(data)
        phi = hcat(reshape(values("m"), n, 2), reshape(values("log_L_diag"), n, 2), values("L_off"))
        shape = values("log_phi_betabinom")
        beta = values("beta")
        cell = N === nothing ?
            ((_, y, μ, v) -> GL._va_truncpois_cell(y, μ, v, nodes, weights)) :
            ((a, y, μ, v) -> GL._va_betabinomial_cell(a, y, μ, v, nodes, weights))
        site(G, x, i, b, L, a, accum...) =
            GL._va_response_scale_site!(cell, G, x, view(data, :, i), view(keep, :, i), b, L, a, accum...)
        tag = N === nothing ? "tp-two" : "bb-two"
        ref, _ = read_fixture(tag, "objective"; type = Float64)
        @test -sum(site(nothing, view(phi, i, :), i, beta, rL, shape) for i in 1:n) ≈ ref[1, 2] atol=1e-8 rtol=0
        for i in (1, 12, 78, 139)
            x = phi[i, :] .+ [0.1, -0.15, 0.04, -0.05, 0.1]
            derivative = zeros(5)
            site(derivative, x, i, beta, rL, shape)
            @test derivative ≈ ForwardDiff.gradient(z -> site(nothing, z, i, beta, rL, shape), x) atol=1e-10
        end
        rr = GL.rr_theta_len(p, 2)
        θ = vcat(beta, GL.pack_lambda(rL), shape) .+ 0.02
        unpack(z) = (view(z, 1:p), GL.unpack_lambda(view(z, (p+1):(p+rr)), p, 2), view(z, (p+rr+1):length(z)))
        b, L, a = unpack(θ)
        gβ, gΛ, gshape = zeros(p), zeros(p, 2), zeros(length(shape))
        for i in 1:n
            site(nothing, view(phi, i, :), i, b, L, a, gβ, gΛ, gshape)
        end
        component(z) = sum(site(nothing, view(phi, i, :), i, unpack(z)...) for i in 1:n)
        @test vcat(gβ, GL.pack_lambda(gΛ), gshape) ≈ ForwardDiff.gradient(component, θ) atol=1e-9
    end
end

include("../../test/variational_grouped_count_cells.jl")
