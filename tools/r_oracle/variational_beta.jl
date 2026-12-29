using GLLVModels, DelimitedFiles, LinearAlgebra, ForwardDiff, Test

const GL = GLLVModels
const OUT = only(ARGS)
const ONE = :(responses(r1, r2, r3, r4, r5) ~ 1 + latent(1 | unit, d = 1, unique = false))
const TWO = :(responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = false))
const OPTIONS = (; unit = :unit, family = GL.Beta(), integration = :va)
read_fixture(tag, key; type = Any) =
    readdlm(joinpath(OUT, "va-beta-fit-$tag-$key.csv"), ',', type; header = true)

function read_wide(tag)
    raw, header = read_fixture(tag, "data")
    names = Tuple(Symbol.(vec(header)))
    columns = ([v == "missing" ? missing : Float64(v) for v in raw[:, j]] for j in 2:size(raw, 2))
    return NamedTuple{names}((String.(raw[:, 1]), columns...))
end

function verify_fit(tag, formula, measured; retained = false)
    data = read_wide(tag)
    policy = retained ? miss_control(response = "include") : miss_control()
    fit = gllvm(formula, data; OPTIONS..., missing = policy)
    reference, _ = read_fixture(tag, "objective"; type = Float64)
    params, _ = read_fixture(tag, "parameters")
    rscores, _ = read_fixture(tag, "scores")
    rloadings, _ = read_fixture(tag, "loadings")
    values(name) = Float64.(params[params[:, 1] .== name, 2])
    ord = extract_ordination(fit; format = :r_matrix)
    post = getLV(fit; se = true)
    s = summary(fit; format = :table)
    L, M = Matrix(ord.loadings), Matrix(ord.scores)
    p, q = size(L)
    rL = Float64.(rloadings[:, 2:end])
    rM = Float64.(rscores[:, 2:(q+1)])
    rSD = Float64.(rscores[:, (q+2):end])
    orientation = sign.(vec(sum(L .* rL; dims = 1)))
    objective_error = abs(fit.elbo - reference[1, 2])
    covariance_error = maximum(abs, L * L' - rL * rL')
    precision_error = maximum(abs, exp.(fit.fit.logshape) - exp.(values("log_phi_beta")))
    score_error = maximum(abs, M * Diagonal(orientation) - rM)
    sd_error = maximum(abs, Matrix(post.se) - rSD)

    @test s.header.family == "Beta"
    @test s.header.link == "logit"
    @test s.header.eval_method == "gh" && s.header.objective_type == "ELBO_GH"
    @test s.header.q == q && s.header.p == p
    @test s.header.converged && !s.header.calibrated
    @test nobs(fit) == reference[1, 1]
    @test s.header.measured == measured
    @test objective_error < 1e-6
    @test max(covariance_error, precision_error, score_error, sd_error) < 5e-4
    @test maximum(abs, M * L' - rM * rL') < 5e-4
    @test maximum(abs, fit.fit.β - values("beta")) < 1e-4
    @test length(fit.fit.logshape) == p
    @test maximum(exp.(fit.fit.logshape)) - minimum(exp.(fit.fit.logshape)) > 2
    @test s.estimates.parameter == params[:, 1]
    @test s.estimates.estimate[s.estimates.parameter .== "log_phi_beta"] == fit.fit.logshape
    @test maximum(abs, vec(fit.cholesky_logdiag) - values("log_L_diag")) < 1e-4
    @test ord.row_id == rscores[:, 1]
    @test ord.loadings.rownames == rloadings[:, 1]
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
    println(tag, " ELBO, covariance, precision, score, and SD differences ",
            (objective_error, covariance_error, precision_error, score_error, sd_error))
    return data, rL, values
end

@testset "Beta variational fitting with per-response precision" begin
    @test GL.Beta() isa GL.Distributions.Beta
    @test GL._va_family_link(GL.Beta()) == ("Beta", "logit")
    complete, _, _ = verify_fit("one", ONE, 850)
    verify_fit("masked", ONE, 848; retained = true)
    data, rL, params_for = verify_fit("two", TWO, 1321; retained = true)
    @test_throws ArgumentError gllvm(ONE, read_wide("masked"); OPTIONS...)
    @test_throws ArgumentError gllvm(ONE, complete; OPTIONS..., disp_group = nothing)
    for invalid in (0, 1)
        bad = copy(complete.r1) .* 1.0
        bad[1] = invalid
        @test_throws ArgumentError gllvm(ONE, merge(complete, (; r1 = bad)); OPTIONS...)
    end
    three = :(responses(r1, r2, r3, r4, r5) ~ 1 + latent(1 | unit, d = 3, unique = false))
    @test_throws ArgumentError gllvm(three, complete; OPTIONS...)
    Y = permutedims(hcat(values(Base.structdiff(complete, (; unit = nothing)))...))
    native = GL.fit_beta_gllvm_va(Y; K = 1)
    @test native isa GL.BetaFit && native.φ isa Float64
    @test isfinite(native.loglik) && native.φ > 0

    @testset "Beta objective and derivatives at retained coordinates" begin
        specs, group, _, _ = GL._wide_latent_terms(TWO, GL.Beta())
        Y, _, keep, _ = GL._wide_va_response_data(GL.Beta(), specs, data, group, :unit)
        nodes, weights = GL._gauss_hermite(7)
        cell(a, y, μ, v) = GL._va_beta_cell(a, y, μ, v, nodes, weights)
        p, n = size(Y)
        β, shape = params_for("beta"), params_for("log_phi_beta")
        phi = hcat(reshape(params_for("m"), n, 2), reshape(params_for("log_L_diag"), n, 2), params_for("L_off"))
        site(G, x, i, b, L, a, accum...) =
            GL._va_response_scale_site!(cell, G, x, view(Y, :, i), view(keep, :, i), b, L, a, accum...)
        ref, _ = read_fixture("two", "objective"; type = Float64)
        @test -sum(site(nothing, view(phi, i, :), i, β, rL, shape) for i in 1:n) ≈ ref[1, 2] atol=1e-8 rtol=0
        for i in (1, 12, 55, 139)
            x = phi[i, :] .+ [0.1, -0.15, 0.04, -0.05, 0.1]
            gradient = zeros(5)
            site(gradient, x, i, β, rL, shape)
            @test gradient ≈ ForwardDiff.gradient(z -> site(nothing, z, i, β, rL, shape), x) atol=1e-10
        end
        rr = GL.rr_theta_len(p, 2)
        θ = vcat(β, GL.pack_lambda(rL), shape) .+ 0.02
        unpack(z) = (view(z, 1:p), GL.unpack_lambda(view(z, (p+1):(p+rr)), p, 2), view(z, (p+rr+1):length(z)))
        b, L, a = unpack(θ)
        gβ, gΛ, gshape = zeros(p), zeros(p, 2), zeros(p)
        for i in 1:n
            site(nothing, view(phi, i, :), i, b, L, a, gβ, gΛ, gshape)
        end
        component(z) = sum(site(nothing, view(phi, i, :), i, unpack(z)...) for i in 1:n)
        @test vcat(gβ, GL.pack_lambda(gΛ), gshape) ≈ ForwardDiff.gradient(component, θ) atol=1e-9
    end
end

include("../../test/variational_beta_cell_checks.jl")
