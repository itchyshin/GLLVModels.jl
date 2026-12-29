using GLLVModels, DelimitedFiles, LinearAlgebra, ForwardDiff, Test
using Distributions: Gamma

const GL = GLLVModels
const OUT = only(ARGS)
const ONE = :(responses(r1, r2, r3, r4, r5) ~ 1 + latent(1 | unit, d = 1, unique = false))
const TWO = :(responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = false))
const OPTIONS = (; unit = :unit, family = Gamma(), integration = :va)
read_fixture(tag, key; type = Any) =
    readdlm(joinpath(OUT, "va-gamma-fit-$tag-$key.csv"), ',', type; header = true)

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
    shape_error = maximum(abs, exp.(fit.fit.logshape) - exp.(values("log_phi_gamma")))
    score_error = maximum(abs, M * Diagonal(orientation) - rM)
    sd_error = maximum(abs, Matrix(post.se) - rSD)

    @test s.header.family == "Gamma"
    @test s.header.link == "log"
    @test s.header.eval_method == "gh" && s.header.objective_type == "ELBO_GH"
    @test s.header.q == q && s.header.p == p
    @test s.header.converged && !s.header.calibrated
    @test nobs(fit) == reference[1, 1]
    @test s.header.measured == measured
    @test objective_error < 1e-6
    @test max(covariance_error, shape_error, score_error, sd_error) < 2e-4
    @test maximum(abs, M * L' - rM * rL') < 2e-4
    @test maximum(abs, fit.fit.β - values("beta")) < 1e-4
    @test length(fit.fit.logshape) == p
    @test maximum(exp.(fit.fit.logshape)) - minimum(exp.(fit.fit.logshape)) > 2
    @test s.estimates.parameter == params[:, 1]
    @test s.estimates.estimate[s.estimates.parameter .== "log_phi_gamma"] == fit.fit.logshape
    @test maximum(abs, vec(fit.cholesky_logdiag) - values("log_L_diag")) < 1e-4
    @test ord.row_id == rscores[:, 1]
    @test ord.loadings.rownames == rloadings[:, 1]
    @test post.scores.rownames == post.se.rownames == data.unit
    @test !post.calibrated
    @test post.scores == ord.scores == extract_latent_scores(fit)
    @test getLoadings(fit) == ord.loadings
    @test occursin("exact Gamma expectation", sprint(show, MIME"text/plain"(), fit))
    @test_throws ArgumentError loglikelihood(fit)
    @test_throws ArgumentError predict(fit)
    @test_throws ArgumentError weights(fit)
    @test_throws ArgumentError sigma(fit)
    if q == 2
        @test maximum(abs, fit.cholesky_off .* prod(orientation) - values("L_off")) < 1e-4
        @test post.scores["u141", "LV1"] == post.scores["u141", "LV2"] == 0
        @test post.se["u141", "LV1"] == post.se["u141", "LV2"] == 1
    else
        @test isempty(fit.cholesky_off)
    end
    println(tag, " ELBO, covariance, shape, score, and SD differences ",
            (objective_error, covariance_error, shape_error, score_error, sd_error))
    return data, rL, values
end

@testset "Gamma variational fitting with per-response shape" begin
    complete, _, _ = verify_fit("one", ONE, 700)
    verify_fit("masked", ONE, 698; retained = true)
    data, rL, values = verify_fit("two", TWO, 1181; retained = true)
    @test_throws ArgumentError gllvm(ONE, read_wide("masked"); OPTIONS...)
    @test_throws ArgumentError gllvm(ONE, complete; OPTIONS..., disp_group = nothing)
    @test_throws ArgumentError gllvm(ONE, merge(complete, (; r1 = zeros(length(complete.unit)))); OPTIONS...)
    three = :(responses(r1, r2, r3, r4, r5) ~ 1 + latent(1 | unit, d = 3, unique = false))
    @test_throws ArgumentError gllvm(three, complete; OPTIONS...)
    native = gllvm(ONE, complete; family = Gamma(), unit = :unit)
    @test native isa GammaFit
    @test isfinite(loglikelihood(native))

    @testset "Gamma objective and derivatives at retained coordinates" begin
        specs, group, _, _ = GL._wide_latent_terms(TWO, Gamma())
        Y, _, keep, _ = GL._wide_va_response_data(Gamma(), specs, data, group, :unit)
        logY = log.(ifelse.(keep, Y, 1.0))
        p, n = size(Y)
        β, shape = values("beta"), values("log_phi_gamma")
        phi = hcat(reshape(values("m"), n, 2), reshape(values("log_L_diag"), n, 2), values("L_off"))
        site(G, x, i, b, L, a, accum...) =
            GL._va_response_scale_site!(GL._va_gamma_cell, G, x, view(logY, :, i), view(keep, :, i), b, L, a, accum...)
        ref, _ = read_fixture("two", "objective"; type = Float64)
        @test -sum(site(nothing, view(phi, i, :), i, β, rL, shape) for i in 1:n) ≈ ref[1, 2] atol=1e-8 rtol=0
        for i in (1, 19, 120, 141)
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
        for a in (2.3, 1001.0, 1e10)
            x = [log(a), 0.3, 0.1]
            val, dμ, dv, da = GL._va_gamma_cell(x[1], 0.2, x[2], x[3])
            @test isfinite(val)
            formula(z) = first(GL._va_gamma_cell(z[1], 0.2, z[2], z[3]))
            @test [da, dμ, dv] ≈ ForwardDiff.gradient(formula, x) rtol=1e-10 atol=1e-9
        end
    end
end
