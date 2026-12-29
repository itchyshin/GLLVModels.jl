using GLLVModels, DelimitedFiles, ForwardDiff, LinearAlgebra, Test
using Distributions: Binomial

const GL = GLLVModels
const OUT = only(ARGS)
read_fixture(tag, key; type = Any) =
    readdlm(joinpath(OUT, "va-rank-two-public-$tag-$key.csv"), ',', type; header = true)
const OPTIONS = (; unit = :unit, family = Binomial(), integration = :va)
const BINARY = :(responses(r1, r2, r3, r4, r5, r6) ~ 1 + latent(1 | unit, d = 2, unique = false))
const GROUPED = :(responses(r1 = cbind(s1, f1), r2 = cbind(s2, f2), r3 = cbind(s3, f3),
                            r4 = cbind(s4, f4), r5 = cbind(s5, f5), r6 = cbind(s6, f6),
                            r7 = cbind(s7, f7), r8 = cbind(s8, f8)) ~
                 1 + latent(1 | unit, d = 2, unique = false))
function data_table(tag)
    raw, labels = read_fixture(tag, "data")
    fields = Tuple(Symbol.(vec(labels)))
    columns = ([v == "missing" ? missing : Int(v) for v in raw[:, j]] for j in 2:size(raw, 2))
    return NamedTuple{fields}((String.(raw[:, 1]), columns...))
end

function check_fit(tag, formula, measured; kwargs...)
    data = data_table(tag)
    fit = gllvm(formula, data; OPTIONS..., kwargs...)
    ref_obj, _ = read_fixture(tag, "objective"; type = Float64)
    ref_scores, _ = read_fixture(tag, "scores")
    ref_loadings, _ = read_fixture(tag, "loadings")
    params, _ = read_fixture(tag, "parameters")
    rloadings = Float64.(ref_loadings[:, 2:3])
    rmeans = Float64.(ref_scores[:, 2:3])
    rsd = Float64.(ref_scores[:, 4:5])
    rvalues(key) = Float64.(params[params[:, 1] .== key, 2])

    ord = extract_ordination(fit; format = :r_matrix)
    summary_table = summary(fit; format = :table)
    scores = getLV(fit; se = true)
    L = Matrix(ord.loadings)
    M = Matrix(ord.scores)
    signs = sign.(vec(sum(L .* rloadings; dims = 1)))
    aligned_loadings = L * Diagonal(signs)
    aligned_means = M * Diagonal(signs)
    off = fit.cholesky_off .* prod(signs)
    covariance = L * L'
    reference_covariance = rloadings * rloadings'
    cov_error = maximum(abs, covariance - reference_covariance)
    objective_error = abs(fit.elbo - ref_obj[1, 2])

    @test all(x -> abs(x) == 1, signs)
    @test summary_table.header.converged
    @test summary_table.header.q == 2
    @test summary_table.header.measured == measured
    @test nobs(fit) == ref_obj[1, 1]
    @test fit.gh_nodes == 7
    @test objective_error < 1e-7
    @test cov_error < 1e-4
    @test maximum(abs, aligned_loadings - rloadings) < 1e-4
    @test maximum(abs, aligned_means - rmeans) < 1e-4
    @test maximum(abs, Matrix(scores.se) - rsd) < 1e-4
    @test maximum(abs, M * L' - rmeans * rloadings') < 2e-4
    @test summary_table.estimates.parameter == params[:, 1]
    @test maximum(abs, fit.fit.β - rvalues("beta")) < 1e-4
    @test maximum(abs, vec(fit.cholesky_logdiag) - rvalues("log_L_diag")) < 1e-4
    @test maximum(abs, off - rvalues("L_off")) < 1e-4
    @test maximum(abs, off) > 0.01
    @test ord.row_id == ref_scores[:, 1]
    @test ord.loadings.rownames == ref_loadings[:, 1]
    @test scores.scores.rownames == scores.se.rownames == data.unit
    @test ord.scores.colnames == ord.loadings.colnames == ("LV1", "LV2")
    @test !scores.calibrated
    @test getLoadings(fit; format = :r_matrix) == ord.loadings
    @test extract_loadings(fit) == ord.loadings
    @test extract_latent_scores(fit) == ord.scores
    @test extract_ordination(fit; level = "unit_obs") === nothing
    @test occursin("latent factors = 2", sprint(show, MIME"text/plain"(), fit))
    @test_throws ArgumentError getLoadings(fit; rotate = "varimax")
    @test_throws ArgumentError getLoadings(fit; rotate = "promax")
    @test_throws ArgumentError loglikelihood(fit)
    @test_throws ArgumentError predict(fit)
    println(tag, " ELBO difference ", objective_error, ", implied covariance difference ",
            cov_error, ", site score and SD differences ",
            (maximum(abs, aligned_means - rmeans), maximum(abs, Matrix(scores.se) - rsd)))
    return data, fit, rloadings, rvalues
end

@testset "Public rank-two Binomial variational fits" begin
    binary_data, _, _, _ = check_fit("binary", BINARY, 720)
    rank_three = :(responses(r1, r2, r3, r4, r5, r6) ~ 1 + latent(1 | unit, d = 3, unique = false))
    error = try
        gllvm(rank_three, binary_data; OPTIONS...)
    catch e
        e
    end
    @test error isa ArgumentError
    @test occursin("at most two", sprint(showerror, error))

    data, _, rloadings, rvalues = check_fit("grouped", GROUPED, 1277;
                                          missing = miss_control(response = "include"))
    specs, group, _, _ = GL._wide_latent_terms(GROUPED, Binomial())
    Y, N, mask, _ = GL._wide_binomial_data(specs, data, group, :unit)
    β = rvalues("beta")
    n = length(data.unit)
    phi = hcat(reshape(rvalues("m"), n, 2), reshape(rvalues("log_L_diag"), n, 2), rvalues("L_off"))
    nodes, weights = GL._gauss_hermite(7)
    @testset "Fitted objective and derivatives" begin
        total = -sum(GL._va_rank_two_site!(nothing, view(phi, i, :), view(Y, :, i), view(N, :, i),
                                          view(mask, :, i), β, rloadings, nodes, weights) for i in 1:n)
        reference, _ = read_fixture("grouped", "objective"; type = Float64)
        @test abs(total - reference[1, 2]) < 1e-8
        for i in (1, 9, 15, 160)
            x = phi[i, :] .+ [0.1, -0.15, 0.04, -0.05, 0.1]
            inputs = (view(Y, :, i), view(N, :, i), view(mask, :, i), β, rloadings, nodes, weights)
            gradient = zeros(5)
            GL._va_rank_two_site!(gradient, x, inputs...)
            @test gradient ≈ ForwardDiff.gradient(z -> GL._va_rank_two_site!(nothing, z, inputs...), x) atol=1e-10
        end
        p = length(β)
        θ = vcat(β, GL.pack_lambda(rloadings)) .+ 0.02
        unpack(x) = (view(x, 1:p), GL.unpack_lambda(view(x, (p + 1):length(x)), p, 2))
        first_beta, first_loadings = unpack(θ)
        gβ, gΛ = zeros(p), zeros(p, 2)
        for i in 1:n
            GL._va_rank_two_site!(nothing, view(phi, i, :), view(Y, :, i), view(N, :, i),
                                  view(mask, :, i), first_beta, first_loadings, nodes, weights, gβ, gΛ)
        end
        function objective(x)
            beta, loadings = unpack(x)
            return sum(GL._va_rank_two_site!(nothing, view(phi, i, :), view(Y, :, i), view(N, :, i),
                                             view(mask, :, i), beta, loadings, nodes, weights) for i in 1:n)
        end
        @test vcat(gβ, GL.pack_lambda(gΛ)) ≈ ForwardDiff.gradient(objective, θ) atol=1e-9
        for (μ, v) in ((0.0, 0.0), (-0.4, 8e-7), (-0.4, 2e-6), (-0.4, 1.0))
            inputs = [μ, v]
            expectation, dμ, dv = GL._va_rank_two_softplus(inputs..., nodes, weights)
            @test isfinite(expectation)
            @test [dμ, dv] ≈ ForwardDiff.gradient(x -> first(GL._va_rank_two_softplus(x..., nodes, weights)), inputs) atol=1e-10
        end
        for μ in (-1e3, 1e3)
            value, dμ, dv = GL._va_rank_two_softplus(μ, 1.0, nodes, weights)
            @test isfinite(value) && isfinite(dμ) && isfinite(dv)
        end
    end
end
