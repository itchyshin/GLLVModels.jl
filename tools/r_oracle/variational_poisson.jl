using GLLVModels, DelimitedFiles, ForwardDiff, LinearAlgebra, Test
using Distributions: Poisson

const GL = GLLVModels
const OUT = only(ARGS)
read_table(tag, key; type = Any) =
    readdlm(joinpath(OUT, "va-poisson-fit-$tag-$key.csv"), ',', type; header = true)
const FORMULA = :(responses(r1, r2, r3, r4, r5) ~ 1 + latent(1 | unit, d = 1, unique = false))
const TWO = :(responses(r1, r2, r3, r4, r5, r6, r7) ~ 1 + latent(1 | unit, d = 2, unique = false))
const OPTIONS = (; unit = :unit, family = Poisson(), integration = :va)

function wide_data(tag)
    raw, labels = read_table(tag, "data")
    keys = Tuple(Symbol.(vec(labels)))
    responses = ([v == "missing" ? missing : Int(v) for v in raw[:, j]] for j in 2:size(raw, 2))
    return NamedTuple{keys}((String.(raw[:, 1]), responses...))
end

function check_fit(tag, formula; measured, retained = false)
    data = wide_data(tag)
    policy = retained ? miss_control(response = "include") : miss_control()
    result = gllvm(formula, data; OPTIONS..., missing = policy)
    ref_obj, _ = read_table(tag, "objective"; type = Float64)
    ref_scores, _ = read_table(tag, "scores")
    ref_params, _ = read_table(tag, "parameters")
    ref_loadings, _ = read_table(tag, "loadings")
    names = ref_params[:, 1]
    values(key) = Float64.(ref_params[names .== key, 2])
    ord = extract_ordination(result; format = :r_matrix)
    post = getLV(result; se = true)
    q = size(ord.loadings, 2)
    rΛ = Float64.(ref_loadings[:, 2:end])
    rmeans = Float64.(ref_scores[:, 2:(q + 1)])
    rsd = Float64.(ref_scores[:, (q + 2):end])
    L = Matrix(ord.loadings)
    directions = sign.(vec(sum(L .* rΛ; dims = 1)))
    M = Matrix(ord.scores)
    objective_error = abs(result.elbo - ref_obj[1, 2])
    covariance_error = maximum(abs, L * L' - rΛ * rΛ')
    score_error = maximum(abs, M * Diagonal(directions) - rmeans)
    sd_error = maximum(abs, Matrix(post.se) - rsd)
    header = summary(result; format = :table).header

    @test header.family == "poisson"
    @test header.link == "log"
    @test header.q == q
    @test header.eval_method == "gh" && header.objective_type == "ELBO_GH"
    @test header.measured == measured
    @test header.converged && !header.calibrated
    @test !post.calibrated
    @test nobs(result) == ref_obj[1, 1]
    @test objective_error < 1e-7
    @test covariance_error < 1e-4
    @test score_error < 1e-4
    @test sd_error < 1e-4
    @test ord.row_id == ref_scores[:, 1]
    @test ord.loadings.rownames == ref_loadings[:, 1]
    @test post.scores.rownames == post.se.rownames == data.unit
    @test post.scores == ord.scores
    @test extract_latent_scores(result) == ord.scores
    @test getLoadings(result) == ord.loadings
    @test extract_latent_scores(result; level = "unit_obs") === nothing
    tbl = summary(result; format = :table).estimates
    @test tbl.parameter == names
    @test maximum(abs, result.fit.β - values("beta")) < 1e-4
    @test maximum(abs, result.cholesky_logdiag[:] - values("log_L_diag")) < 1e-4
    @test occursin("Poisson variational", summary(result))
    @test occursin("exact Poisson expectation", sprint(show, MIME"text/plain"(), result))
    @test_throws ArgumentError loglikelihood(result)
    @test_throws ArgumentError predict(result)
    @test_throws ArgumentError weights(result)
    if q == 2
        @test maximum(abs, result.cholesky_off * prod(directions) - values("L_off")) < 1e-4
        @test maximum(abs, result.cholesky_off) > 0.01
        @test iszero(post.scores["u129", "LV1"]) && iszero(post.scores["u129", "LV2"])
        @test post.se["u129", "LV1"] == post.se["u129", "LV2"] == 1
    end
    println(tag, " objective, response covariance, score and SD errors: ",
            (objective_error, covariance_error, score_error, sd_error))
    return result, data, rΛ, values
end

@testset "Public Poisson variational fits and post-fit accessors" begin
    basic, data, _, _ = check_fit("complete", FORMULA; measured = 650)
    check_fit("masked", FORMULA; measured = 648, retained = true)
    _, data_two, rΛ, rvalues = check_fit("two", TWO; measured = 1041, retained = true)
    n = length(data.unit)
    @test basic.elbo == gllvm(FORMULA, data; OPTIONS..., weights = ones(n)).elbo
    @test basic.elbo == gllvm(FORMULA, data; OPTIONS..., weights = fill(1 + 1e-9, n)).elbo
    @test_throws ArgumentError gllvm(FORMULA, data; OPTIONS..., weights = collect(range(1, 2; length = n)))
    @test_throws ArgumentError gllvm(FORMULA, data; OPTIONS..., weights = ones(n - 1))
    @test_throws ArgumentError gllvm(FORMULA, data; OPTIONS..., weights = fill(Inf, n))
    @test_throws ArgumentError gllvm(FORMULA, data; OPTIONS..., weights = fill(floatmax(Float64), n))
    @test_throws ArgumentError gllvm(FORMULA, data; OPTIONS..., offset = zeros(n))
    @test_throws ArgumentError gllvm(FORMULA, merge(data, (; r1 = fill(-1, n))); OPTIONS...)
    @test_throws ArgumentError gllvm(FORMULA, merge(data, (; r1 = data.r1 .+ 0.5)); OPTIONS...)
    @test_throws ArgumentError gllvm(FORMULA, wide_data("masked"); OPTIONS...)
    three = :(responses(r1, r2, r3, r4, r5) ~ 1 + latent(1 | unit, d = 3, unique = false))
    @test_throws ArgumentError gllvm(three, data; OPTIONS...)
    likelihood = gllvm(FORMULA, data; unit = :unit, family = Poisson())
    @test likelihood isa PoissonFit
    @test isfinite(loglikelihood(likelihood))

    @testset "Poisson rank-two objective and gradients" begin
        n = length(data_two.unit)
        specs, group, _, _ = GL._wide_latent_terms(TWO, Poisson())
        Y, N, keep, _ = GL._wide_va_response_data(Poisson(), specs, data_two, group, :unit)
        phi = hcat(reshape(rvalues("m"), n, 2), reshape(rvalues("log_L_diag"), n, 2), rvalues("L_off"))
        beta = rvalues("beta")
        nodes, gh_weights = GL._gauss_hermite(7)
        site(G, x, i) = GL._va_rank_two_site!(G, x, view(Y, :, i), N, view(keep, :, i),
                                             beta, rΛ, nodes, gh_weights; family = Poisson())
        ref, _ = read_table("two", "objective"; type = Float64)
        @test -sum(site(nothing, view(phi, i, :), i) for i in 1:n) ≈ ref[1, 2] atol=1e-8 rtol=0
        for i in (1, 16, 81, 129)
            x = phi[i, :] .+ [0.1, -0.15, 0.04, -0.05, 0.1]
            gradient = zeros(5)
            site(gradient, x, i)
            @test gradient ≈ ForwardDiff.gradient(z -> site(nothing, z, i), x) atol=1e-10
        end
    end
end
