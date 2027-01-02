using Test, GLLVModels, LinearAlgebra, ForwardDiff, TOML

@testset "Gaussian ML profile used in the exact REML comparison" begin
    G = GLLVModels
    p, n = 3, 8
    X = ones(p, n, 2)
    X[:, :, 2] = [-1.0, 0.5, 1.0] * ((1:n) .- 4.5)'
    centered = [(mod(7t + 11s + 3t*s, 19) - 9) / 16 for t in 1:p, s in 1:n]
    shift = [2.0^27, -2.0^25]
    Y = centered + reshape(reshape(X, :, 2) * shift, p, n)
    between = reshape([0.75, -0.5, 0.25], p, 1)
    within = reshape([0.5, 0.25, -0.125], p, 1)
    theta = vcat(fill(log(0.5), p), fill(log(0.25), p), vec(between), vec(within))
    spec = (p = p, q = 2, K_B = 1, K_W = 1, has_diag = true)

    # Base R 4.6.2, dense block covariance, chol/forwardsolve and lm.fit.
    # REML is evaluated at the ML residual SD, with its flat-prior correction.
    r_ml = -2.2240421195477111
    r_reml_at_ml = -6.9965995964078536
    r_sigma = 0.20549614690204651
    r_beta = [-0.10805885529157662, 0.029622181094089772]

    @testset "profiled fixed effects and recovered scale" begin
        ordinary = G.profile_recover(theta, centered; spec, X)
        @test ordinary.logLik ≈ r_ml atol = 1e-12
        @test ordinary.σ_eps ≈ r_sigma atol = 1e-13
        @test ordinary.β ≈ r_beta atol = 1e-13
        @test G.gaussian_reml_loglik(centered, X, ordinary.Λ_B, ordinary.σ_eps;
            Λ_W = ordinary.Λ_W, σ²_B = ordinary.σ²_B, σ²_W = ordinary.σ²_W) ≈
            r_reml_at_ml atol = 1e-12

        shifted = G.profile_recover(theta, Y; spec, X)
        @test shifted.logLik ≈ r_ml atol = 2e-6
        @test shifted.σ_eps ≈ r_sigma atol = 2e-8
        @test shifted.β - shift ≈ r_beta atol = 2e-7
        @test G.gaussian_profile_nll(theta, Y; spec, X) ≈ -shifted.logLik atol = 1e-12

        # At the GLS solution the profile score is the score with beta held fixed.
        profiled(data, θ) = G.gaussian_profile_nll(θ, data; spec, X)
        fixed(θ) = G.gaussian_profile_nll(vcat(r_beta, θ), centered; spec, X, profile_beta = false)
        score = ForwardDiff.gradient(fixed, theta)
        @test ForwardDiff.gradient(θ -> profiled(centered, θ), theta) ≈ score atol = 1e-10
        @test ForwardDiff.gradient(θ -> profiled(Y, θ), theta) ≈ score atol = 2e-6
    end

    @testset "fixed coefficients with cached sufficient statistics" begin
        ordinary_theta = vcat(r_beta, theta)
        shifted_theta = vcat(shift .+ r_beta, theta)
        ordinary = G.gaussian_profile_nll(ordinary_theta, centered; spec, X, profile_beta = false)
        @test ordinary ≈ -r_ml atol = 1e-12

        for (params, data) in ((ordinary_theta, centered), (shifted_theta, Y))
            suff = G._gaussian_suff(data, X, spec.q)
            cached(params) = G.gaussian_profile_nll(params, data; spec, X, profile_beta = false, suff)
            direct(params) = G.gaussian_profile_nll(params, data; spec, X, profile_beta = false)
            @test cached(params) ≈ direct(params) atol = 1e-11
            @test ForwardDiff.gradient(cached, params) ≈ ForwardDiff.gradient(direct, params) atol = 1e-10
        end
    end

    @testset "cached zero-mean profile aligned with a large loading" begin
        spec_zero = (p = p, q = 0, K_B = 1, K_W = 0, has_diag = false)
        data = centered .+ 2.0^20
        params = fill(2.0^26, p)
        suff = G._gaussian_suff(data, nothing, 0)
        direct(θ) = G.gaussian_profile_nll(θ, data; spec = spec_zero)
        cached(θ) = G.gaussian_profile_nll(θ, data; spec = spec_zero, suff)
        @test cached(params) ≈ direct(params) atol = 1e-11
        @test ForwardDiff.gradient(cached, params) ≈ ForwardDiff.gradient(direct, params) atol = 1e-10
    end
end

@testset "Gaussian profile with a rank-deficient X" begin
    G = GLLVModels
    p, n = 3, 20
    y = [(mod(7t + 11s + 3t*s, 19) - 9) / 16 + t / 4 for t in 1:p, s in 1:n]
    X = zeros(p, n, p)
    for t in 1:p
        X[t, :, t] .= 1.0
    end
    spec = (p = p, q = p, K_B = 1, K_W = 0, has_diag = false)
    theta = [0.75, -0.5, 0.25]
    full = G.profile_recover(theta, y; spec, X)
    nll(Xd, θ) = G.gaussian_profile_nll(θ, y; spec = merge(spec, (q = size(Xd, 3),)), X = Xd)
    deficient = (
        global_intercept = cat(X, ones(p, n); dims = 3),
        global_intercept_first = cat(ones(p, n), X; dims = 3),
        duplicated = cat(X, X[:, :, 1]; dims = 3),
        zero_column = cat(X, zeros(p, n); dims = 3),
    )
    for (name, Xd) in pairs(deficient)
        @testset "$name" begin
            rec = G.profile_recover(theta, y; spec = merge(spec, (q = size(Xd, 3),)), X = Xd)
            @test rec.logLik ≈ full.logLik atol = 1e-10
            @test rec.σ_eps ≈ full.σ_eps atol = 1e-12
            @test norm(rec.β) < 10
            @test reshape(Xd, p * n, :) * rec.β ≈ reshape(X, p * n, :) * full.β atol = 1e-10
            @test nll(Xd, theta) ≈ -full.logLik atol = 1e-10
            @test ForwardDiff.gradient(θ -> nll(Xd, θ), theta) ≈
                ForwardDiff.gradient(θ -> nll(X, θ), theta) atol = 1e-9
            @test ForwardDiff.hessian(θ -> nll(Xd, θ), theta) ≈
                ForwardDiff.hessian(θ -> nll(X, θ), theta) atol = 1e-8
        end
    end
end

@testset "Gaussian profile at the pinned gllvmTMB ML and REML fits" begin
    G = GLLVModels
    fixtures = joinpath(@__DIR__, "..", "fixtures")
    twin = TOML.parsefile(joinpath(fixtures, "gllvm_tmb_wide_followup.toml"))
    @test twin["gllvmtmb_commit"] == "79f276a56ed3c2c48fadc38c96e6e0feb514a668"
    reference = twin["gaussian_reml"]
    p, K = length(reference["trait_names"]), reference["d"]
    rows = readlines(joinpath(fixtures, reference["data_file"]))
    Y = reshape([parse(Float64, last(split(row, ','))) for row in rows[2:end]], p, :)
    X = zeros(p, size(Y, 2), p)
    for t in 1:p
        X[t, :, t] .= 1.0
    end
    spec = (p = p, q = p, K_B = K, K_W = 0, has_diag = false)

    sigma_ml = reference["ml_twin_sigma_eps"]
    L_ml = permutedims(reshape(reference["ml_twin_Lambda"], K, p)) ./ sigma_ml
    ml = G.profile_recover(G.pack_lambda(L_ml), Y; X, spec)
    @test ml.logLik ≈ reference["ml_twin_loglik"] atol = 1e-8 rtol = 0
    @test ml.σ_eps ≈ sigma_ml atol = 1e-7 rtol = 0
    @test ml.β ≈ reference["ml_twin_beta"] atol = 2e-6 rtol = 0

    sigma_reml = reference["sigma_eps"]
    L_reml = permutedims(reshape(reference["Lambda"], K, p)) ./ sigma_reml
    profiled_at_reml = G.profile_recover(G.pack_lambda(L_reml), Y; X, spec)
    # At fixed loading-to-residual ratios, ML divides the residual quadratic
    # by np, and REML divides it by np - q. Evaluate the R criterion at that SD.
    N = length(Y)
    sigma_recovered = profiled_at_reml.σ_eps * sqrt(N / (N - spec.q))
    @test sigma_recovered ≈ sigma_reml atol = 1e-7 rtol = 0
    @test G.gaussian_reml_loglik(Y, X, sigma_recovered .* L_reml, sigma_recovered) ≈
        reference["loglik"] atol = 1e-8 rtol = 0
end
