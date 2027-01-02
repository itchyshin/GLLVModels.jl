using Test
using LinearAlgebra
using ForwardDiff
using GLLVModels: gaussian_marginal_loglik, gaussian_reml_loglik
using TOML

# Dense integration in high precision preserves the small residual variance
# when forming the marginal covariance. The package uses the low-rank factor.
function _w68_dense_gaussian(y, X, covariance, beta = nothing)
    sites = size(y, 2)
    C = cholesky(Symmetric(kron(Matrix{BigFloat}(I, sites, sites), covariance)))
    response = BigFloat.(vec(y))
    design = reshape(BigFloat.(X), length(y), :)
    dof = length(y)
    adjustment = zero(BigFloat)
    if beta === nothing
        whitened = C.L \ design
        M = cholesky(Symmetric(whitened' * whitened))
        beta = M \ (whitened' * (C.L \ response))
        adjustment = logdet(M)
        dof -= length(beta)
    end
    residual = C.L \ (response - design * beta)
    return -(dof * log(2 * big(pi)) + logdet(C) + adjustment + sum(abs2, residual)) / 2
end

@testset "Exact Gaussian ML and REML at small residual SD" begin
    loading = reshape([1.0, 1.0, 0.0], :, 1)
    center = [0.25, -1.0, 2.0, -0.5, 1.5, 0.75]
    contrast = [-1.0, 0.5, 1.2, -0.1, 0.8, 0.2]
    slope = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
    noise = [0.2, -0.4, 0.7, -1.1, 0.9, -0.6]
    X = zeros(3, length(center), 1)
    X[3, :, 1] .= slope

    # Base R 4.6.2: evaluate independent normal densities along
    # (y1+y2)/sqrt(2), (y1-y2)/sqrt(2), and y3. For REML, fit y3 ~ 0 + slope
    # and integrate its one Gaussian coefficient under a flat prior.
    for (sd, r_ml, r_reml) in (
        (0.75, -51.1661404689734, -24.80651139254056),
        (1e-6, 111.0195415563688, 123.8513421472891),
        (1e-8, 166.2815837655324, 174.5082141704646),
        (1e-10, 221.5436254605966, 225.1650856795408),
    )
        @testset "residual SD = $sd" begin
            y = permutedims(hcat(center .+ sd .* contrast, center .- sd .* contrast,
                                 sd .* (1.75 .* slope .+ noise)))
            loading_big = BigFloat.(loading)
            covariance(s) = loading_big * loading_big' + BigFloat(s)^2 * I
            ml = gaussian_marginal_loglik(y, loading, sd)
            reml = gaussian_reml_loglik(y, X, loading, sd)
            @test ml ≈ r_ml atol = 1e-9 rtol = 0
            @test reml ≈ r_reml atol = 1e-9 rtol = 0
            @test ml ≈ _w68_dense_gaussian(y, X, covariance(sd), [0.0]) atol = 1e-9
            @test reml ≈ _w68_dense_gaussian(y, X, covariance(sd)) atol = 1e-9

            # Differentiate in log-SD units, holding the observed data fixed.
            log_sd = log(sd)
            step = big"1e-15"
            dense_reml(s) = _w68_dense_gaussian(y, X, covariance(exp(s)))
            gradient = (dense_reml(log_sd + step) - dense_reml(log_sd - step)) / (2 * step)
            @test ForwardDiff.derivative(s -> gaussian_reml_loglik(y, X, loading, exp(s)),
                                         log_sd) ≈ gradient atol = 1e-6
        end
    end
end

@testset "Exact Gaussian criterion at pinned gllvmTMB REML parameters" begin
    fixtures = joinpath(@__DIR__, "..", "fixtures")
    fixture = TOML.parsefile(joinpath(fixtures, "gllvm_tmb_wide_followup.toml"))
    @test fixture["gllvmtmb_commit"] == "79f276a56ed3c2c48fadc38c96e6e0feb514a668"
    ref = fixture["gaussian_reml"]
    p = length(ref["trait_names"])
    # Shared fixture is site-major with one response per trait at each site.
    data = readlines(joinpath(fixtures, ref["data_file"]))
    y = reshape([parse(Float64, last(split(row, ','))) for row in data[2:end]], p, :)
    X = zeros(p, size(y, 2), p)
    for t in 1:p
        X[t, :, t] .= 1
    end
    loading = permutedims(reshape(Float64.(ref["Lambda"]), ref["d"], p))
    @test gaussian_reml_loglik(y, X, loading, ref["sigma_eps"]) ≈ ref["loglik"] atol = 1e-8 rtol = 0

    ml_loading = permutedims(reshape(Float64.(ref["ml_twin_Lambda"]), ref["d"], p))
    @test gaussian_marginal_loglik(y, ml_loading, ref["ml_twin_sigma_eps"];
                                   X = X, β = ref["ml_twin_beta"]) ≈ ref["ml_twin_loglik"] atol = 1e-8 rtol = 0
end
