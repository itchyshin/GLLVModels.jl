using GLLVModels, LinearAlgebra, Statistics, Test

@testset "Qualified Gaussian variance partitions" begin
    n = 64
    phase = (2π / n) .* (0:n-1)
    Λ = [0.9, 0.7, -0.65, 0.5]
    means = [1.0, 2.0, -1.0, 0.5]
    noise_sd = [0.55, 0.6, 0.45, 0.7]
    Y = [means[j] + sqrt(2) * (Λ[j] * cos(phase[i]) + noise_sd[j] * cos((j + 1) * phase[i]))
         for j in eachindex(Λ), i in eachindex(phase)]
    data = (id = collect(1:n), a = Y[1, :], b = Y[2, :], c = Y[3, :], d = Y[4, :])
    formula = :(traits(a, b, c, d) ~ 1 + latent(1 | id, d = 1))
    rfit = GLLVModels.R.gllvm(formula, data; unit = "id")
    @test rfit.fit.converged
    @test_throws ArgumentError GLLVModels.R.confint(rfit; parm = "b_fix[1]")
    @test rfit.responses == Y
    @test rfit.fit.fixed_residual_sd ≈ max(1e-3 * std(vec(Y)), 1e-6)
    @test rfit.fit.Λ * rfit.fit.Λ' + Diagonal(rfit.fit.φ²) ≈ Λ * Λ' + Diagonal(noise_sd .^ 2) atol = 1e-4
    vp = GLLVModels.R.VP(rfit)
    @test vp.rownames == ["a", "b", "c", "d"]
    @test vp.colnames == ("rr_B", "diag_B", "residual")
    @test size(vp) == (4, 3)
    @test all(>(0), vp[:, 3])
    @test vp[:, "residual"] == vp[:, 3]
    @test vp["a", :] == vp[1, :]
    @test vp["a", "residual"] == vp[1, 3]
    @test_throws KeyError vp[:, "wrong"]
    @test vec(sum(vp; dims = 2)) ≈ ones(4)
    unit = GLLVModels.R.extract_Sigma(rfit)
    latent = GLLVModels.R.extract_Sigma(rfit; part = "shared")
    distinct = GLLVModels.R.extract_Sigma(rfit; part = "unique")
    @test keys(unit) == (:Sigma, :R, :level, :part, :note)
    @test keys(latent) == (:Sigma, :level, :part, :note)
    @test keys(distinct) == (:s, :level, :part, :note)
    @test isempty(unit.note)
    @test unit.Sigma.rownames == vp.rownames
    @test unit.Sigma["a", "a"] ≈ latent.Sigma["a", "a"] + distinct.s["a"]
    @test latent.Sigma["a", "c"] ≈ unit.Sigma["a", "c"]
    @test GLLVModels.R.extract_Sigma(rfit; part = "psi") == distinct
    @test GLLVModels.R.extract_Sigma(rfit; level = "unit_obs") === nothing
    @test_throws ArgumentError GLLVModels.R.extract_Sigma(rfit; level = "phy")
    @test_throws ArgumentError GLLVModels.R.extract_Sigma(rfit; part = "residual")


    @test !isdefined(GLLVModels.R, :gllvmTMB)
    @test !(:VP in names(GLLVModels))
    X = zeros(4, n, 4)
    for j in 1:4
        X[j, :, j] .= 1
    end
    native_fit = fit_gaussian_gllvm(Y; K = 1, has_diag = true, X)
    vp_native = GLLVModels.VP(native_fit)
    @test size(vp_native) == (4, 2)
    @test vp_native ≈ hcat(vp[:, 1], vp[:, 2] + vp[:, 3]) atol = 1e-4
    @test vec(sum(vp_native; dims = 2)) ≈ ones(4)

    with_within = GllvmFit(GllvmModel(4, 1, 1, true), native_fit.pars, native_fit.logLik,
                           native_fit.n_iter, native_fit.converged, nothing, 0.0)
    @test_throws ArgumentError GLLVModels.VP(with_within)
    saturated = GllvmFit(GllvmModel(4, 4), native_fit.pars, native_fit.logLik,
                         native_fit.n_iter, native_fit.converged, nothing, 0.0)
    overrank = GllvmFit(GllvmModel(4, 2, 0, true), native_fit.pars, native_fit.logLik,
                        native_fit.n_iter, native_fit.converged, nothing, 0.0)
    @test_throws ArgumentError GLLVModels.VP(saturated)
    @test_throws ArgumentError GLLVModels.VP(overrank)
    @test_throws ArgumentError GLLVModels.R.gllvm(formula, data; unit = "a")
    @test_throws ArgumentError GLLVModels.R.gllvm(formula, data)
    @test_throws ArgumentError GLLVModels.R.gllvm(formula, merge(data, (id = ones(Int, n),)); unit = "id")
    @test_throws ArgumentError GLLVModels.R.gllvm(:(traits(a, b) ~ 1 + latent(1 | id, d = 0)), data)

    shared = GLLVModels.R.gllvm(:(traits(a, b, c, d) ~ 1 + latent(1 | id; unique = false)),
                                  data; unit = "id")
    site_formula = :(traits(a, b, c, d) ~ 1 + latent(1 | site; unique = false))
    site_fit = @test_logs (:warn, r"site column as unit") GLLVModels.R.gllvm(
        site_formula, merge(data, (site = data.id,)))
    @test site_fit.fit.logLik == shared.fit.logLik
    @test shared.fit.converged
    @test GLLVModels.R.VP(shared).colnames == ("rr_B", "residual")
    shared_sigma = @test_logs (:info, r"only the shared loading covariance") GLLVModels.R.extract_Sigma(shared)
    @test Matrix(shared_sigma.Sigma) ≈ shared.fit.pars.Λ * shared.fit.pars.Λ'
    @test all(iszero, GLLVModels.R.extract_Sigma(shared; part = "unique").s)

    ci = GLLVModels.R.confint(shared, "b_fix[1]")
    reference = GLLVModels.R.confint(shared.fit, "b_fix[1]"; y = Y, X)
    @test ci == reference
    @test_throws ArgumentError GLLVModels.R.confint(shared, "b_fix[1]"; y = Y)
    @test_throws ArgumentError GLLVModels.R.confint(shared, "b_fix[1]"; X)
end
