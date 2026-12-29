using GLLVModels, LinearAlgebra, Statistics, Test

@testset "Wide Gaussian variance partitions" begin
    n = 64
    phase = (2π / n) .* (0:n-1)
    Λ = [0.9, 0.7, -0.65, 0.5]
    means = [1.0, 2.0, -1.0, 0.5]
    noise_sd = [0.55, 0.6, 0.45, 0.7]
    Y = [means[j] + sqrt(2) * (Λ[j] * cos(phase[i]) + noise_sd[j] * cos((j + 1) * phase[i]))
         for j in eachindex(Λ), i in eachindex(phase)]
    data = (id = collect(1:n), a = Y[1, :], b = Y[2, :], c = Y[3, :], d = Y[4, :])
    formula = :(traits(a, b, c, d) ~ 1 + latent(1 | id, d = 1))
    ambiguous_ids = Any[data.id...]
    ambiguous_ids[2] = string(first(ambiguous_ids))
    rfit = GLLVModels.gllvm(formula, merge(data, (id = ambiguous_ids,)); unit = "id")
    @test rfit.fit.converged
    @test_throws ArgumentError GLLVModels.confint(rfit; parm = "b_fix[1]")
    @test rfit.responses == Y
    @test extract_latent_scores(rfit) isa Matrix{Float64}
    @test_throws ArgumentError extract_latent_scores(rfit; format = :matrix)
    @test rfit.fit.fixed_residual_sd ≈ max(1e-3 * std(vec(Y)), 1e-6)
    @test rfit.fit.Λ * rfit.fit.Λ' + Diagonal(rfit.fit.φ²) ≈ Λ * Λ' + Diagonal(noise_sd .^ 2) atol = 1e-4
    vp = GLLVModels.VP(rfit)
    @test vp.rownames == ["a", "b", "c", "d"]
    @test vp.colnames == ("rr_B", "diag_B", "residual")
    @test size(vp) == (4, 3)
    @test all(>(0), vp[:, 3])
    @test vp[:, "residual"] == vp[:, 3]
    @test vp["a", :] == vp[1, :]
    @test vp["a", "residual"] == vp[1, 3]
    @test_throws KeyError vp[:, "wrong"]
    @test vec(sum(vp; dims = 2)) ≈ ones(4)
    unit = GLLVModels.extract_Sigma(rfit)
    latent = GLLVModels.extract_Sigma(rfit; part = "shared")
    distinct = GLLVModels.extract_Sigma(rfit; part = "unique")
    @test keys(unit) == (:Sigma, :R, :level, :part, :note)
    @test keys(latent) == (:Sigma, :level, :part, :note)
    @test keys(distinct) == (:s, :level, :part, :note)
    @test isempty(unit.note)
    @test unit.Sigma.rownames == vp.rownames
    @test unit.Sigma["a", "a"] ≈ latent.Sigma["a", "a"] + distinct.s["a"]
    @test latent.Sigma["a", "c"] ≈ unit.Sigma["a", "c"]
    @test extract_Sigma(rfit; part = :unique) == distinct
    @test extract_Sigma(rfit; part = "psi") == distinct
    @test GLLVModels.extract_Sigma(rfit; level = "unit_obs") === nothing
    @test_throws ArgumentError GLLVModels.extract_Sigma(rfit; level = "phy")
    @test_throws ArgumentError GLLVModels.extract_Sigma(rfit; part = "residual")


    @test !isdefined(GLLVModels, :R)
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
    @test_throws ArgumentError gllvm(:(traits(id, a, b) ~ 1 + latent(1 | id, unique = false)), data; unit = :id)
    @test_throws ArgumentError gllvm(formula, map(col -> col[1:1], data); unit = :id)
    @test_throws ArgumentError gllvm(formula, merge(data, (a = data.a[1:end-1],)); unit = :id)
    @test_throws ArgumentError gllvm(:(traits(a, b) ~ 1 + latent(1 | id, d = 1, unique = true)), data; unit = :id)
    @test_throws ArgumentError gllvm(:(traits(a, b) ~ 1 + latent(1 | id, d = 2, unique = false)), data; unit = :id)
    @test_throws ArgumentError gllvm(formula, data; unit = "a")
    @test_throws ArgumentError GLLVModels.gllvm(formula, data)
    @test_throws ArgumentError GLLVModels.gllvm(formula, merge(data, (id = ones(Int, n),)); unit = "id")
    @test_throws ArgumentError GLLVModels.gllvm(:(traits(a, b) ~ 1 + latent(1 | id, d = 0)), data)

    shared = GLLVModels.gllvm(:(traits(a, b, c, d) ~ 1 + latent(1 | id; unique = false)),
                                  data; unit = "id")
    site_formula = :(traits(a, b, c, d) ~ 1 + latent(1 | site; unique = false))
    site_fit = @test_logs (:warn, r"site column as unit") GLLVModels.gllvm(
        site_formula, merge(data, (site = data.id,)))
    @test site_fit.fit.logLik == shared.fit.logLik
    @test shared.fit.converged
    @test GLLVModels.VP(shared).colnames == ("rr_B", "residual")
    renamed = gllvm(:(responses(a, b, c, d) ~ 1 + latent(1 | id, unique = false)),
                    merge(data, (id = reverse(data.id),)); unit = :id)
    @test loglikelihood(renamed) == loglikelihood(shared)
    @test renamed.responses == shared.responses
    @test GLLVModels.VP(renamed) == GLLVModels.VP(shared)
    @test extract_Sigma(renamed) == extract_Sigma(shared)
    @test_throws ArgumentError gllvm(:(responses(a, b, a) ~ 1 + latent(1 | id, unique = false)),
                                     data; unit = :id)

    shared_sigma = @test_logs (:info, r"only the shared loading covariance") GLLVModels.extract_Sigma(shared)
    @test Matrix(shared_sigma.Sigma) ≈ shared.fit.pars.Λ * shared.fit.pars.Λ'
    @test all(iszero, GLLVModels.extract_Sigma(shared; part = "unique").s)

    ci = GLLVModels.confint(shared, "b_fix[1]")
    reference = confint(shared.fit, Y; X, parm = "beta[1]")
    @test ci == reference
    @test_throws ArgumentError GLLVModels.confint(shared, "b_fix[1]"; y = Y)
    @test_throws ArgumentError GLLVModels.confint(shared, "b_fix[1]"; X)

    scores = extract_latent_scores(renamed; level = "unit", format = :matrix)
    @test scores.rownames == string.(reverse(data.id))
    @test scores.colnames == ("LV1",)
    @test Matrix(scores) == extract_latent_scores(renamed)
    @test extract_latent_scores(renamed; level = :unit_obs) === nothing

    @test coef(shared) == coef(shared.fit)
    fixed_vcov = vcov(shared; parm = :fixed)
    @test fixed_vcov == vcov(shared)[1:4, 1:4]
    @test diag(vcov(shared; parm = :fixed, corr = true)) == ones(4)

    ranks = select_lv(:(responses(d, b, a, c) ~ 1 + latent(1 | id, unique = false)),
                      data; unit = :id, d_max = 1)
    @test ranks.best_k == 1
    @test ranks.criterion == :bic_sites
    @test coef(ranks.best) ≈ means[[4, 2, 1, 3]]

end

@testset "R family spellings preserve the existing markers" begin
    @test nbinom1() === NB1()
    @test nbinom2(link = "log") === GLLVModels.NegativeBinomial()
    @test betabinomial(LogitLink()) === BetaBinom()
    @test_throws ArgumentError nbinom2(link = "identity")
    @test_throws ArgumentError betabinomial(link = "cloglog")
end
