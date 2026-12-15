using GLLVModels, LinearAlgebra, Test

@testset "Complete replicated Tweedie structured ranks" begin
    G = GLLVModels
    Y = [0.0 0.4 1.0 0.0 0.2 1.6 0.5 0.9 0.3 1.5 0.2 1.1;
         0.5 0.3 0.0 1.4 2.1 0.2 0.6 0.4 1.3 0.9 2.2 0.5;
         0.8 1.1 0.0 0.5 0.1 0.4 0.9 1.5 1.0 0.3 0.2 0.1]
    p, n = size(Y)
    site_groups = repeat(1:6; inner=2)
    K = [0.65^abs(i-j) for i in 1:6, j in 1:6]
    sources = [SourceCovariance(K; groups=site_groups, name=:phy, mode=:indep),
        SourceCovariance(Matrix{Float64}(I, 6, 6); groups=site_groups, name=:tip, mode=:indep)]
    opts = (; site_groups, ranks=(phy=0:1, tip=0:1), family=G.TweedieED(1.0, 1.5),
             criterion=:bic_sites, iterations=0)
    for mode in (:shared, :species)
        result = select_lv(Y,sources; opts..., power_group=mode)
        offset = mode === :species ? p : 0
        @test getproperty.(result.attempts, :npar) == [12, 15, 15, 18] .+ offset
        @test all(r -> r.nobs == length(Y) && r.status === :nonconverged, result.attempts)
        @test !result.complete && result.best === nothing
        r = last(result.attempts)
        fit = r.fit
        @test fit.powers == fill(1.5, p)
        @test fit.dispersion == ones(p)
        @test r.aic ≈ -2r.loglik + 2r.npar
        @test r.bic ≈ -2r.loglik + log(length(Y)) * r.npar
        @test r.bic_sites ≈ -2r.loglik + log(6) * r.npar

        C = kron(K, fit.trait_covariances[1]) + kron(Matrix{Float64}(I, 6, 6), fit.trait_covariances[2])
        cell = vec(hcat([(g-1)*p .+ (1:p) for g in site_groups]...))
        L = Matrix(cholesky(Symmetric(C)).L)[cell,:]
        native = G.tweedie_grouped_marginal_loglik_laplace(reshape(Y, :, 1), L, repeat(fit.beta, n),
            repeat(fit.dispersion, n), repeat(fit.powers, n); hessian=:observed, maxiter=400, tol=1e-9)
        @test r.loglik ≈ native atol=1e-8 rtol=0

        candidate = G._structured_candidate_sources(sources, r.ranks)
        geometry = G._delta_rank_sources(candidate, site_groups, n, p)
        fixed_power = mode === :shared ? 1.5 : nothing
        theta = copy(fit.parameters)
        if mode === :species
            theta[end-p+1:end] .= G._tweedie_rank_raw.([1.3, 1.48, 1.68])
        end
        objective(t, g=nothing) = G._tweedie_rank_fg!(true, g, t, Y, candidate, geometry, fixed_power)
        gradient = similar(theta)
        @test isfinite(objective(theta, gradient))
        for j in eachindex(theta)
            plus, minus = copy(theta), copy(theta)
            plus[j] += 2e-5
            minus[j] -= 2e-5
            @test gradient[j] ≈ (objective(plus) - objective(minus)) / 4e-5 atol=4e-6
        end
    end
    fixed = select_lv(Y .+ 0.01, sources; opts..., power=1.45, ranks=(phy=[0], tip=[0]))
    @test only(fixed.attempts).fit.powers == fill(1.45, p)
    @test_throws r"blocked CV" select_lv(Y,sources; opts..., criterion=:blocked_cv)
    @test_throws r"complete responses" select_lv(Y,sources; opts..., mask=trues(size(Y)))
    @test_throws r"native interior power" select_lv(Y,sources; opts..., power=1.0)
    @test_throws r"power cannot fix" select_lv(Y,sources; opts..., power=1.5, power_group=:species)
    @test_throws r"requires LogLink" select_lv(Y,sources; opts..., link=ProbitLink())
    @test_throws r"Tweedie.*site_groups" select_lv(Y,sources; opts..., site_groups=nothing)
    shortcut = @test_logs (:info, r"no eligible structured rank combination") begin
        fit_gllvm(Y,sources; opts...)
    end
    @test shortcut === nothing
end
