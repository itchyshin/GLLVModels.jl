using GLLVModels, LinearAlgebra, Random, Test

@testset "Complete structured Delta information criteria" begin
    G = GLLVModels
    p, sites, reps = 3, 16, 6
    rng = MersenneTwister(20261215)
    groups = repeat(1:sites; inner=reps)
    kernel = [0.65^abs(i-j) for i in 1:sites, j in 1:sites]
    sources = [SourceCovariance(kernel; groups, name=:phy, mode=:indep),
        SourceCovariance(Matrix{Float64}(I, sites, sites); groups, name=:tip, mode=:indep)]
    eta_group = [0.0, 0.35, 0.2] .+ 0.45 .* (randn(rng, p, sites) * cholesky(kernel).U) .+
        0.4 .* randn(rng, p, sites)
    eta = eta_group[:, groups]
    present = rand(rng, size(eta)...) .< inv.(1 .+ exp.(-eta))
    lognormal = present .* exp.(eta .+ 0.55 .* randn(rng, size(eta)...))
    # Shape 3, using the sum of three independent unit exponential variates.
    gamma = present .* exp.(eta) .* sum(randexp(rng, p, length(groups), 3); dims=3)[:, :, 1] ./ 3
    ranks = (phy=0:1, tip=0:1)
    options = (; criterion=:bic_sites, site_groups=groups, predictor=:shared)

    for (Y, family) in ((lognormal, DeltaLogNormal()), (gamma, DeltaGamma()))
        initial = select_lv(Y, sources; options..., ranks, family, iterations=0)
        @test [row.npar for row in initial.attempts] == [12, 15, 15, 18]
        @test all(row -> row.status === :nonconverged && row.nobs == length(Y), initial.attempts)
        @test all(row -> occursin("maximum outer gradient", row.message), initial.attempts)
        @test initial.best === nothing && !initial.complete
        candidate = last(initial.attempts)
        fit = candidate.fit
        @test length(fit.dispersion) == p && all(>(0), fit.dispersion)
        @test all(B -> all(>(0), diag(B)), fit.trait_covariances)

        expanded = [SourceCovariance(s.covariance, s.projection; name=s.name, rank=1, unique=true) for s in sources]
        geometry = G._delta_rank_sources(expanded, groups, length(groups), p)
        log_Y = log.(Y)
        theta = fit.parameters
        function fg(t, gradient=nothing)
            return G._delta_rank_fg!(true, gradient, t, family, log_Y, geometry.projected,
                                      expanded, geometry.lift, geometry.kernel_factors)
        end
        gradient = similar(theta)
        @test isfinite(fg(theta, gradient))
        for j in eachindex(theta)
            plus, minus = copy(theta), copy(theta)
            plus[j] += 2e-5
            minus[j] -= 2e-5
            @test gradient[j] ≈ (fg(plus) - fg(minus)) / 4e-5 atol=4e-6
        end

        C = kron(kernel, fit.trait_covariances[1]) +
            kron(Matrix{Float64}(I, sites, sites), fit.trait_covariances[2])
        row_ids = vcat([collect((g-1)*p+1:g*p) for g in groups]...)
        loading = Matrix(cholesky(Symmetric(C)).L)[row_ids, :]
        beta = repeat(fit.beta, length(groups))
        dispersion = repeat(fit.dispersion, length(groups))
        y = reshape(vec(Y), :, 1)
        native = family isa DeltaGamma ?
            G.delta_gamma_marginal_loglik_laplace(y, loading, beta, beta, dispersion;
                Λz=loading, hessian=:observed, maxiter=400, tol=1e-9) :
            G.delta_lognormal_marginal_loglik_laplace(y, loading, beta, beta, dispersion;
                Λz=loading, maxiter=400, tol=1e-9)
        @test candidate.loglik ≈ native atol=1e-8 rtol=0

        rank_zero = (phy=[0], tip=[0])
        selected = select_lv(Y, sources; options..., ranks=rank_zero, family)
        @test selected.complete && selected.best === only(selected.attempts)
        row = selected.best
        @test row.nobs == length(Y) && row.npar == 4p
        @test row.aic ≈ -2row.loglik + 2row.npar
        @test row.bic ≈ -2row.loglik + log(length(Y)) * row.npar
        @test row.bic_sites ≈ -2row.loglik + log(sites) * row.npar
        @test row.fit.gradient_norm <= 1e-6
        @test row.fit.mode_gradient <= 1e-10
        @test norm(row.fit.beta - [0.0, 0.35, 0.2], Inf) < 0.65
        expected_dispersion = family isa DeltaGamma ? 3.0 : 0.55
        @test norm(log.(row.fit.dispersion ./ expected_dispersion), Inf) < 0.65

        shortcut = @test_logs (:info, r"chose structured ranks") begin
            fit_gllvm(Y, sources; options..., ranks=rank_zero, family)
        end
        @test shortcut.parameters ≈ row.fit.parameters
    end

    constants = G._delta_rank_amount_constants(DeltaLogNormal(), log(0.14))
    @test G._delta_rank_cell(DeltaLogNormal(), -1.3, -1.3, constants).logdensity > 0
    @test G._delta_rank_cell(DeltaLogNormal(), -Inf, 40.0, constants).logdensity ≈ -40.0
    constants = G._delta_rank_amount_constants(DeltaGamma(), log(9.0))
    @test G._delta_rank_cell(DeltaGamma(), -3.0, -3.0, constants).logdensity > 0

    # A positive derivative in a source variance can be hidden by its log-SD scale.
    latent_tip = SourceCovariance(last(sources).covariance; groups, name=:tip, rank=1, unique=true)
    theta = zeros(5p)
    theta[3p+1:4p] .= -60.0
    objective(t) = (exp(2t[3p+1]) - 0.04)^2
    restart = G._delta_rank_boundary_start(objective, theta, objective(theta),
                                           [first(sources), latent_tip], p)
    @test restart[3p+1] ≈ log(0.05)
    @test all(i -> i == 3p+1 || restart[i] == theta[i], eachindex(theta))
    @test objective(restart) < objective(theta)

    delta = (; options..., ranks, family=DeltaGamma(), iterations=0)
    @test_throws r"Delta.*blocked CV" select_lv(gamma, sources; delta..., criterion=:blocked_cv)
    @test_throws r"predictor=:shared" select_lv(gamma, sources; delta..., predictor=:separate)
    @test_throws r"complete responses" select_lv(gamma, sources; delta..., mask=trues(size(gamma)))
    incomplete = Matrix{Union{Missing,Float64}}(gamma)
    incomplete[1, 1] = missing
    @test_throws r"complete responses" select_lv(incomplete, sources; delta...)
    @test_throws r"site_groups" select_lv(gamma, sources; delta..., site_groups=nothing)
    different_groups = copy(groups)
    different_groups[1] = sites
    @test_throws r"projections must match" select_lv(gamma, sources; delta..., site_groups=different_groups)
    @test_throws r"logit occurrence" select_lv(gamma, sources; delta..., link=ProbitLink())
    no_diagonal = SourceCovariance(kernel; groups, name=:phy, rank=1)
    @test_throws ArgumentError select_lv(gamma, [no_diagonal, last(sources)]; delta...)
end
