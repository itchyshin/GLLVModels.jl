using GLLVModels, LinearAlgebra, Test

@testset "fixed-df Student-t structured rank" begin
    G = GLLVModels
    Y = [0.2 0.55 0.8 1.15 -0.65 -0.23 -0.32 2.8;
         0.8 0.45 -0.46 -0.82 0.61 0.2 -0.9 -0.47;
         0.24 -0.2 0.57 0.66 -0.75 -0.4 0.42 0.71]
    p, n = size(Y)
    groups = repeat(1:4; inner=2)
    family = StudentTFamily(7.0, 0.55)
    phy = SourceCovariance([0.7^abs(i-j) for i in 1:4, j in 1:4]; groups, name=:phy, mode=:indep)
    tip = SourceCovariance(Matrix{Float64}(I, 4, 4); groups, name=:tip, rank=1, unique=true)
    sources = [phy, tip]
    design = G._trait_mean_design(p, n)
    projected = [source.projection * source.covariance * source.projection' for source in sources]
    reduced, lift = G._rank_source_span(sources, projected, p)
    θ = G._laplace_rank_start(Y, design, sources; family)
    trials = ones(length(Y))
    fg(x, gradient=nothing) = G._laplace_rank_fg!(true, gradient, x, vec(Y), trials,
        design, reduced, sources, p; family, lift)
    gradient = similar(θ)
    @test isfinite(fg(θ, gradient))
    for i in eachindex(θ)
        step = zeros(length(θ))
        step[i] = 2e-5
        @test gradient[i] ≈ (fg(θ+step) - fg(θ-step)) / 4e-5 atol=4e-6 rtol=4e-6
    end
    fitted = select_lv(Y, sources; ranks=(phy=[0],), criterion=:bic, family, iterations=0)
    candidate = only(fitted.attempts)
    @test isfinite(candidate.loglik)
    @test candidate.nobs == length(Y)
    @test candidate.npar == 5p
    @test candidate.status === :nonconverged
    @test fitted.best === nothing
    raw = G._fit_laplace_rank_sources(Y; sources, family, iterations=0)
    @test raw.scales ≈ fill(0.55, p)
    @test isfinite(only(raw.optimizer_diagnostics).logdet_change)
    @test only(raw.optimizer_diagnostics).mode_gradient <= 1e-12
    @test only(raw.optimizer_diagnostics).curvature_ratio > 0
    seed = G._student_rank_moment_start(Y, design, sources, projected, θ, family; intercept_only=true)
    @test all(isfinite, seed)
    @test seed[1:p] == vec(G.median(Y; dims=2))
    @test isfinite(fg(seed))
    @test length(seed) == length(θ)
    @test_throws ArgumentError select_lv(Y, sources; ranks=(phy=[0],), criterion=:bic,
                                         family=StudentTFamily(1.0))
    @test_throws ArgumentError select_lv(Y, sources; ranks=(phy=[0],), criterion=:blocked_cv,
                                         family)
end

@testset "Student-t structured likelihood requires resolved signed curvature" begin
    G = GLLVModels
    family = StudentTFamily(7.0, 0.55)
    a = family.ν * family.σ^2
    r = sqrt(3a)
    y = [r, -r]
    w = (family.ν + 1) * (a - r^2) / (a + r^2)^2
    loading_at(δ) = fill(sqrt((1 - δ) / (-2w)), 2, 1)
    score(δ) = G._student_rank_loading_value(family, y, ones(2), loading_at(δ), y, [log(family.σ)])
    regular = score(1e-4)
    @test regular !== nothing
    @test all(<(0), regular.weight)
    @test only(regular.precision) ≈ 1e-4 atol=1e-14
    @test score(1e-12) === nothing
end

@testset "Student-t retry prefers a stationary likelihood" begin
    prefer = GLLVModels._prefer_student_rank_retry
    qualified = (ok=true, value=10.0)
    unresolved = (ok=false, value=8.0)
    @test !prefer(unresolved, qualified)
    @test prefer(qualified, unresolved)
    @test prefer((ok=true, value=9.0), qualified)
    @test !prefer((ok=true, value=11.0), qualified)
    @test prefer(unresolved, (ok=false, value=NaN))
end

@testset "estimated-df Student-t structured rank" begin
    G = GLLVModels
    Y = [0.2 0.55 0.8 1.15 -0.65 -0.23 -0.32 2.8;
         0.8 0.45 -0.46 -0.82 0.61 0.2 -0.9 -0.47;
         0.24 -0.2 0.57 0.66 -0.75 -0.4 0.42 0.71]
    p, n = size(Y)
    groups = repeat(1:4; inner=2)
    phy = SourceCovariance([0.7^abs(i-j) for i in 1:4, j in 1:4]; groups, name=:phy, mode=:indep)
    tip = SourceCovariance(Matrix{Float64}(I, 4, 4); groups, name=:tip, rank=1, unique=true)
    sources = [phy, tip]
    family = StudentTFamily()
    result = select_lv(Y, sources; ranks=(phy=[0],), criterion=:bic, family, iterations=0)
    candidate = only(result.attempts)
    @test candidate.nobs == length(Y)
    @test candidate.npar == 6p
    @test candidate.status === :nonconverged
    @test candidate.fit.dfs == fill(3.0, p)
    @test candidate.fit.scales == ones(p)
    @test_throws r"Student-t.*blocked CV" select_lv(Y, sources; ranks=(phy=[0],), criterion=:blocked_cv, family)

    design = G._trait_mean_design(p, n)
    projected = [s.projection * s.covariance * s.projection' for s in sources]
    reduced, lift = G._rank_source_span(sources, projected, p)
    factors = G._rank_kernel_factors(sources, lift, p)
    θ = copy(candidate.fit.parameters)
    θ[end-2p+1:end-p] .= log.([0.55, 0.60, 0.65])
    θ[end-p+1:end] .= log.([0.15, 4.5, 249.0])
    objective(x, g=nothing; family=family) = G._laplace_rank_fg!(true, g, x, vec(Y), ones(length(Y)),
        design, reduced, sources, p; family, lift, kernel_factors=factors)
    gradient = similar(θ)
    @test isfinite(objective(θ, gradient))
    for i in eachindex(θ)
        step = zeros(length(θ))
        step[i] = 2e-5
        @test gradient[i] ≈ (objective(θ + step) - objective(θ - step)) / 4e-5 atol=4e-6 rtol=4e-6
    end
    θ[end-p+1:end] .= log(6.0)
    @test objective(θ) ≈ objective(θ[1:end-p]; family=StudentTFamily(7.0)) atol=1e-10

    # Large estimated degrees are a selection diagnostic, not a likelihood cap.
    θ[end] = log(1199.0)
    @test isfinite(objective(θ))
    large = (; scales=ones(p), dfs=[7.0, 7.0, 1200.0])
    @test occursin("Gaussian limit", G._student_rank_diagnostic(large, ones(p), family))
    @test G._student_rank_diagnostic(large, ones(p), StudentTFamily(1200.0)) === nothing
end
