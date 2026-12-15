using GLLVModels, LinearAlgebra, Test

@testset "Zero-truncated NB2 structured ranks" begin
    Y = [2 1 3 1 9 2 1 2; 1 2 4 2 1 6 2 3; 3 2 5 1 4 1 1 2]
    p, n = size(Y)
    phy_groups = repeat(1:4; inner=2)
    tip_groups = repeat(1:2; inner=4)
    phy_kernel = [0.45^abs(i - j) for i in 1:4, j in 1:4]
    sources = [SourceCovariance(phy_kernel; groups=phy_groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, 2, 2); groups=tip_groups, name=:tip,
                                rank=1, unique=true, common=true)]
    family = TruncatedNegBin2(1.3)
    arguments = (; ranks=(phy=[0, 1], tip=[1]), family, criterion=:bic)
    forced = select_lv(Y, sources; arguments..., iterations=0)
    @test length(forced.attempts) == 2
    @test all(row -> row.status == :nonconverged && isfinite(row.bic), forced.attempts)
    @test forced.best === nothing
    @test_throws ArgumentError select_lv(fill(1, size(Y)), sources; arguments...)
    @test_throws ArgumentError select_lv(Y .- 1, sources; arguments...)
    folds = repeat(1:2; inner=4)
    cv_arguments = (; ranks=arguments.ranks, family, criterion=:blocked_cv, site_groups=phy_groups, folds)
    @test_throws r"belongs to more than one fold" select_lv(Y, sources; cv_arguments..., folds=repeat(1:2, 4))
    masked = Matrix{Union{Missing,Int}}(Y)
    masked[1, 1] = missing
    masked_result = select_lv(masked, sources; cv_arguments..., iterations=0)
    @test masked_result.observation_mask == .!ismissing.(masked)
    @test all(row -> row.folds[1].n_held == 11, masked_result.attempts)
    incomplete = select_lv(fill(1, size(Y)), sources; cv_arguments...)
    @test !incomplete.complete
    @test incomplete.best === nothing
    @test all(row -> row.status === :incomplete && length(row.folds) == 2, incomplete.attempts)
    @test all(row -> all(fold -> occursin("count above one in every trait", fold.message), row.folds),
              incomplete.attempts)

    design = GLLVModels._trait_mean_design(p, n)
    kernels = [s.projection * s.covariance * s.projection' for s in sources]
    projected, lift = GLLVModels._rank_source_span(sources, kernels, p)
    factors = GLLVModels._rank_kernel_factors(sources, lift, p)
    y, trials = vec(Float64.(Y)), ones(length(Y))
    start = GLLVModels._laplace_rank_start(Y, design, sources; family)
    gradient = similar(start)
    objective(t, g=nothing) = GLLVModels._laplace_rank_fg!(true, g, t, y, trials,
        design, projected, sources, p; family, lift)
    boundary = copy(start)
    boundary[p+1:2p] .= -24
    boundary[2p+1:3p] .= [0.3, -0.45, 0.61]
    boundary[3p+1] = -24
    for θ in (start, boundary)
        coordinates = view(θ, p+1:length(θ)-p)
        trait_covariances = GLLVModels._source_trait_covariances(sources, p, coordinates)
        loading = GLLVModels._truncnb2_rank_loading(sources, p, coordinates, factors, lift)
        @test loading * loading' ≈ sum(kron(K, B) for (K, B) in zip(kernels, trait_covariances))
        @test isfinite(objective(θ, gradient))
        for i in eachindex(θ)
            step = zeros(length(θ))
            step[i] = 1e-5
            numerical = (objective(θ + step) - objective(θ - step)) / (2e-5)
            @test isapprox(gradient[i], numerical; atol=2e-6)
        end
    end
    extreme = GLLVModels._truncnb2_rank_cell_derivatives(0.7, 2e6, 80)
    @test all(isfinite, values(extreme))
end
