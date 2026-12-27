using GLLVModels, LinearAlgebra, Test

@testset "Masked zero-truncated count ranks" begin
    G = GLLVModels
    Y = [1 2 3 2 1 5 6 1 3 4 1 7; 3 1 2 1 4 1 2 6 1 3 1 4; 4 1 1 2 1 6 3 5 2 2 4 1]
    p, n = size(Y)
    groups = repeat(1:6; inner=2)
    folds = repeat(1:3; inner=4)
    K = [0.45^abs(i - j) for i in 1:6, j in 1:6]
    phy = SourceCovariance(K; groups, name=:phy, mode=:indep)
    tip = SourceCovariance(Matrix{Float64}(I, 6, 6); groups, name=:tip, rank=1, unique=true)
    sources = [phy, tip]
    mask = trues(p, n)
    mask[2, 2] = mask[1, 6] = mask[3, 9] = false
    poisoned = Float64.(Y)
    poisoned[.!mask] .= NaN
    missing_y = Matrix{Union{Missing,Int}}(Y)
    missing_y[.!mask] .= missing
    design = G._trait_mean_design(p, n)

    for family in (TruncatedPoisson(), TruncatedNegBin2(1.3))
        opts = (; family, ranks=(phy=[0], tip=[1]), site_groups=groups, iterations=0)
        measured = G._masked_canonical_rank_data(family, poisoned, mask)
        @test length(measured.y) == 33 && count(isone, measured.y) == count(isone, Y[mask])
        @test measured.traits == mod1.(findall(vec(mask)), p)
        ic = select_lv(poisoned, sources; opts..., mask, criterion=:bic_sites)
        implicit = select_lv(missing_y, sources; opts..., criterion=:bic_sites)
        row = only(ic.attempts)
        @test ic.observation_mask == implicit.observation_mask == mask
        @test row.status == :nonconverged && ic.best === nothing
        @test row.nobs == 33
        @test row.npar == (family isa TruncatedNegBin2 ? 15 : 12)
        @test row.bic ≈ -2row.loglik + log(33) * row.npar
        @test row.bic_sites ≈ -2row.loglik + log(6) * row.npar
        @test only(implicit.attempts).loglik == row.loglik

        invalid = Float64.(Y)
        for value in (0, -1, 1.5, Inf)
            invalid[1, 1] = value
            @test_throws r"positive integer counts" select_lv(invalid, sources; opts..., mask, criterion=:bic)
        end
        @test_throws r"does not use trial counts" select_lv(Y, sources; opts..., mask, criterion=:bic, N=ones(p,n))
        @test_throws r"requires site_groups" select_lv(Y, sources; opts..., mask, criterion=:blocked_cv,
                                                       site_groups=nothing, folds)
        @test_throws r"belongs to more than one fold" select_lv(Y, sources; opts..., mask, criterion=:blocked_cv,
                                                               folds=repeat(1:3, 4))

        no_held = copy(mask)
        no_held[:, 1:4] .= false
        cv_empty = select_lv(Y, sources; opts..., mask=no_held, criterion=:blocked_cv, folds)
        empty_fold = only(cv_empty.attempts).folds[1]
        @test (empty_fold.n_train, empty_fold.n_held, empty_fold.groups_train, empty_fold.groups_held) == (22, 0, 4, 0)
        @test ismissing(empty_fold.log_score) && occursin("no observed held responses", empty_fold.message)
        @test !cv_empty.complete && cv_empty.best === nothing

        single_group = copy(mask)
        single_group[1, 7:12] .= false
        cv_sparse = select_lv(Y, sources; opts..., mask=single_group, criterion=:blocked_cv, folds)
        sparse_fold = only(cv_sparse.attempts).folds[1]
        @test sparse_fold.groups_train == 4
        @test ismissing(sparse_fold.log_score) && occursin("two observed groups for trait row 1", sparse_fold.message)
        @test !cv_sparse.complete && cv_sparse.best === nothing

        weak = copy(Y)
        weak[1, 5:end] .= 1
        cv_weak = select_lv(weak, sources; opts..., mask, criterion=:blocked_cv, folds)
        weak_fold = only(cv_weak.attempts).folds[1]
        @test (weak_fold.n_train, weak_fold.n_held, weak_fold.groups_train, weak_fold.groups_held) == (22, 11, 4, 2)
        @test occursin("count above one in every trait", weak_fold.message)
        @test !cv_weak.complete && cv_weak.best === nothing

        # Replicated source span and full-row span need different covariance
        # gradient contractions after gathering the observed NB2 cells.
        unit_tip = SourceCovariance(Matrix{Float64}(I, n, n); groups=1:n, name=:tip, rank=1, unique=true)
        for candidate in ([phy, tip], [phy, unit_tip])
            kernels = [s.projection * s.covariance * s.projection' for s in candidate]
            projected, lift = if family isa TruncatedNegBin2
                G._rank_source_span(candidate, kernels, p)
            else
                kernels, nothing
            end
            factors = family isa TruncatedNegBin2 ? G._rank_kernel_factors(candidate, lift, p) : nothing
            observed_lift = lift === nothing ? nothing : lift[measured.cells, :]
            D = design[measured.cells, :]
            θ = G._laplace_rank_start(Y, D, candidate; family, observed=measured)
            if family isa TruncatedNegBin2
                θ[end-p+1:end] .= log.([0.65, 1.3, 2.6])
            end
            objective(t, g=nothing) = G._laplace_rank_fg!(true, g, t, measured.y, measured.trials,
                D, projected, candidate, p; family, lift=observed_lift, kernel_factors=factors,
                observed=measured, allow_roundoff_psd=true)
            gradient = similar(θ)
            @test isfinite(objective(θ, gradient))
            for i in eachindex(θ)
                step = zeros(length(θ))
                step[i] = 1e-5
                numerical = (objective(θ + step) - objective(θ - step)) / (2e-5)
                @test isapprox(gradient[i], numerical; atol=2e-6)
            end
        end
    end
end
