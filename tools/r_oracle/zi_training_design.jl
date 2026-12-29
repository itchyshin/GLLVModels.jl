# Run after the copied fit and design guide. ARGS[2] is the pinned R output.
@testset "Zero-inflated fitted count designs from both layouts" begin
    target_counts = readdlm(joinpath(ARGS[2], "counts.tsv"), '\t', Int; skipstart=1)
    @test collect(counts.cells) == target_counts[:,1]
    @test collect(counts.residual_df) == target_counts[:,2]

    for (i, fit) in enumerate(fits)
        grid = fit.training
        design = modelmatrix(fit)
        p, n = size(grid.values)
        rows, _ = readdlm(joinpath(ARGS[2], "design-$i.tsv"), '\t', Any; header=true)
        reference = Dict((string(rows[j,1]), String(rows[j,2])) => Float64.(rows[j,3:end])
                         for j in axes(rows,1))
        keys = collect(zip(repeat(grid.units; inner=p), repeat(grid.responses,n)))
        @test fit.converged
        @test length(reference) == length(keys) == nobs(fit) == size(design,1)
        @test all(design[j,:] == reference[key] for (j,key) in enumerate(keys))
        @test dof_residual(fit, grid.values) == dof_residual(fit)
        design[1,1] = -1
        @test modelmatrix(fit)[1,1] == 1
    end

    zero_values = copy(binomial_long.value)
    zero_trials = copy(binomial_fit_long.trials)
    zero_values[2] = 0
    zero_trials[1,2] = 0
    zero = gllvm(
        @formula(value ~ 1), merge(binomial_long, (; value=zero_values));
        K=1, unit=:unit, response=:response, family=zi_binomial(), trials=zero_trials,
    )
    @test nobs(zero) == length(zero_values)
    @test nobs(zero, zero.training.values) == nobs(zero)
    @test size(modelmatrix(zero), 1) == nobs(zero)
    @test modelmatrix(zero)[4,:] == [1, 0, 0]
    @test dof_residual(zero) == dof_residual(zero, zero.training.values)

    fit = poisson_fit
    bare = ZiFit(fit.family, fit.β, fit.Λ, fit.logit_zi, fit.zi, fit.phi, fit.trials,
                 fit.loglik, fit.converged, fit.iterations, fit.min_site_eigen, fit.eigmin_floor)
    @test_throws ArgumentError nobs(bare)
    @test_throws ArgumentError modelmatrix(bare)
    @test dof_residual(bare, fit.training.values) == dof_residual(fit)
end
