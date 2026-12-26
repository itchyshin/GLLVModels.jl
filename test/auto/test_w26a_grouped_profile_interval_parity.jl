module TestW26AGroupedProfileIntervalParity

using GLLVModels, Random, Test

@testset "Grouped Gaussian variance profile keywords" begin
    rng = Random.Xoshiro(26_001)
    groups = repeat(1:8; inner=4)
    effects = range(-1.0, 1.0; length=8)
    Y = reshape([1.1 + effects[g] + 0.3 * randn(rng) for g in groups], 1, :)
    terms = [GroupingTerm(:unit; mode=:indep, common=false)]
    fit = GLLVModels.fit_grouped_gaussian(Y; terms=terms, unit=groups,
        iterations=100, g_tol=1e-5)
    @test fit.converged

    @testset "Symbol and character names select the same variance" begin
        # One inversion step is enough to compare selection and centre refits.
        controls = (level=0.9, max_expand=1, maxiter=1)
        reference = grouped_gaussian_variance_profile(Y, fit; term=:unit, controls...)
        @test keys(reference) == (:status, :reason, :lower, :upper, :cutoff,
            :baseline_nll, :center, :selected_full_index, :selected_label,
            :provenance, :receipts, :target)
        @test reference.target == (term=:unit, trait=1, scale=:variance,
            method=:profile_likelihood, level=0.9)
        @test reference.selected_label == "unit.log_sd[1]"
        @test reference.center.refit_receipt.accepted
        for name in ("unit", SubString("_unit", 2, 5))
            result = grouped_gaussian_variance_profile(Y, fit; term=name, trait=1, controls...)
            @test keys(result) == keys(reference)
            @test result.target === reference.target
            @test result.selected_full_index == reference.selected_full_index
            @test result.selected_label == reference.selected_label
            @test result.center.fixed_variance == reference.center.fixed_variance
            @test result.cutoff == reference.cutoff
            @test (result.status, result.reason) == (reference.status, reference.reason)
        end
    end

    @testset "Bad keywords fail before response checks or refits" begin
        wrong_Y = Y .+ 1
        for (key, values) in ((:term, ("", "unknown", :unknown)),
                (:trait, (-1, 0, 2)),
                (:level, (-Inf, -0.1, 0.0, 1.0, 1.1, Inf, NaN)),
                (:iterations, (-1, 0)),
                (:gradient_tolerance, (-Inf, -1.0, 0.0, 2e-5, Inf, NaN)),
                (:max_expand, (-1, 0)), (:maxiter, (-1, 0)))
            for value in values
                kwargs = merge((term=:unit,), (; key => value))
                err = try
                    grouped_gaussian_variance_profile(wrong_Y, fit; kwargs...)
                catch ex
                    ex
                end
                @test err isa ArgumentError
                @test err isa ArgumentError && occursin(string(key), err.msg)
            end
        end
    end
end

end
