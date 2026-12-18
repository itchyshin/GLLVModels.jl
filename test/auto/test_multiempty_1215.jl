using GLLVModels, Test, Random

# fit_multinomial_gllvm with a declared category that has no observations: its
# coefficient has no finite maximum. The fit keeps its numbers, reports
# converged = false (as the complete-separation verdict does) and warns once.

@testset "multinomial with an empty declared category (dec-a-1215 multiempty)" begin
    rng = MersenneTwister(3)
    y = rand(rng, 1:3, 50)
    f3 = fit_multinomial_gllvm(y; n_categories = 3)
    @test f3.converged                                  # healthy fit unchanged
    f4 = @test_logs (:warn, r"declared category 4 of 4 has no observations") fit_multinomial_gllvm(y; n_categories = 4)
    @test f4.converged == false
    @test isfinite(f4.loglik)
    @test f4.loglik ≈ f3.loglik atol = 1e-4             # loglik kept as computed
    # two empty categories: one warning naming both
    f5 = @test_logs (:warn, r"categories 4, 5 of 5 have no observations") fit_multinomial_gllvm(y; n_categories = 5)
    @test f5.converged == false
    # an empty reference category (1) is named too
    y2 = rand(rng, 2:4, 50)
    f6 = @test_logs (:warn, r"category 1 of 4 has no observations") fit_multinomial_gllvm(y2; n_categories = 4)
    @test f6.converged == false
end
