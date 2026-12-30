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

    # without n_categories the warning does not say "declared"
    y3 = [c == 2 ? 3 : c for c in y]                    # category 2 never occurs
    f7 = @test_logs (:warn, r"gllvm: category 2 of 3 has no observations.*Recode y") fit_multinomial_gllvm(y3)
    @test f7.converged == false
end

@testset "multinomial bootstrap refits keep a lost rare category (dec-a-1215 multiempty)" begin
    y = vcat(fill(1, 30), fill(2, 27), fill(3, 3))     # category 3 seen 3 times in 60
    f = fit_multinomial_gllvm(y; n_categories = 3)
    @test f.converged
    Ym = reshape(y, 1, :)
    logs, ci = Test.collect_test_logs() do
        confint(f, Ym; method = :bootstrap, n_boot = 60, seed = 1)
    end
    @test !any(l -> occursin("no observations", string(l.message)), logs)
    # with the refit flag on, the draws that lose category 3 would be dropped
    @test ci.n_converged == 60
end
