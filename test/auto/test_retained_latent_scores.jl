using GLLVModels, LinearAlgebra, Test
using Distributions: Poisson

@testset "Retained Poisson latent scores" begin
    units = [10, 6, 9, 2, 1, 4, 7, 3, 8, 5, 11, 12]
    a = [2, 9, 5, 1, 2, missing, 8, 3, 6, 5, 2, 8]
    b = [1, 8, 7, 3, 1, missing, 6, 4, 7, 3, 2, 9]
    c = [2, 6, 5, 2, 2, missing, 9, 4, 8, 6, 2, 10]
    wide = (; unit = units, a, b, c)
    formula = :(responses(c, b, a) ~ 1 + latent(1 | unit, d = 1, unique = false))
    for policy in ("include", "drop")
        options = (; unit = :unit, family = Poisson(), keep_data = true,
                     missing = miss_control(response = policy))
        fit = gllvm(formula, wide; options...)
        ord = extract_ordination(fit)
        expected_units = policy == "include" ? (1:12) : filter(!=(4), 1:12)
        @test ord.row_id == ord.scores.rownames == string.(expected_units)
        @test ord.loadings.rownames == ["c", "b", "a"]
        @test getLV(fit) == ord.scores
        @test getLoadings(fit) == ord.loadings
        @test getLV(fit; level = :unit_obs) === nothing
        @test_throws ArgumentError getLV(fit; se = true, rotate = :varimax)
        wald = getLV(fit; se = true)
        @test wald.scores == ord.scores
        @test wald.se.rownames == ord.row_id
        @test all(isfinite, wald.se)
        for accessor in (modelframe, modelmatrix, GLLVModels.terms)
            @test_throws r"stores no formula or training data" accessor(fit; rule = :gllvmtmb_julia)
        end
        @test modelframe(fit; rule = :native) == modelframe(fit)
        @test modelmatrix(fit; rule = :native) == modelmatrix(fit)
        @test sprint(show, GLLVModels.terms(fit; rule = :native)) ==
              sprint(show, GLLVModels.terms(fit))
        @test length(modelframe(fit).value) == nobs(fit)
        @test isempty(extract_cutpoints(fit; format = :r).tau_estimate)
        @test size(vcov(fit)) == (3, 3)
        @test stderror(fit) ≈ sqrt.(diag(vcov(fit)))
        fixed = confint(fit; parm = "b_fix[1]", format = :matrix)
        @test fixed.rownames == ["b_fix[1]"]
        @test size(fixed) == (1, 2)
        heldout = (unit = [6, 100], response = ["b", "b"], row_key = ["known", "new"])
        fresh = @test_logs (
            :info, r"Fresh rows with unseen or missing unit labels use fixed effects",
        ) (
            :info, r"Re-added fitted unit latent effects",
        ) predict(fit, heldout; type = :link, format = :r_table)
        @test fresh.row_key == heldout.row_key
        @test fresh.est[1] ≈ predict(fit; type = :link)[2, 2]
        @test fresh.est[2] == coef(fit)[2]
        @test predict(fit; newdata = (; response = heldout.response), type = :link,
                      re_form = :zero, format = :r_vector) == fill(coef(fit)[2], 2)
        draws = simulate(fit; nsim = 2, seed = 4371, condition_on_RE = true)
        sampled_rows = policy == "include" ? length(fit.responses) : nobs(fit)
        @test size(draws) == (sampled_rows, 2)
        @test isequal(simulate(fit; seed = 4371, condition_on_RE = true), draws[:, 1:1])
        @test count(ismissing, draws[:, 1]) == (policy == "include" ? 3 : 0)
        @test_throws ArgumentError update(fit; data = wide, evaluate = false)

        signed = getLV(fit; se = true, loading_signs = (-1,),
                       level_order = reverse(ord.row_id), format = :native)
        @test signed.scores == -reverse(Matrix(ord.scores); dims = 1)
        @test signed.se == reverse(Matrix(wald.se); dims = 1)

        points = Matrix(ord.scores) * Matrix(ord.loadings)'
        reversed = getLV(fit; loading_signs = (-1,), format = :native)
        @test reversed == -Matrix(ord.scores)
        @test reversed * getLoadings(fit; loading_signs = (-1,), format = :native)' == points
        @test getLV(fit; rotate = :varimax, format = :native) *
              getLoadings(fit; rotate = :varimax, format = :native)' == points
        if policy == "include"
            @test only(ord.scores[4, :]) == 0
            @test only(wald.se[4, :]) == 1
        end
    end
end
