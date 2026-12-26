module TestW27AHurdleRankParity

using GLLVModels, LinearAlgebra, Test
const G = GLLVModels

@testset "Structured hurdle rank parity" begin
    groups = repeat(1:6; inner=2)
    sources = [
        SourceCovariance([0.65^abs(i-j) for i in 1:6, j in 1:6]; groups, name=:phy, mode=:indep),
        SourceCovariance(Matrix{Float64}(I, 6, 6); groups, name=:tip, mode=:indep),
    ]
    counts = [0 2 0 4 0 1 0 3 0 2 0 5;
              4 0 5 0 2 0 1 0 3 0 5 0]
    mask = trues(size(counts))
    mask[:, 11:12] .= false
    mask[2, 1] = false

    for (family, label) in ((G.HurdlePoisson(), "Hurdle Poisson"),
                            (G.HurdleNB(), "Hurdle NB2"), (G.BetaHurdle(), "Hurdle Beta"))
        @testset "$label" begin
            beta = family isa G.BetaHurdle
            Y = counts ./ (beta ? 6 : 1)
            options = (; family, ranks=(phy=[0], tip=[0]), site_groups=groups, mask,
                       iterations=0, criterion=:bic)
            Y[.!mask] .= NaN
            result = select_lv(Y, sources; options...)
            row = only(result.attempts)
            fit = row.fit
            component = beta ? fit.positive_fit : fit.count_fit
            @test result.observation_mask == mask
            @test result.n_groups == 5
            @test (beta ? result.positive_observed : result.count_observed) == (mask .& (Y .> 0))
            @test result.positive_observations == G.nobs(component) == 9
            @test G.nobs(fit) == row.nobs == 19
            @test G.dof(fit) == row.npar == G.dof(component) + 2
            @test G.coef(fit) == vcat(fit.occurrence_logits, component.beta)
            @test !G.isconverged(fit) && !component.converged
            @test row.status == :nonconverged && isnothing(result.best)
            @test length(result.occurrence) == 2
            for (i, occ) in enumerate(result.occurrence)
                hits = i == 1 ? 5 : 4
                @test (occ.trait, occ.measured, occ.positive) == (i, hits + 5, hits)
                @test occ.probability == hits / (hits + 5)
                @test occ.logit == fit.occurrence_logits[i]
                @test occ.logit ≈ log(hits / 5)
                @test occ.loglik ≈ hits * log(occ.probability) + 5log(1 - occ.probability)
            end
            @test fit.occurrence_loglik ≈ sum(x -> x.loglik, result.occurrence)
            @test G.loglikelihood(fit) == row.loglik == G.loglikelihood(component) + fit.occurrence_loglik
            @test G.aic(fit) ≈ row.aic
            @test G.bic(fit) ≈ row.bic
            @test row.bic_sites ≈ -2row.loglik + log(5) * row.npar
            shown = sprint(show, fit)
            @test occursin("$label rank fit (19 measured cells", shown)
            @test occursin(beta ? "9 positive proportions" : "9 positive counts", shown)
            @test occursin("logLik=$(row.loglik), converged=false", shown)
            wrong = copy(mask)
            wrong[1, 2] = false
            @test_throws r"expected 8 positive cells, fit retained 9" G._hurdle_rank_result(
                family, component, fit.occurrence_logits, Y, wrong)
            @test_throws DimensionMismatch select_lv(Y, sources; options..., mask=mask')
            @test_throws r"mask.*missing" select_lv(Union{Missing,Float64}[i == 1 ? missing : Y[i,j]
                for i in 1:2, j in 1:12], sources; options...)
            for value in (0.0, beta ? 0.5 : 2.0), rows in (2:2, 1:2)
                bad = copy(Y)
                bad[rows, :] .= value
                @test_throws r"requires a measured zero and positive .* in trait row" select_lv(
                    bad, sources; options...)
            end
            for value in (-1.0, Inf, NaN, beta ? 1.0 : 1.5, beta ? 1.1 : -Inf)
                bad = copy(Y)
                bad[1, 1] = value
                message = beta ? r"strictly between zero and one" : r"Y\[1, 1\].*outside"
                @test_throws message select_lv(bad, sources; options...)
            end
            if beta
                for value in (prevfloat(1e-12), nextfloat(1 - 1e-12))
                    bad = copy(Y)
                    bad[1, 2] = value
                    @test_throws r"endpoint clamp bands" select_lv(bad, sources; options...)
                end
            else
                @test_throws r"count above one" select_lv(min.(Y, 1), sources; options...)
            end
        end
    end
end

end
