# A phylogenetic signal of 0.999 has its upper profile bound about 1e-5 below the edge 1.
# The search without bounds steps past 1, where no refit can reach its target, and finds no
# crossing. profile_ci_phylo_signal then searches between the estimate and the edge.
using GLLVModels, Test, LinearAlgebra, Distributions

@testset "profile_ci_phylo_signal: a bound just inside the edge is found" begin
    # Data written with a formula, so they are the same on every Julia version.
    p, n = 3, 300
    draw(a) = [quantile(Normal(), mod(a * s, 1.0)) for s in 1:n]
    E = permutedims(hcat(draw(sqrt(2)), draw(sqrt(3)), draw(sqrt(5))))
    Y = fill(0.1, p) * draw((sqrt(5) - 1) / 2)' .+ 0.05 .* E .+ 3.0 .* [1.2, -0.7, 0.4]
    Σ = Matrix{Float64}(I, p, p)
    fit = fit_gaussian_gllvm(Y; K = 1, has_phy_unique = true, Σ_phy = Σ)
    ci = GLLVModels.profile_ci_phylo_signal(fit, 1; y = Y, Σ_phy = Σ)
    @test ci.estimate > 0.998
    @test ci.method === :profile                       # was :partial, with upper = NaN
    @test 0 < ci.lower < ci.estimate < ci.upper ≤ 1

    # The deviance at a reported bound is the cutoff.
    f = GLLVModels._make_phylo_signal_closure(GLLVModels._derived_spec(fit), 1; diag_Σphy = diag(Σ))
    for c in (ci.lower, ci.upper)
        c == 1 && continue
        ll, ok, _, g = GLLVModels._derived_refit_with_fixed(fit, f, c, Y, nothing, Σ)
        @test ok && isapprox(g, c; atol = 0.02 * abs(c - ci.estimate))
        @test isapprox(2 * (fit.logLik - ll), quantile(Chisq(1), 0.95); atol = 0.4)
    end
end
