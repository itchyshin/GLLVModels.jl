# A phylogenetic signal of 0.999 has its upper profile bound less than 1e-5 below the edge 1.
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

    # Refits that reached 0.9999924 and 0.9999930 gave deviances of 3.82 and 3.89, so the
    # upper bound (cutoff 3.84) is 0.999993 to six digits.
    @test isapprox(ci.upper, 0.9999926; atol = 1e-5)
    # The deviance at the lower bound is the cutoff.
    f = GLLVModels._make_phylo_signal_closure(GLLVModels._derived_spec(fit), 1; diag_Σphy = diag(Σ))
    ll, ok, _, g = GLLVModels._derived_refit_with_fixed(fit, f, ci.lower, Y, nothing, Σ)
    @test ok && isapprox(g, ci.lower; atol = 1e-4)
    @test isapprox(2 * (fit.logLik - ll), quantile(Chisq(1), 0.95); atol = 0.05)
end
