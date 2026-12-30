using GLLVModels, Test, Random
const G = GLLVModels

# Q-F16B-2: the grouped Gaussian start used fixed group SDs (0.25) and O(1) loadings. On a
# response of size 1e4 or more that start sits where the likelihood is flat in the group
# variance, the gradient is about 1e-9 and LBFGS stopped at once with converged = true, 15.7
# log-likelihood units below the maximum. The start is now a fraction of the residual SD.
# Exact identity: loglik(c * Y) = loglik(Y) - n p log(c) at the true maximum.
@testset "grouped Gaussian fit: start is scale-aware (Q-F16B-2)" begin
    rng = MersenneTwister(3)
    p, n = 2, 60
    unit = rand(rng, ["u$k" for k in 1:8], n)
    eu = Dict(k => randn(rng, 2) for k in unique(unit))
    Y0 = reduce(hcat, [eu[unit[i]] .* [0.8, 0.5] .+ 0.6 * randn(rng, 2) for i in 1:n])
    terms = [GroupingTerm(:unit; mode = :indep)]
    ref = G.fit_grouped_gaussian(Y0; terms = terms, unit = unit).loglik
    for c in (1e4, 1e6, 1e-4)
        f = G.fit_grouped_gaussian(c .* Y0; terms = terms, unit = unit)
        @test f.converged
        @test isapprox(f.loglik, ref - n * p * log(c); atol = 0.05)
    end

    phy = G.PrecisionPhy(G.augmented_phy("(((A:0.1,B:0.2):0.3,C:0.5):0.1,((D:0.05,E:0.4):0.2,F:0.7):0.15);"))
    sid = rand(rng, 1:6, n)
    refj = G.fit_joint_phylo_grouped_gaussian(Y0, phy; rank = 1, terms = terms, unit = unit,
        species_id = sid).loglik
    for c in (1e4,)
        j = G.fit_joint_phylo_grouped_gaussian(c .* Y0, phy; rank = 1, terms = terms, unit = unit,
            species_id = sid)
        @test isapprox(j.loglik, refj - n * p * log(c); atol = 0.05)
    end
end
