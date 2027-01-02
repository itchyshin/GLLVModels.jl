using GLLVModels, Test, LinearAlgebra, DelimitedFiles

# Refs #2057: an ill-conditioned phylogenetic correlation matrix (cond ≈ 8.4e4, ape::rcoal,
# 30 species, 5 missing x) used to end in a raw PosDefException inside the line search.
@testset "fit_gaussian_mi_phylo: ill-conditioned A (#2057)" begin
    d = joinpath(@__DIR__, "..", "fixtures", "mi_phylo_illcond_2057")
    Y = readdlm(joinpath(d, "Y.csv"), ',', Float64; skipstart = 1)
    xs = readdlm(joinpath(d, "x.csv"), ','; skipstart = 1)[:, 1]
    x = [v == "NA" ? missing : Float64(v) for v in xs]
    A = readdlm(joinpath(d, "A.csv"), ',', Float64; skipstart = 1)
    @test cond(A) > 5e4
    r = fit_gaussian_mi_phylo(Y, x, A; K = 1)
    @test isfinite(r.logLik)
    @test r.converged
    @test r.n_missing == 5
end
