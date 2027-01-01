using GLLVModels, Test, Random, LinearAlgebra

# Q-F13-5: a constant response has no maximum-likelihood variances. `fit_phylo_gaussian`
# used to return mu = NaN, both variances 0 and negll = Inf, not converged. It now refuses at
# entry with an ArgumentError, with the wording `fit_branch_re` uses.
@testset "fit_phylo_gaussian refuses a constant response" begin
    phy = GLLVModels.augmented_phy("(((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1):0.1,(E:0.2,F:0.2):0.1);")
    for y in (fill(3.0, 6), fill(0.0, 6), fill(1e-9, 6))
        err = try
            fit_phylo_gaussian(phy, y)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test err isa ArgumentError && occursin("fit_phylo_gaussian: y is constant", err.msg)
    end
    # The refusal covers the profile_mu = false route too.
    @test_throws ArgumentError fit_phylo_gaussian(phy, fill(3.0, 6); profile_mu = false)
    # A response that varies, however slightly, is still fitted.
    Random.seed!(1215)
    y = 2.0 .+ randn(6)
    @test isfinite(fit_phylo_gaussian(phy, y).negll)
    @test isfinite(fit_phylo_gaussian(phy, y .* 1e-6).negll)

    # The bridge route (`bridge_fit` with a precision payload) reaches the same check.
    payload = GLLVModels.phylo_precision_payload(PrecisionPhy(phy; correlation = false))
    for bad in (fill(3.0, 6), fill(3.0, 6, 1))
        err = try
            GLLVModels.bridge_fit(y = bad, phylo = payload)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError && occursin("y is constant", err.msg)
    end
    @test isfinite(GLLVModels.bridge_fit(y = y, phylo = payload).negll)
end
