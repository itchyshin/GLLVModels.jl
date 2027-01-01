# refs #1179: em_fit_phylo / em_fit_phylo_squarem stalled at σ_phy = 0 and
# reported converged = true. This is the original unscaled tree from the issue;
# only the model's covariance is scaled by c.
using GLLVModels, Test, TOML

# Stored data: the fixed log-likelihoods below only apply to these values, and the same
# random seed gives different data on Julia 1.10 than on newer versions.
const _ISSUE1179_DATA = TOML.parsefile(joinpath(@__DIR__, "..", "fixtures", "phylo_unique_boundary_1179.toml"))

function _issue1179_data(nt, ds)
    d = _ISSUE1179_DATA["tips$(nt)_data$(ds)"]
    S0 = Matrix(sigma_phy_dense(augmented_phy(d["tree"]); σ²_phy = 1.0))
    return S0, permutedims(reduce(hcat, [Float64.(row) for row in d["Y"]]))
end

@testset "EM phylo_unique σ_phy origin stall (#1179)" begin
    # The eight cases in #1179 where the default EM fits collapsed.
    cases = [(12, 3, 0.25), (12, 3, 1.0),
             (25, 3, 0.25), (25, 3, 1.0), (25, 3, 4.0),
             (25, 4, 0.25), (25, 4, 1.0), (25, 4, 4.0)]
    for (nt, ds, c) in cases
        S0, Y = _issue1179_data(nt, ds)
        S = c .* S0
        # Log-likelihoods of the previously collapsed EM fits on these data.
        collapsed = nt == 12 ? -303.609 : (ds == 3 ? -574.584 : -596.494)
        @testset "tips=$(nt) data=$(ds) c=$(c)" begin
            fits = [
                em_fit_phylo(Y, 1, S; tol = 1e-10, max_iter = 5000),
                em_fit_phylo_squarem(Y, 1, S),
            ]
            if nt == 12 && c == 0.25
                push!(fits, em_fit_phylo_squarem(Y, 1, S; safety_check = false))
            end
            for fit in fits
                stalled = maximum(abs.(fit.σ_phy)) < 1e-6
                @test !stalled
                # The restart leaves the origin, although EM can still end in a local optimum.
                @test isfinite(fit.logLik) && fit.logLik > collapsed + 1e-3
                @test !stalled || !fit.converged
                @test hasproperty(fit, :sigma_phy_boundary) && !fit.sigma_phy_boundary
            end
        end
    end
end

for (idx, fitter) in enumerate((em_fit_phylo, em_fit_phylo_squarem))
    @testset "EM phylo_unique boundary restart disabled (#1179), fitter $idx" begin
        S0, Y = _issue1179_data(12, 3)
        S = 0.25 .* S0
        fit = fitter(Y, 1, S; tol = 1e-10, max_iter = 5000,
                     phy_unique_boundary_restart = false)
        @test maximum(abs.(fit.σ_phy)) < 1e-6
        @test fit.sigma_phy_boundary
        @test !fit.converged
    end
end
