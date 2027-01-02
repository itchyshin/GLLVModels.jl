module TestW24AOrdinationUncertaintyParity

using Test
import GLLVModels as G

# gllvmTMB still accepts level "B" as the older name of "unit". Fixed parameters
# keep the checks independent of optimizer convergence.
const Λ = reshape([0.5, -0.25, 0.125], 3, 1)
const Y = [0 1 0 1; 1 0 1 1; 0 0 1 0]

function gaussian(β = nothing; mean_design = nothing)
    pars = (; β, Λ, σ_eps = 1.0, σ²_B = nothing, σ²_W = nothing,
            Λ_W = nothing, σ_phy = nothing, Λ_phy = nothing, mean_design)
    G.GllvmFit(G.GllvmModel(3, 1), pars, -1.0, 1, true, nothing, 0.0)
end

conditional(fit, y; kw...) =
    G.ordination_uncertainty(fit, y; parm_uncertainty = false, kw...)

@testset "Gaussian between-unit tier and conditional covariance" begin
    fit = gaussian()
    y = Float64.(Y)
    u = conditional(fit, y)
    @test keys(u) == (:scores, :se, :cov, :level, :parm_uncertainty)
    @test u.level === :unit
    @test u.parm_uncertainty === false
    @test size(u.scores) == size(u.se) == (4, 1)
    @test size(u.cov) == (1, 1, 4)
    v = inv(1 + sum(abs2, Λ))
    @test u.scores ≈ (y' * Λ) .* v
    @test u.cov ≈ fill(v, 1, 1, 4)
    @test u.se ≈ fill(sqrt(v), 4, 1)
    for level in (:unit, "unit", :B, "B")
        @test conditional(fit, y; level) == u
    end
    for level in (:W, "W", :unit_obs, "unit_obs", :b, "bogus", 0.95, missing)
        @test_throws ArgumentError conditional(fit, y; level)
    end
    @test_throws r"level = :unit" conditional(fit, y; level = "W")
end

end
