# refs #2322: a grouped Gamma fit with a large shape that reports `converged = false` says why.
using GLLVModels, Test, Random

const _GSR = "could not be confirmed as a maximum"

# Four traits with almost no spread around one latent factor and one shared shape.
function _gsr_data(sd, seed; p = 4, n = 40)
    rng = MersenneTwister(seed)
    Λ = reshape([0.6, -0.4, 0.5, 0.3], p, 1)
    η = [0.5, 1.0, 0.2, 0.8] .+ Λ * randn(rng, 1, n)
    randn(rng, p, n)   # skipped draws: keeps the data of the run reported in the PR
    randn(rng, 3, n)
    return exp.(η) .* (1 .+ sd .* randn(rng, p, n)), randn(rng, p, n, 1)
end

_gsr_run(f) = Test.collect_test_logs(f; min_level = Base.CoreLogging.Warn)

@testset "grouped Gamma: large shape, not converged, has a reason" begin
    for sd in (1e-4, 3e-6), seed in (1, 2)
        Y, X = _gsr_data(sd, seed)
        for call in (() -> fit_gamma_gllvm_grouped(Y; K = 1, group = fill(1, 4)),
                     () -> fit_gamma_gllvm_grouped_cov(Y; X = X, K = 1, group = fill(1, 4)))
            logs, fit = _gsr_run(call)
            said = any(l -> occursin(_GSR, string(l.message)), logs)
            flat = any(l -> occursin("unidentified shape", string(l.message)), logs)
            limit = any(l -> occursin("at or above", string(l.message)), logs)   # the 1e8 limit
            # A converged fit is not told it failed; a fit that did not converge gets a reason.
            fit.converged && @test !said
            if !fit.converged && fit.iterations < 500
                @test said || flat || limit
            end
            said && @test !any(l -> occursin("converged is not affected", string(l.message)), logs)
        end
    end
    @test_logs (:warn, r"not converged.*above 1e5 for group\(s\) \[1\].*confirmed as a maximum") begin
        GLLVModels._warn_gamma_shape_unconfirmed("caller", [1.0e9, 3.0])
    end
end
