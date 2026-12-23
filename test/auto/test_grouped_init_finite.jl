using GLLVModels, Test, Random
import Distributions

# A NaN or Inf in `β_init` reached the SVD of the warm-start matrix as a raw LAPACK error
# (`ArgumentError: invalid argument #4 to LAPACK call`, or a `LAPACKException`). A NaN or Inf
# in `Λ_init` put every objective evaluation on the failure sentinel, so the call returned
# the start with `loglik = -Inf`, `converged = false` and no message. The three grouped
# fitters that take start values now refuse both before fitting.
@testset "grouped fitters refuse non-finite β_init / Λ_init" begin
    rng = MersenneTwister(20261215)
    p, n = 4, 30
    η = [1.5, 0.5, 1.5, 0.2] .+ [0.8, -0.5, 0.4, 0.3] * randn(rng, n)'
    μ = exp.(η)
    Yc = [rand(rng, Distributions.NegativeBinomial(3.0, 3.0 / (3.0 + μ[t, i]))) for t in 1:p, i in 1:n]
    pr = 1 ./ (1 .+ exp.(-(η .- 1.5)))
    Yb = [clamp(rand(rng, Distributions.Beta(pr[t, i] * 8, (1 - pr[t, i]) * 8)), 1e-4, 1 - 1e-4)
          for t in 1:p, i in 1:n]
    g = [1, 1, 2, 2]
    fitters = (("fit_nb_gllvm_grouped", fit_nb_gllvm_grouped, Yc),
               ("fit_nb1_gllvm_grouped", GLLVModels.fit_nb1_gllvm_grouped, Yc),
               ("fit_beta_gllvm_grouped", fit_beta_gllvm_grouped, Yb))
    function refused(f, needle)
        err = try
            f()
        catch e
            e
        end
        @test err isa ArgumentError
        err isa ArgumentError && @test occursin(needle, err.msg)
    end
    for (name, fitter, Y) in fitters
        @testset "$name" begin
            for bad in (NaN, Inf, -Inf)
                b = zeros(p); b[3] = bad
                refused(() -> fitter(Y; K = 1, group = g, β_init = b, iterations = 3),
                        "$name: β_init must be finite; got $bad at index 3")
                L = fill(0.1, p, 1); L[2, 1] = bad
                refused(() -> fitter(Y; K = 1, group = g, Λ_init = L, iterations = 3),
                        "$name: Λ_init must be finite; got $bad at (row, column) = (2, 1)")
            end
            # finite start values are used as before
            f0 = fitter(Y; K = 1, group = g, β_init = zeros(p), Λ_init = fill(0.1, p, 1))
            @test isfinite(f0.loglik)
        end
    end
    # every start of a multi-start NB2 fit sees the same check
    b = zeros(p); b[1] = NaN
    refused(() -> fit_nb_gllvm_grouped(Yc; K = 1, group = g, β_init = b, n_init = 2, iterations = 3),
            "fit_nb_gllvm_grouped: β_init must be finite")
    # The Gamma and Tweedie fitters take `Λ_init` only. With `n_init = 2` a NaN start was
    # dropped without a message and the second start returned.
    for (name, fitter) in (("fit_gamma_gllvm_grouped", fit_gamma_gllvm_grouped),
                           ("fit_tweedie_gllvm_grouped", GLLVModels.fit_tweedie_gllvm_grouped))
        for bad in (NaN, Inf, -Inf), n_init in (1, 2)
            L = fill(0.1, p, 1); L[2, 1] = bad
            refused(() -> fitter(Yc .+ 0.5; K = 1, group = g, Λ_init = L, n_init = n_init, iterations = 3),
                    "$name: Λ_init must be finite; got $bad at (row, column) = (2, 1)")
        end
        @test isfinite(fitter(Yc .+ 0.5; K = 1, group = g, Λ_init = fill(0.1, p, 1)).loglik)
    end
end
