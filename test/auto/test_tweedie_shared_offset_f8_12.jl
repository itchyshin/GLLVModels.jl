# `fit_gllvm(Y; family = TweedieED(...), K, offset)` without `disp_group` routes to the
# shared-dispersion `fit_tweedie_gllvm`, which has no `offset` keyword. TweedieED is not
# on the front door's offset-unsupported list (its per-species route does take one), so
# the offset passed every check and the call ended in a raw MethodError.
using Test
using GLLVModels
using Random

@testset "shared-dispersion Tweedie refuses an offset with an ArgumentError" begin
    G = GLLVModels
    rng = Xoshiro(3)
    p, n = 4, 30
    z = randn(rng, n)
    Y = [rand(rng) < 0.3 ? 0.0 : exp(0.4 + 0.3 * z[s] + 0.4 * randn(rng)) for t in 1:p, s in 1:n]
    fam = G.TweedieED(1.0, 1.5)
    for off in (0.5, fill(0.1, 1, n), fill(0.1, p, n))
        err = try
            fit_gllvm(Y; family = fam, K = 1, offset = off, iterations = 2); nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test err isa ArgumentError && occursin("offset is not supported", err.msg) &&
              occursin("shared-dispersion Tweedie", err.msg)
    end
    # `offset = nothing` is no offset, and the per-species route still takes one.
    @test fit_gllvm(Y; family = fam, K = 1, offset = nothing, iterations = 2) isa G.TweedieFit
    sp = fit_gllvm(Y; family = fam, K = 1, disp_group = :species, offset = fill(0.1, p, n), iterations = 2)
    @test sp isa G.TweedieGroupedFit
end
