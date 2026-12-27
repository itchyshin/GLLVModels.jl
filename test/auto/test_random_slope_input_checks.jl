# Random-slope fitters: non-finite or out-of-support inputs are named ArgumentErrors.
#
# fit_poisson_random_slope had no input check: a NaN, Inf or fractional count stopped at
# `Integer.(Y)` with a raw InexactError; a negative count, or a NaN / Inf in the slope
# design `Z`, made the guarded objective 1e12 everywhere, so the fit came back
# `loglik = -Inf, converged = false` with no message. fit_gaussian_random_slope had the same
# `Z` gap and reported a NaN response as LAPACK's "matrix contains Infs or NaNs".
using Test, Random, GLLVModels

@testset "random-slope fitters check Y and Z" begin
    rng = MersenneTwister(5)
    p, L, r = 3, 10, 4
    n = L * r
    g = repeat(1:L, inner = r)
    Z = randn(rng, n, 1)
    y = randn(rng, p, L)[:, g] .+ 0.5 .* randn(rng, p, n)
    Yc = Float64.(round.(Int, exp.(0.4 .* y .+ 0.5)))
    bad(A, v, at) = (B = Matrix{Float64}(A); B[at...] = v; B)
    msg(f) = try f(); "" catch e; e isa ArgumentError ? sprint(showerror, e) : "not an ArgumentError: $(typeof(e))" end

    @testset "Poisson: response support" begin
        for v in (NaN, Inf, -Inf, 2.5, -1.0)
            m = msg(() -> fit_poisson_random_slope(bad(Yc, v, (2, 3)), g, Z; K = 1))
            @test occursin("fit_poisson_random_slope: Y[2, 3] = $v", m)
            @test occursin("Poisson support", m)
        end
    end
    @testset "slope design Z" begin
        Zm = Matrix{Union{Missing, Float64}}(Z); Zm[3, 1] = missing
        for (name, f) in (("fit_poisson_random_slope", Zb -> fit_poisson_random_slope(Yc, g, Zb; K = 1)),
                          ("fit_gaussian_random_slope", Zb -> fit_gaussian_random_slope(y, g, Zb; K = 1)))
            for v in (NaN, Inf)
                m = msg(() -> f(bad(Z, v, (3, 1))))
                @test occursin("$name: Z[3, 1] = $v", m)
                @test occursin("not a finite number", m)
            end
            @test occursin("$name: Z[3, 1] = missing", msg(() -> f(Zm)))
        end
    end
    @testset "Gaussian: response" begin
        for (v, kind) in ((NaN, "NaN"), (Inf, "Inf"))
            m = msg(() -> fit_gaussian_random_slope(bad(y, v, (2, 3)), g, Z; K = 1))
            @test occursin("fit_gaussian_random_slope does not accept $kind in `Y`", m)
            @test occursin("(2, 3)", m)
        end
    end
    @testset "valid inputs still fit" begin
        fp = fit_poisson_random_slope(Yc, g, Z; K = 1)
        @test fp.converged && isfinite(fp.loglik)
        @test fit_poisson_random_slope(Int.(Yc), g, Z; K = 1).loglik ≈ fp.loglik rtol = 1e-10
        fg = fit_gaussian_random_slope(y, g, Z; K = 1)
        @test fg.converged && isfinite(fg.loglik)
    end
end
