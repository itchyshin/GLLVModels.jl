# refs #1291: per-column mixed-family fit_gllvm must refuse Bool for K / num_lv.
using Test, GLLVModels, Random, Distributions

function _pbk1291_small_Y(rng)
    p, n = 3, 20
    Y = Matrix{Float64}(undef, p, n)
    for j in 1:n, t in 1:p
        Y[t, j] = rand(rng, Poisson(exp(0.1 * t)))
    end
    fams = fill(Poisson(), p)
    return Y, fams
end

function _pbk1291_catch(f)
    try
        f()
        return nothing
    catch e
        return e
    end
end

@testset "refs #1291 per-column Bool K / num_lv" begin
    rng = MersenneTwister(1291)
    Y, fams = _pbk1291_small_Y(rng)

    for (label, kw) in (
        ("K=true", (; K = true)),
        ("K=false", (; K = false)),
        ("num_lv=true", (; num_lv = true)),
        ("num_lv=false", (; num_lv = false)),
    )
        @testset "$label" begin
            err = _pbk1291_catch(() -> fit_gllvm(Y; family = fams, kw...))
            @test err isa ArgumentError
            msg = sprint(showerror, err)
            @test occursin("K must be a non-negative integer", msg)
            @test occursin("Bool", msg)
        end
    end

    # heterogeneous families use the same entry point
    fams2 = Any[Poisson(), Binomial(), Poisson()]
    @test_throws ArgumentError fit_gllvm(Y; family = fams2, K = true)
end