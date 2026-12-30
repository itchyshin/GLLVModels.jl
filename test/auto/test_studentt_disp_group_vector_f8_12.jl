# fit_gllvm(Y; family = StudentTFamily(nu), disp_group = <integer vector>).
#
# The front door accepts an integer grouping vector for `disp_group`, and the NB2, NB1,
# Gamma, Beta and Tweedie routes fit one dispersion per group. The Student-t route
# dropped the vector and fitted one scale per trait: `disp_group = [1, 1, 1, 2, 2, 2]`
# returned six scales, bit-identical to `disp_group = :species`, with no message.
# No Student-t fitter has grouped scales, so the vector is now refused; a vector of p
# distinct labels (one group per trait) still means `:species`.
using Test, Random
using GLLVModels

@testset "fit_gllvm StudentTFamily: disp_group vector is not silently dropped (f8-12)" begin
    G = GLLVModels
    rng = MersenneTwister(20261214)
    p, n = 6, 80
    Y = randn(rng, p, n) .* [0.1, 0.1, 0.1, 2.0, 2.0, 2.0] .+ 1.0
    fam = G.StudentTFamily(5.0)
    kw = (; K = 1)

    fs = fit_gllvm(Y; family = fam, disp_group = :species, kw...)
    @test length(fs.σ) == p

    # Two groups of three traits: refused, with a message that names the family.
    for grp in ([1, 1, 1, 2, 2, 2], fill(1, p), [1, 2, 3, 4, 5, 5])
        err = try
            fit_gllvm(Y; family = fam, disp_group = grp, kw...)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        err isa ArgumentError && @test occursin("StudentTFamily", err.msg)
        err isa ArgumentError && @test occursin("disp_group", err.msg)
    end
    # Wrong length: refused too (it used to be dropped as well).
    @test_throws ArgumentError fit_gllvm(Y; family = fam, disp_group = [1, 2, 3], kw...)

    # One group per trait, in any labelling, is the per-trait fit.
    for grp in (collect(1:p), [6, 5, 4, 3, 2, 1], [10, 20, 30, 40, 50, 60])
        fg = fit_gllvm(Y; family = fam, disp_group = grp, kw...)
        @test fg.loglik == fs.loglik
        @test fg.σ == fs.σ
    end

    # Estimated degrees of freedom take the same route.
    @test_throws ArgumentError fit_gllvm(Y; family = G.StudentTFamily(nothing),
                                         disp_group = [1, 1, 1, 2, 2, 2], kw...)
end
