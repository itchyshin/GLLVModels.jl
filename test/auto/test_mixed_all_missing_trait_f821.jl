using GLLVModels, Test, Random, Distributions

# fit_mixed_gllvm reads `missing` cells as unobserved (NA-aware FIML). A trait whose cells are
# all `missing` has no data for its intercept, loading or dispersion. The fit used to return
# converged = true with that trait's intercept and loading at their start value (0) and still
# count them in dof. The Laplace and VA fitters refuse such a trait (#1134); so does this one now.
@testset "fit_mixed_gllvm: a trait with no observed cell is refused" begin
    rng = MersenneTwister(1214)
    p, n = 4, 50
    z = randn(rng, n)
    Y = Matrix{Union{Missing, Float64}}(undef, p, n)
    for s in 1:n
        Y[1, s] = 0.3 + 0.6 * z[s] + 0.5 * randn(rng)
        Y[2, s] = rand(rng, Poisson(exp(0.5 + 0.4 * z[s])))
        Y[3, s] = rand(rng) < 1 / (1 + exp(-0.5 * z[s])) ? 1.0 : 0.0
        Y[4, s] = rand(rng, Gamma(3.0, exp(0.2 - 0.3 * z[s]) / 3))
    end
    fams = Any[Normal(), Poisson(), Binomial(), Gamma()]

    for t in (2, 4)
        Yt = copy(Y); Yt[t, :] .= missing
        err = try
            fit_mixed_gllvm(Yt; families = fams, K = 1); nothing
        catch e
            e
        end
        @test err isa ArgumentError
        msg = err === nothing ? "" : sprint(showerror, err)
        @test occursin("trait $t", msg)
        @test occursin("no observed cell", msg)
        # the unified entry point takes the same route
        @test_throws ArgumentError fit_gllvm(Yt; family = fams, K = 1)
    end

    # scattered missing cells, and a site with no observed cell, are still fitted
    Ys = copy(Y); Ys[2, 5] = missing; Ys[4, 17] = missing; Ys[:, 9] .= missing
    f = fit_mixed_gllvm(Ys; families = fams, K = 1)
    @test f isa MixedFamilyFit
    @test isfinite(f.loglik)
    @test all(!iszero, f.β)

    # a complete matrix is untouched (bit-identical with and without the Union eltype)
    Yc = Float64.(Y)
    fa = fit_mixed_gllvm(Yc; families = fams, K = 1)
    fb = fit_mixed_gllvm(Y; families = fams, K = 1)
    @test fa.loglik === fb.loglik
    @test fa.β == fb.β
end
