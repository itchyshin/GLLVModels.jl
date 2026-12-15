# fit_spde_latent_gllvm builds its warm start from linkfun(link, y) for every family
# without a `_ws_mean` method. A zero response under the log link (NB1, generalised
# Poisson, Tweedie: the usual case for count and biomass data) started at -Inf, the SVD of
# the centred start matrix received NaN, and on main the call stopped with
# "ArgumentError: invalid argument #4 to LAPACK call". The same data shifted away from
# zero fitted. A boundary cell now starts at the smallest finite link-scale value of its
# trait; finite cells are untouched.
using GLLVModels, Test, Random, Distributions

@testset "SPDE latent warm start with responses on the link boundary (f8-15-1214)" begin
    rng = Xoshiro(3)
    p, M = 3, 40
    locs = rand(rng, M, 2)
    nodes, tris = spde_mesh_grid(locs; nx = 6, ny = 6)
    Y = Float64.(rand(rng, Poisson(1.2), p, M))
    @test count(iszero, Y) > 10
    Yt = Y .* rand(rng, p, M)                      # continuous amounts with exact zeros
    log_link = GLLVModels.LogLink()

    @testset "$name with zero responses" for (name, fam, Yd) in (
            ("GeneralizedPoisson1", GLLVModels.GeneralizedPoisson1(0.1), Y),
            ("NB1", GLLVModels.NB1(1.0), Y),
            ("TweedieED", GLLVModels.TweedieED(1.0, 1.5), Yt))
        # main: ArgumentError("invalid argument #4 to LAPACK call")
        f = fit_spde_latent_gllvm(Yd, nodes, tris, locs; family = fam, link = log_link,
                                  iterations = 60)
        @test f isa SPDELatentFit
        @test isfinite(f.loglik)
        @test all(isfinite, f.β) && all(isfinite, f.Λ)
        @test isfinite(f.κ) && isfinite(f.τ)
        # the fitted intercepts sit near the log of the trait means (no runaway start)
        @test all(abs.(f.β .- log.(vec(sum(Yd; dims = 2)) ./ M)) .< 1.5)
        Z = GLLVModels.getLV(f, Yd, locs)
        @test size(Z) == (M, 1) && all(isfinite, Z)
    end

    @testset "_spde_finite_start!" begin
        Zf = [0.3 -1.2 2.0; 1.0 0.0 -0.5]
        @test GLLVModels._spde_finite_start!(copy(Zf)) == Zf           # finite: untouched
        Z = [-Inf 0.5 2.0 NaN; 1.0 Inf -3.0 0.0; -Inf -Inf NaN Inf]
        GLLVModels._spde_finite_start!(Z)
        @test Z[1, :] == [0.5, 0.5, 2.0, 0.5]
        @test Z[2, :] == [1.0, 1.0, -3.0, 0.0]
        @test Z[3, :] == [0.0, 0.0, 0.0, 0.0]
    end

    @testset "families with their own start are unchanged" begin
        # Poisson and NegativeBinomial start at log(y + 0.5): never on the boundary.
        f = fit_spde_latent_gllvm(Y, nodes, tris, locs; iterations = 5)
        @test f isa SPDELatentFit && isfinite(f.loglik)
        g = fit_spde_latent_gllvm(Y .+ 1, nodes, tris, locs; family = GLLVModels.NB1(1.0),
                                  link = log_link, iterations = 60)
        @test isfinite(g.loglik)
    end
end
