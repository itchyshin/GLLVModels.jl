using Test, GLLVModels, Random
const G = GLLVModels

# D1 (f8-12, decided 15 Dec): MixedFamilyFit stores the Binomial trial counts `N`, and
# predict / getLV / link_residual / correlation default to them. Before, a call without
# `N` silently assumed one trial per cell.
@testset "MixedFamilyFit stores N and post-fit calls default to it (D1)" begin
    Random.seed!(1215)
    p, n = 4, 60
    z = randn(n)
    N10 = fill(10, p, n)
    Y = Matrix{Float64}(undef, p, n)
    for s in 1:n
        Y[1, s] = 0.5 + 0.8z[s] + 0.5randn()                       # Normal
        Y[2, s] = rand(G.Poisson(exp(0.3 + 0.5z[s])))              # Poisson
        Y[3, s] = rand(G.Binomial(10, 1 / (1 + exp(-(0.2 + 0.9z[s])))))   # Binomial, N = 10
        Y[4, s] = rand(G.Poisson(exp(0.1 - 0.4z[s])))              # Poisson
    end
    fams = [G.Normal(), G.Poisson(), G.Binomial(), G.Poisson()]
    fit = fit_mixed_gllvm(Y; families = fams, K = 1, N = N10)

    @test fit.N == N10
    @test fit.N isa Matrix{Int}

    @testset "default equals explicit N" begin
        @test predict(fit, Y) == predict(fit, Y; N = N10)
        @test predict(fit, Y; type = :link) == predict(fit, Y; type = :link, N = N10)
        @test getLV(fit, Y) == getLV(fit, Y; N = N10)
        @test link_residual(fit, Y) == link_residual(fit, Y; N = N10)
        @test correlation(fit, Y) == correlation(fit, Y; N = N10)
        @test sigma_y_site(fit, Y) == sigma_y_site(fit, Y; N = N10)
        @test communality(fit, Y) == communality(fit, Y; N = N10)
    end

    @testset "explicit N still wins" begin
        N1 = ones(Int, p, n)
        @test predict(fit, Y; N = N1)[3, :] != predict(fit, Y)[3, :]
        @test link_residual(fit, Y; N = N1) != link_residual(fit, Y)
    end

    @testset "site-count mismatch without N is an error" begin
        Ysub = Y[:, 1:20]
        @test_throws ArgumentError predict(fit, Ysub)
        @test_throws ArgumentError getLV(fit, Ysub)
        @test_throws ArgumentError link_residual(fit, Ysub)
        @test_throws ArgumentError correlation(fit, Ysub)
        err = try; predict(fit, Ysub); catch e; e; end
        @test occursin("N", err.msg) && occursin("20", err.msg)
        @test size(predict(fit, Ysub; N = N10[:, 1:20])) == (p, 20)
    end

    @testset "fit without N, and old-arity constructors" begin
        Y1 = copy(Y); Y1[3, :] .= Y[3, :] .> 5            # Bernoulli version of the Binomial trait
        fit1 = fit_mixed_gllvm(Y1; families = fams, K = 1)
        @test fit1.N === nothing
        @test predict(fit1, Y1) == predict(fit1, Y1; N = ones(Int, p, n))
        @test predict(fit1, Y1[:, 1:20]) == predict(fit1, Y1[:, 1:20]; N = ones(Int, p, 20))
        f = fit
        args11 = (f.β, f.Λ, f.families, f.links, f.dispersion, f.disp_index, f.n_disp,
                  f.link, f.loglik, f.converged, f.iterations)
        f11 = G.MixedFamilyFit(args11...)
        f12 = G.MixedFamilyFit(args11..., f.offset)
        @test f11.N === nothing && f11.offset === nothing
        @test f12.N === nothing
        @test f12.β == f.β
        @test G.MixedFamilyFit(args11..., f.offset, f.N).N == N10
    end
end
