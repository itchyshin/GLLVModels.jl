using GLLVModels, Random, Test

@testset "issue #1243 delta-lognormal tiny positive y" begin
    G = GLLVModels
    rng = MersenneTwister(1)
    p, n = 6, 60
    z = randn(rng, n)
    λ = 0.5 .+ 0.4 .* rand(rng, p)
    b = 0.3 .* randn(rng, p)
    η = [b[j] + λ[j] * z[i] for j in 1:p, i in 1:n]
    Y = [rand(rng) < 0.25 ? 0.0 : exp(η[j, i] + 0.8 * randn(rng)) for j in 1:p, i in 1:n]
    pos = findall(>(0), Y)
    for v in (1e-50, 1e-200, 1e-300)
        Y2 = copy(Y)
        Y2[pos[[5, 17, 29]]] .= v
        r = fit_gllvm(Y2; family = G.DeltaLogNormal(), K = 1, iterations = 300)
        @test isfinite(r.loglik)
        @test r.iterations > 0
    end
end

@testset "delta-lognormal PPCA warm-start guards" begin
    @testset "constant tiny row does not erase the PPCA warm start" begin
        # A constant 1e-300 row is already centered on the log scale (residual 0).
        # Flooring log(y) and then subtracting the unclipped mean turns that row into
        # a constant residual of about 663, so it takes the leading singular vector
        # and the finiteness guard drops every loading, including the real signal.
        rng = MersenneTwister(11)
        p, n = 4, 30
        z = randn(rng, n)
        Y = zeros(p, n)
        for t in 1:(p - 1), j in 1:n
            Y[t, j] = exp(0.2 * randn(rng) + 0.8 * z[j])
        end
        Y[p, :] .= 1e-300
        fit = fit_delta_lognormal_gllvm(Y; K = 1, iterations = 0)
        @test maximum(abs, view(fit.Λc, 1:(p - 1), :)) > 0.5
        @test maximum(abs, view(fit.Λc, p, :)) < 1e-8
    end

    @testset "finiteness guard uses the dispersion Optim starts from" begin
        # Species 1 has two very different positive values and is absent elsewhere,
        # so its own sdlog is large while the pooled sdlog stays moderate. Every
        # log(y) is above the PPCA floor. The pooled start is non-finite and the
        # per-species start is finite, so :species must keep the PPCA loadings and
        # :shared must still drop them.
        p, n = 4, 30
        Y = zeros(p, n)
        for t in 2:p, j in 1:n
            Y[t, j] = exp(0.4 * sin(2π * j / n + t))
        end
        Y[1, :] .= 0.0
        Y[1, 1] = 1.0
        Y[1, 2] = exp(40.0)
        fit_species = fit_delta_lognormal_gllvm(Y; K = 1, iterations = 0, disp_group = :species)
        fit_shared = fit_delta_lognormal_gllvm(Y; K = 1, iterations = 0, disp_group = :shared)
        @test maximum(abs, fit_species.Λc) > 1
        @test maximum(abs, fit_shared.Λc) < 1e-8
    end
end