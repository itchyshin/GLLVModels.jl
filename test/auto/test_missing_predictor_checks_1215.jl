using GLLVModels, Test, Random, Distributions, LinearAlgebra

# Input checks in the missing-predictor fitters. Each of these used to return logLik = -Inf with
# converged = false and no message (a single observed x, a non-finite x or Z), raise a raw error
# (a single observed x or a missing or NaN response in fit_gaussian_mi_phylo, K > p in
# fit_gllvm_mi) or run on a bad matrix (a non-symmetric A in fit_gaussian_mi_phylo).
@testset "missing-predictor fitters: input checks" begin
    rng = MersenneTwister(1215)
    p, n = 6, 40
    Λ = reshape([0.8, -0.5, 0.6, 0.4, -0.7, 0.5], p, 1)
    z = randn(rng, n)
    x = randn(rng, n)
    y = 1.0 .+ Λ * z' .+ 0.4 .* randn(rng, p, n) .+ 0.5 .* x'
    xm = Union{Missing,Float64}[x...]; xm[[3, 9, 17]] .= missing
    Z = randn(rng, n, 1)

    msg(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : "other: $(typeof(e))" end

    # --- fit_gaussian_mi_fiml
    one_obs = Union{Missing,Float64}[missing for _ in 1:n]; one_obs[5] = 0.3
    @test occursin("single observed", msg(() -> fit_gaussian_mi_fiml(y, one_obs; K = 1)))
    xinf = copy(xm); xinf[4] = Inf
    @test occursin("x[4]", msg(() -> fit_gaussian_mi_fiml(y, xinf; K = 1)))
    Zinf = copy(Z); Zinf[7, 1] = Inf
    @test occursin("Z[7, 1]", msg(() -> fit_gaussian_mi_fiml(y, xm; K = 1, Z = Zinf)))
    Znan = copy(Z); Znan[2, 1] = NaN
    @test occursin("Z[2, 1]", msg(() -> fit_gaussian_mi_fiml(y, xm; K = 1, Z = Znan)))
    @test isfinite(fit_gaussian_mi_fiml(y, xm; K = 1, Z = Z).logLik)

    # --- fit_gaussian_mi_phylo (x is species-level, length p)
    A = Matrix(1.0I, p, p) .+ 0.3 .* (ones(p, p) - I)
    xs = Union{Missing,Float64}[randn(rng, p)...]; xs[2] = missing
    xs1 = Union{Missing,Float64}[missing for _ in 1:p]; xs1[1] = 0.2
    @test occursin("single observed", msg(() -> fit_gaussian_mi_phylo(y, xs1, A; K = 1)))
    xsinf = copy(xs); xsinf[3] = -Inf
    @test occursin("x[3]", msg(() -> fit_gaussian_mi_phylo(y, xsinf, A; K = 1)))
    ymiss = Matrix{Union{Missing,Float64}}(y); ymiss[2, 5] = missing
    @test occursin("y[2, 5]", msg(() -> fit_gaussian_mi_phylo(ymiss, xs, A; K = 1)))
    ynan = copy(y); ynan[3, 8] = NaN
    @test occursin("y[3, 8]", msg(() -> fit_gaussian_mi_phylo(ynan, xs, A; K = 1)))
    Aasym = copy(A); Aasym[1, 2] = 0.9
    @test occursin("symmetric", msg(() -> fit_gaussian_mi_phylo(y, xs, Aasym; K = 1)))
    fA = fit_gaussian_mi_phylo(y, xs, A; K = 1)
    @test isfinite(fA.logLik)
    # rounding asymmetry (1e-6 relative) is accepted and leaves the fit unchanged; 1e-4 is refused
    Around = copy(A); Around[1, 2] += 1e-6
    @test fit_gaussian_mi_phylo(y, xs, Around; K = 1).logLik ≈ fA.logLik atol = 1e-4
    Afar = copy(A); Afar[1, 2] += 1e-4
    @test occursin("symmetric", msg(() -> fit_gaussian_mi_phylo(y, xs, Afar; K = 1)))

    # --- fit_gllvm_mi and fit_gllvm_mi_multi
    Yc = rand.(rng, Poisson.(exp.(0.5 .+ 0.3 .* Λ * z' .+ 0.2 .* x')))
    @test occursin("single observed", msg(() -> fit_gllvm_mi(Poisson(), Yc, one_obs; K = 1)))
    @test occursin("x[4]", msg(() -> fit_gllvm_mi(Poisson(), Yc, xinf; K = 1)))
    @test occursin("K", msg(() -> fit_gllvm_mi(Poisson(), Yc, xm; K = p + 1)))
    X2 = Matrix{Union{Missing,Float64}}(hcat(xm, randn(rng, n)))
    X2one = copy(X2); X2one[:, 2] .= missing; X2one[6, 2] = 1.0
    @test occursin("single observed", msg(() -> fit_gllvm_mi_multi(Poisson(), Yc, X2one; K = 1)))
    X2inf = copy(X2); X2inf[8, 2] = Inf
    @test occursin("X[8, 2]", msg(() -> fit_gllvm_mi_multi(Poisson(), Yc, X2inf; K = 1)))
    @test isfinite(fit_gllvm_mi(Poisson(), Yc, xm; K = 1).logLik)
end
