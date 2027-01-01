using GLLVModels, Test, Random, LinearAlgebra, Distributions

# G4 ruling (15 Dec 2026): binomial trial counts `N` and group ids may be whole-valued reals;
# `missing` / NaN trials are ignored at unobserved cells; a bad value at an observed cell is a
# named ArgumentError. On origin/main every call below that passes a Float / missing `N` or a
# Float `group` is a raw TypeError.

function _tr_data(; p = 4, n = 40, seed = 1215)
    rng = MersenneTwister(seed)
    N = rand(rng, 3:8, p, n)
    Z = randn(rng, n)
    Y = [sum(rand(rng) < 1 / (1 + exp(-(0.3 * (t - 2) + 0.8 * Z[i]))) for _ in 1:N[t, i]) for t in 1:p, i in 1:n]
    return Y, N
end

@testset "trials N given as reals (G4, 1215)" begin
    Y, N = _tr_data()
    Nf = Float64.(N)
    fi = fit_binomial_gllvm(Y; K = 1, N = N)
    ff = fit_binomial_gllvm(Y; K = 1, N = Nf)
    @test abs(ff.loglik - fi.loglik) < 1e-10
    @test fi.Λ ≈ ff.Λ atol = 1e-10

    gi = fit_gllvm(Y; family = Binomial(), K = 1, N = N)
    gf = fit_gllvm(Y; family = Binomial(), K = 1, N = Nf)
    @test abs(gf.loglik - gi.loglik) < 1e-10

    vi = fit_binomial_gllvm_va(Y; K = 1, N = N, iterations = 60)
    vf = fit_binomial_gllvm_va(Y; K = 1, N = Nf, iterations = 60)
    @test abs(vf.loglik - vi.loglik) < 1e-10

    # post-fit methods with the same keyword
    @test getLV(fi, Y; N = Nf) == getLV(fi, Y; N = N)
    @test predict(fi, Y; N = Nf) == predict(fi, Y; N = N)
    @test residuals(fi, Y; N = Nf, type = :pearson) == residuals(fi, Y; N = N, type = :pearson)
    @test latent_score_sd(fi, Y; N = Nf) == latent_score_sd(fi, Y; N = N)

    # a non-whole, negative, NaN or missing count at an observed cell: named ArgumentError
    for bad in (5.5, -1.0, NaN, Inf, missing)
        Nb = Matrix{Union{Missing, Float64}}(Nf)
        Nb[2, 3] = bad
        e = try fit_binomial_gllvm(Y; K = 1, N = Nb); nothing catch err; err end
        @test e isa ArgumentError
        @test occursin("N[2, 3]", e.msg) && occursin("whole number", e.msg)
    end
    Nb = copy(Nf); Nb[1, 1] = 5.5
    @test_throws ArgumentError fit_binomial_gllvm_va(Y; K = 1, N = Nb)
    @test_throws ArgumentError fit_gllvm(Y; family = Binomial(), K = 1, N = Nb)
    @test_throws ArgumentError predict(fi, Y; N = Nb)
    Nb[1, 1] = 1e30
    @test_throws ArgumentError fit_binomial_gllvm(Y; K = 1, N = Nb)
end

@testset "missing / NaN trials at unobserved cells are ignored (G4, 1215)" begin
    Y, N = _tr_data()
    mask = trues(size(Y)); mask[1, 2] = false; mask[3, 5] = false; mask[4, 9] = false
    N0 = copy(N); N0[.!mask] .= 0                       # Int N with any value at masked cells
    Nn = Float64.(N); Nn[.!mask] .= NaN
    Nm = Matrix{Union{Missing, Int}}(N); Nm[.!mask] .= missing
    ref = fit_binomial_gllvm(Y; K = 1, N = N0, mask = mask)
    for Nx in (Nn, Nm)
        f = fit_binomial_gllvm(Y; K = 1, N = Nx, mask = mask)
        @test abs(f.loglik - ref.loglik) < 1e-10
        g = fit_gllvm(Y; family = Binomial(), K = 1, N = Nx, mask = mask)
        @test abs(g.loglik - ref.loglik) < 1e-10
        @test getLV(ref, Y; N = Nx, mask = mask) ≈ getLV(ref, Y; N = N0, mask = mask) atol = 1e-12
    end
    v0 = fit_binomial_gllvm_va(Y; K = 1, N = N0, mask = mask, iterations = 60)
    vn = fit_binomial_gllvm_va(Y; K = 1, N = Nn, mask = mask, iterations = 60)
    @test abs(vn.loglik - v0.loglik) < 1e-10

    # `missing` in Y marks the cell unobserved too
    Ym = Matrix{Union{Missing, Int}}(Y); Ym[.!mask] .= missing
    fm = fit_binomial_gllvm(Ym; K = 1, N = Nn)
    @test abs(fm.loglik - ref.loglik) < 1e-10
    # NaN at an observed cell stays an error
    Nobs = copy(Nn); Nobs[2, 2] = NaN
    @test_throws ArgumentError fit_binomial_gllvm(Y; K = 1, N = Nobs, mask = mask)
end

@testset "group ids given as whole-valued reals (G4, 1215)" begin
    rng = MersenneTwister(77)
    p, n = 4, 40
    Y = [rand(rng, 0:6) + (t > 2 ? 3 : 0) for t in 1:p, i in 1:n]
    gi = [1, 1, 2, 2]; gf = [1.0, 1.0, 2.0, 2.0]
    for fitter in (fit_nb_gllvm_grouped, fit_nb1_gllvm_grouped)
        a = fitter(Y; K = 1, group = gi, iterations = 40)
        b = fitter(Y; K = 1, group = gf, iterations = 40)
        @test abs(a.loglik - b.loglik) < 1e-10
        @test b.group == a.group
        @test_throws ArgumentError fitter(Y; K = 1, group = [1.0, 1.5, 2.0, 2.0])
        @test_throws ArgumentError fitter(Y; K = 1, group = [1.0, NaN, 2.0, 2.0])
    end
    e = try fit_nb_gllvm_grouped(Y; K = 1, group = [1.0, 1.5, 2.0, 2.0]); nothing catch err; err end
    @test e isa ArgumentError && occursin("group[2] = 1.5", e.msg)

    Yg = Float64.(Y) .+ 0.5
    a = fit_gamma_gllvm_grouped(Yg; K = 1, group = gi, iterations = 40)
    b = fit_gamma_gllvm_grouped(Yg; K = 1, group = gf, iterations = 40)
    @test abs(a.loglik - b.loglik) < 1e-10

    # fit_gllvm(...; disp_group = Float64[...])
    c = fit_gllvm(Y; family = NegativeBinomial(), K = 1, disp_group = gi, iterations = 40)
    d = fit_gllvm(Y; family = NegativeBinomial(), K = 1, disp_group = gf, iterations = 40)
    @test abs(c.loglik - d.loglik) < 1e-10
    @test_throws ArgumentError fit_gllvm(Y; family = NegativeBinomial(), K = 1,
                                         disp_group = [1.0, 1.5, 2.0, 2.0])
end

# The AGHQ route reads `N` itself: a whole-valued real matrix gives the integer fit, and a cell
# that is not observed keeps its unknown count (`NaN`), which `simulate` draws as zero trials.
@testset "fit_binomial_gllvm with aghq: real N and unknown trials at unobserved cells" begin
    rng = Xoshiro(3); p, n = 4, 40
    N = rand(rng, 2:6, p, n)
    eta = [0.0, -0.5, -0.8, 0.5] .+ [0.8, -0.5, 0.6, 0.3] * transpose(randn(rng, n))
    Y = [rand(rng, Binomial(N[t, s], 1 / (1 + exp(-eta[t, s])))) for t in 1:p, s in 1:n]
    m = trues(p, n); m[2, 7] = false
    Nr = Float64.(N); Nr[2, 7] = NaN
    a = fit_binomial_gllvm(Y; K = 1, N = N, mask = m, aghq = 5)
    b = fit_binomial_gllvm(Y; K = 1, N = Nr, mask = m, aghq = 5)
    @test b.integration.actual === :aghq
    @test b.loglik == a.loglik
    @test isnan(b.integration.data.trials[2, 7])
    @test simulate(b, n; rng = Xoshiro(1))[2, 7] == 0
end
