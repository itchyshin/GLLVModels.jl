using Test, GLLVModels, Random, LinearAlgebra, SparseArrays

# #1147: NaN or Inf in `Y` on the fitters that take no `mask` is an ArgumentError naming the
# fitter and the first cell. `em_fit_phylo`, `em_fit_phylo_squarem` and `fit_twolevel_gaussian`
# passed on LinearAlgebra's "matrix contains Infs or NaNs"; `fit_coevolution_gaussian` spoke of a
# response with no variation; `fit_lognormal_gllvm` named the inner Gaussian fitter and cell
# [1, 1]; `fit_precision_multivariate` and `fit_grouped_gaussian` named no cell.
@testset "NaN or Inf in Y names the fitter and the cell (#1147)" begin
    rng = MersenneTwister(21)
    p, n = 6, 40
    Y = 0.8 .* randn(rng, p, 1) * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n)
    Ypos = exp.(0.3 .* Y)
    Ydz = copy(Ypos); Ydz[rand(rng, p, n) .< 0.25] .= 0.0
    Xc = randn(rng, p, n, 1)
    S = let A = randn(rng, p, p); M = A * A' ./ p + I; M ./ maximum(diag(M)); end
    Kstar = let A = randn(rng, n, n); A * A' ./ n + I; end
    A20 = let A = randn(rng, 20, 20); A * A' ./ 20 + I; end
    ind = repeat(1:(n ÷ 2), inner = 2)
    grp = repeat(1:8, outer = 5)
    Zr = randn(rng, n, 1)
    pp = PrecisionPhy(GLLVModels.random_balanced_tree(p; branch_length = 0.4))
    sid = repeat(1:p, outer = 7)[1:n]
    term = [GroupingTerm(:unit; mode = :latent, rank = 1)]
    unit = repeat(1:20, inner = 2)

    cases = (
        ("em_fa", Y, y -> em_fa(y, 1)),
        ("em_fit_phylo", Y, y -> em_fit_phylo(y, 1, S)),
        ("em_fit_phylo_squarem", Y, y -> em_fit_phylo_squarem(y, 1, S)),
        ("fit_gaussian_reml", Y, y -> fit_gaussian_reml(y, Xc; K = 1)),
        ("fit_twolevel_gaussian", Y, y -> fit_twolevel_gaussian(y, ind; K_B = 1, K_W = 1)),
        ("fit_gaussian_random_slope", Y, y -> fit_gaussian_random_slope(y, grp, Zr; K = 1)),
        ("fit_coevolution_gaussian", Y, y -> fit_coevolution_gaussian(y, Kstar; d = 1)),
        ("fit_gaussian_sources", Y, y -> fit_gaussian_sources(y;
            sources = [SourceCovariance(A20; groups = unit, name = :a, mode = :indep, common = true)])),
        ("fit_precision_multivariate", Y,
            y -> GLLVModels.fit_precision_multivariate(y, pp; species_id = sid)),
        ("fit_grouped_gaussian", Y, y -> GLLVModels.fit_grouped_gaussian(y; terms = term, unit = unit)),
        ("fit_phylo_latent_gllvm", Y, y -> fit_phylo_latent_gllvm(y, string.(sid); d = 1,
            vcv = S, tip_labels = string.(1:p))),
        ("fit_lognormal_gllvm", Ypos, y -> fit_lognormal_gllvm(y; K = 1)),
        ("fit_delta_lognormal_gllvm", Ydz, y -> fit_delta_lognormal_gllvm(y; K = 1)),
    )
    # A `Matrix{Real}` can hold a NaN as well, so the check has to read the values, not the eltype.
    # `fit_precision_multivariate` keeps its body in a frozen file; other matrix types reach it too.
    forms = Any[(name, "Matrix{$T}", data, call, y -> convert(Matrix{T}, y))
                for (name, data, call) in cases for T in (Float64, Real)]
    for (form, wrap) in (("transpose", y -> transpose(permutedims(y))), ("adjoint", y -> permutedims(y)'),
                         ("view", y -> view(y, :, :)), ("sparse", sparse))
        _, data, call = only(filter(c -> c[1] == "fit_precision_multivariate", cases))
        push!(forms, ("fit_precision_multivariate", form, data, call, wrap))
    end
    for (name, form, data, call, wrap) in forms, (what, v) in (("NaN", NaN), ("Inf", Inf), ("Inf", -Inf))
        @testset "$name $form $v" begin
            Yb = copy(data); Yb[1, 2] = v
            Yb = wrap(Yb)
            e = try; call(Yb); nothing; catch err; err; end
            @test e isa ArgumentError
            msg = e isa ArgumentError ? e.msg : ""
            @test occursin(Regex("\\b" * name * "\\b"), msg)
            @test occursin(what, msg)
            @test occursin(r"\(1, 2\)|\[1, 2\]", msg)
        end
    end
    # The same matrix types with finite data are fitted, to the same value as a plain matrix.
    fits = [GLLVModels.fit_precision_multivariate(w(Y), pp; species_id = sid).loglik
            for w in (identity, transpose ∘ permutedims, sparse, y -> convert(Matrix{Real}, y))]
    @test all(==(fits[1]), fits)

    # A `PrecisionPhy` filled by hand can hold another number type; the fitter converts it. The
    # same entry checks apply, and the fit equals the one with the same values in Float64. Julia
    # 1.13 factors a Float32 `Q` in Float32 (1.10 does not), so its log-determinant carries that
    # rounding (7e-7 here) into the log-likelihood; 1e-6 allows for it.
    Q32 = SparseMatrixCSC{Float32, Int}(pp.Q)
    hand(Q) = PrecisionPhy{eltype(Q)}(pp.n_leaves, pp.n_aug, Q, logdet(cholesky(Symmetric(Q))),
                                      pp.scale, pp.species_aug_id, pp.node_labels)
    pp32, pp64 = hand(Q32), hand(Float64.(Q32))
    fitp(y, phy; kw...) = GLLVModels.fit_precision_multivariate(y, phy; species_id = sid, kw...)
    refusal(f) = try; f(); nothing; catch err; err; end
    for (form, wrap) in (("Matrix{Float64}", identity), ("Matrix{Real}", y -> convert(Matrix{Real}, y)),
                         ("transpose", y -> transpose(permutedims(y))), ("sparse", sparse),
                         ("Union{Missing, Float64}", y -> convert(Matrix{Union{Missing, Float64}}, y)))
        @testset "PrecisionPhy{Float32}, $form" begin
            @test fitp(wrap(Y), pp32; mask = nothing).loglik ≈ fitp(Y, pp64).loglik atol = 1e-6
            Yb = copy(Y); Yb[1, 2] = NaN
            for (kw, words) in (((;), ("NaN", "(1, 2)")), ((mask = trues(p, n),), ("mask",)))
                e = refusal(() -> fitp(wrap(isempty(kw) ? Yb : Y), pp32; kw...))
                @test e isa ArgumentError
                msg = e isa ArgumentError ? e.msg : ""
                @test all(w -> occursin(w, msg), ("fit_precision_multivariate", words...))
            end
        end
    end
end
