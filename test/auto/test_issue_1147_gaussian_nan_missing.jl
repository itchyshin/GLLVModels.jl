# Remaining #1147 Gaussian NaN / Inf / missing validation.
# K = p and em_fa already refuse non-finite Y on main; this file pins those
# refusals and the leftover maskless / unnamed-cell gaps. Masked Gaussian
# routes that derive a mask from `missing` stay legal.
using Test, GLLVModels, Random, LinearAlgebra, Distributions

i1147_U(M) = Matrix{Union{Missing,eltype(M)}}(M)
function i1147_M1(M)
    Z = i1147_U(M)
    Z[1, 2] = missing
    Z
end
i1147_with(M, v) = (Z = copy(M); Z[1, 2] = v; Z)
i1147_thrown(f) = try
    f()
    nothing
catch e
    e
end
i1147_named_nan(e, caller) = e isa ArgumentError && occursin(caller, e.msg) &&
    (occursin("NaN", e.msg) || occursin("Inf", e.msg) || occursin("finite", e.msg)) &&
    (occursin("(1, 2)", e.msg) || occursin("Y[1, 2]", e.msg) || occursin("(row, column) = (1, 2)", e.msg))
i1147_named_missing(e, caller) = e isa ArgumentError && occursin(caller, e.msg) &&
    occursin("missing", lowercase(e.msg))

@testset "issue 1147 Gaussian NaN Inf missing validation" begin
    rng = MersenneTwister(1147)
    p, n = 4, 16
    Y = 0.8 .* randn(rng, p, 1) * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n)
    Ypos = exp.(0.3 .* Y) .+ 0.2
    S = let A = randn(rng, p, p); M = A * A' ./ p + I; M ./ maximum(diag(M)); end
    Kstar = let A = randn(rng, n, n); A * A' ./ n + I; end
    ind = repeat(1:(n ÷ 2), inner = 2)
    Xc = randn(rng, p, n, 1)
    tree = GLLVModels.random_balanced_tree(p; branch_length = 0.4)
    pp = PrecisionPhy(tree)
    species = repeat(string.(1:p), outer = n ÷ p)
    sid = repeat(1:p, outer = n ÷ p)
    unit = repeat(1:4, inner = n ÷ 4)
    term = [GroupingTerm(:unit; mode = :latent, rank = 1)]
    A20 = let A = randn(rng, 4, 4); A * A' ./ 4 + I; end
    src = [SourceCovariance(A20; groups = unit, name = :a, mode = :indep, common = true)]

    @testset "already-fixed K = p and em_fa stay refused" begin
        for v in (NaN, Inf, -Inf)
            e = i1147_thrown(() -> fit_gaussian_gllvm(i1147_with(Y, v); K = p, iterations = 5))
            @test i1147_named_nan(e, "fit_gaussian_gllvm")
            e2 = i1147_thrown(() -> em_fa(i1147_with(Y, v), 1))
            @test i1147_named_nan(e2, "em_fa")
        end
        Ym = i1147_M1(Y)
        fitm = fit_gaussian_gllvm(Ym; K = 1, iterations = 20)
        @test isfinite(fitm.logLik)
        @test i1147_named_missing(i1147_thrown(() -> em_fa(Ym, 1)), "em_fa")
    end

    @testset "maskless Gaussian fitters name NaN Inf and missing" begin
        cases = (
            ("em_fit_phylo", y -> em_fit_phylo(y, 1, S; max_iter = 2)),
            ("em_fit_phylo_squarem", y -> em_fit_phylo_squarem(y, 1, S; max_iter = 2)),
            ("fit_twolevel_gaussian", y -> fit_twolevel_gaussian(y, ind; K_B = 1, K_W = 1, iterations = 2)),
            ("fit_coevolution_gaussian", y -> fit_coevolution_gaussian(y, Kstar; d = 1, iterations = 2)),
            ("fit_gaussian_reml", y -> fit_gaussian_reml(y, Xc; K = 1, iterations = 2)),
            ("fit_gaussian_sources", y -> fit_gaussian_sources(y; sources = src, iterations = 0)),
            ("fit_phylo_latent_gllvm", y -> fit_phylo_latent_gllvm(y, species; d = 1, vcv = S, tip_labels = string.(1:p), iterations = 0)),
            ("fit_grouped_gaussian", y -> GLLVModels.fit_grouped_gaussian(y; terms = term, unit = unit, iterations = 0)),
            ("fit_precision_multivariate", y -> GLLVModels.fit_precision_multivariate(y, pp; species_id = sid, iterations = 0)),
            ("fit_lognormal_gllvm", y -> fit_lognormal_gllvm(y; K = 1, iterations = 2)),
            ("fit_gaussian_structured", y -> fit_gaussian_structured(y, (; unit = unit);
                structure = [:(indep(0 + trait | unit))], iterations = 0)),
        )
        for (name, call) in cases
            @testset "$name" begin
                base = name == "fit_lognormal_gllvm" ? Ypos : Y
                for v in (NaN, Inf)
                    e = i1147_thrown(() -> call(i1147_with(base, v)))
                    @test e isa ArgumentError
                    @test !(e isa MethodError)
                    @test i1147_named_nan(e, name)
                end
                em = i1147_thrown(() -> call(i1147_M1(base)))
                @test em isa ArgumentError
                @test !(em isa MethodError)
                @test i1147_named_missing(em, name)
                Zu = i1147_U(base)
                @test eltype(Zu) === Union{Missing,Float64} && !any(ismissing, Zu)
                got = call(Zu)
                @test got !== nothing
            end
        end
    end

    @testset "per-species Gaussian names observed NaN and still accepts missing" begin
        e = i1147_thrown(() -> fit_gaussian_pervar_gllvm(i1147_with(Y, NaN); K = 1, iterations = 5))
        @test i1147_named_nan(e, "fit_gaussian_pervar_gllvm")
        fitm = fit_gaussian_pervar_gllvm(i1147_M1(Y); K = 1, iterations = 20)
        @test isfinite(fitm.loglik)
    end

    @testset "masked Gaussian still ignores NaN under mask = false" begin
        mask = trues(p, n); mask[1, 2] = false
        Yn = i1147_with(Y, NaN); Y0 = i1147_with(Y, 0.0)
        a = fit_gaussian_gllvm(Yn; K = 1, mask = mask, iterations = 20)
        b = fit_gaussian_gllvm(Y0; K = 1, mask = mask, iterations = 20)
        @test isfinite(a.logLik)
        @test a.logLik ≈ b.logLik rtol = 1e-10
    end

    @testset "block-NA coevolution refuses NaN and missing" begin
        Yhh = Y[1:2, :]; Ypp = Y[3:4, :]
        AH = Matrix{Float64}(I, n, n); AP = Matrix{Float64}(I, n, n); KHP = zeros(n, n)
        call = (H, P) -> fit_coevolution_blockna(H, P, AH, AP, KHP; d = 1, iterations = 2)
        e = i1147_thrown(() -> call(i1147_with(Yhh, NaN), Ypp))
        @test i1147_named_nan(e, "fit_coevolution_blockna")
        em = i1147_thrown(() -> call(i1147_M1(Yhh), Ypp))
        @test i1147_named_missing(em, "fit_coevolution_blockna")
        Zu = i1147_U(Yhh)
        got = call(Zu, Ypp)
        @test got !== nothing
    end
end
