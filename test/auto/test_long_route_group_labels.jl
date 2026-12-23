# Long-data routes: a missing or NaN group label is an ArgumentError, not one extra level.
#
# `_source_term_covariance` (fit_gaussian_structured) took `sort(unique(gcol))` as the levels
# and `_temporal_composition` (fit_temporal_gllvm) coded `string.(col)`, so the unlabelled
# rows were pooled into one group and the fit returned `converged = true`. With a kernel term
# the missing label was aligned to the last row of `K`.
using Test, Random, LinearAlgebra, GLLVModels, StatsModels

@testset "long-data routes refuse missing / NaN group labels" begin
    msg(f) = try f(); "" catch e; e isa ArgumentError ? sprint(showerror, e) : "not an ArgumentError: $(typeof(e))" end

    @testset "fit_gaussian_structured" begin
        rng = MersenneTwister(4)
        p, n = 3, 36
        g = repeat(1:9; inner = 4)
        u = randn(rng, 9)
        Y = [1.0 + 0.7 * u[g[j]] + 0.4 * randn(rng) for i in 1:p, j in 1:n]
        st = [:(indep(0 + trait | g))]
        base = fit_gaussian_structured(Y, (g = g,); structure = st)
        @test base.converged && isfinite(base.loglik)
        g_missing = Vector{Union{Missing, Int}}(g); g_missing[1:2] .= missing
        g_nan = Float64.(g); g_nan[1:2] .= NaN
        g_union = Vector{Union{Missing, Int}}(g)                  # eltype alone is fine
        @test fit_gaussian_structured(Y, (g = g_union,); structure = st).loglik ≈ base.loglik rtol = 1e-10
        for gb in (g_missing, g_nan)
            m = msg(() -> fit_gaussian_structured(Y, (g = gb,); structure = st))
            @test occursin("group column `g` has 2 missing or NaN label(s), first at row 1", m)
        end
        g_nothing = Vector{Union{Nothing, Int}}(g); g_nothing[1:2] .= nothing
        m = msg(() -> fit_gaussian_structured(Y, (g = g_nothing,); structure = st))
        @test occursin("group column `g` has 2 missing or NaN label(s), first at row 1", m)
        # kernel term: the missing label used to take the last row of a 10 x 10 K
        K10 = let M = randn(rng, 10, 10); M * M' + 10I end
        stk = [:(kernel_indep(g, K = K))]
        m = msg(() -> fit_gaussian_structured(Y, (g = g_missing,); structure = stk, kernel_env = (K = K10,)))
        @test occursin("group column `g` has 2 missing or NaN label(s)", m)
    end

    @testset "fit_temporal_gllvm" begin
        rng = MersenneTwister(3)
        series = ["s$(i)" for i in 1:6]
        rows = [(s, o, t) for t in ("t1", "t2", "t3") for o in 1:5 for s in series]
        ser = [r[1] for r in rows]
        occ = Float64[r[2] for r in rows]
        sr = randn(rng, 6)
        val = [sr[parse(Int, s[2:end])] + 0.5 * randn(rng) + 0.2 * o for (s, o) in zip(ser, occ)]
        d = (series = ser, occasion = occ, trait = [r[3] for r in rows], value = val)
        TI = temporal_indep(:(0 + trait | series), :occasion)
        fitc(dd; kw...) = fit_temporal_gllvm(dd; formula = @formula(value ~ 0 + trait), temporal = TI, kw...)
        base = fitc(merge(d, (g = copy(ser),)); unit = :series, structure = [:(1 | g)])
        @test isfinite(base.loglik)
        g_missing = Vector{Union{Missing, String}}(ser); g_missing[1:2] .= missing
        g_nan = Float64[parse(Float64, s[2:end]) for s in ser]; g_nan[1:2] .= NaN
        g_nothing = Vector{Union{Nothing, String}}(ser); g_nothing[1:2] .= nothing
        for gb in (g_missing, g_nan, g_nothing)
            m = msg(() -> fitc(merge(d, (g = gb,)); unit = :series, structure = [:(1 | g)]))
            @test occursin("the (1 | g) group column `g` has 2 missing or NaN label(s), first at row 1", m)
        end
        # A `unit` column with a missing label was already refused (the series / unit partition
        # check); it still is.
        u_missing = Vector{Union{Missing, String}}(ser); u_missing[1] = missing
        @test_throws Exception fitc(merge(d, (u2 = u_missing,)); unit = :u2, structure = [:(indep(0 + trait | u2))])
    end
end
