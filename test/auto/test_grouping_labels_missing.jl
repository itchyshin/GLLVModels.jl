# A missing, NaN or nothing grouping label is an ArgumentError, not one extra pooled group.
#
# `_code_grouping` keys a `Dict` on the labels, and `isequal(missing, missing)` and
# `isequal(NaN, NaN)` are both true, so every unlabelled observation was coded as the same
# extra level. The two-level and random-slope fitters then pooled those observations into one
# group and returned `converged = true`.
using Test, Random, GLLVModels

@testset "missing / NaN grouping labels are refused" begin
    rng = MersenneTwister(7)
    p, L, r = 3, 12, 4
    n = L * r
    ind = repeat(1:L, inner = r)
    y = randn(rng, p, L)[:, ind] .+ 0.6 .* randn(rng, p, n)
    Z = randn(rng, n, 1)
    Yc = round.(Int, exp.(0.3 .* y))
    bad = [1, 6, 11, 16, 21, 26]                    # six observations of six individuals
    ind_missing = Vector{Union{Missing, Int}}(ind); ind_missing[bad] .= missing
    ind_nan = Float64.(ind); ind_nan[bad] .= NaN
    ind_str = Vector{Union{Missing, String}}(string.("id", ind)); ind_str[bad] .= missing

    ind_nothing = Vector{Union{Nothing, Int}}(ind); ind_nothing[bad] .= nothing

    @testset "the coder itself" begin
        codes, levels = GLLVModels._code_grouping(ind)
        @test codes == ind && levels == collect(1:L)
        codes, levels = GLLVModels._code_grouping(Union{Missing, Int}[3, 3, 1])   # eltype alone is fine
        @test codes == [1, 1, 2] && isequal(levels, [3, 1])
        codes, levels = GLLVModels._code_grouping([2.0, Inf, 2.0])                # Inf is a value
        @test codes == [1, 2, 1]
        for g in (ind_missing, ind_nan, ind_str, ind_nothing)
            err = try GLLVModels._code_grouping(g); nothing catch e; e end
            @test err isa ArgumentError
            @test occursin("6 of $n", sprint(showerror, err))
            @test occursin("first at position 1", sprint(showerror, err))
        end
    end

    @testset "fitters and likelihoods" begin
        f0 = fit_twolevel_gaussian(y, ind; K_B = 1, K_W = 1)
        @test f0.converged && isfinite(f0.loglik)
        for g in (ind_missing, ind_nan, ind_str, ind_nothing)
            @test_throws ArgumentError fit_twolevel_gaussian(y, g; K_B = 1, K_W = 1)
            @test_throws ArgumentError twolevel_marginal_loglik(y, g, f0.Λ_B, f0.σ²_B, f0.Λ_W, f0.σ²_W)
            @test_throws ArgumentError fit_gaussian_random_slope(y, g, Z; K = 1)
            @test_throws ArgumentError fit_poisson_random_slope(Yc, g, Z; K = 1)
        end
        # Dropping the unlabelled observations is the fit a user can ask for; it is not the
        # pooled fit that the missing labels used to return.
        keep = setdiff(1:n, bad)
        fd = fit_twolevel_gaussian(y[:, keep], ind[keep]; K_B = 1, K_W = 1)
        pooled = copy(ind); pooled[bad] .= L + 1
        fp = fit_twolevel_gaussian(y, pooled; K_B = 1, K_W = 1)
        @test isfinite(fd.loglik) && isfinite(fp.loglik)
        @test abs(fd.loglik - fp.loglik) > 1
    end
end
