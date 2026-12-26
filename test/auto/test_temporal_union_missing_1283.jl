using Test, GLLVModels, Random, StatsModels

# Issue #1283 (Part 1): fit_temporal_gllvm / _temporal_design must treat non-missing
# Union{Missing, <:Real} covariate columns as continuous numeric predictors rather than
# categorical indicators, while preserving the PR #1287 named ArgumentError when an
# actual missing value is present.
@testset "temporal fit Union{Missing, <:Real} covariate narrowing (#1283)" begin
    rng = MersenneTwister(1283)
    rows = [(s, t, j) for s in 1:6 for t in 1:8 for j in 1:3]
    N = length(rows)
    xv = randn(rng, N)
    base = (value = randn(rng, N), trait = ["t$(r[3])" for r in rows],
            series = ["s$(r[1])" for r in rows], occasion = Float64[r[2] for r in rows])
    tt = temporal_indep(:(0 + trait | series), :occasion; structure = :ar1)
    f = @formula(value ~ 0 + trait + x)

    f_ref = fit_temporal_gllvm(merge(base, (x = xv,)); formula = f, temporal = tt)

    @testset "Vector{Union{Missing,Float64}} without missing matches Float64" begin
        x_um = Vector{Union{Missing, Float64}}(xv)
        f_um = fit_temporal_gllvm(merge(base, (x = x_um,)); formula = f, temporal = tt)
        @test length(coef(f_um)) == length(coef(f_ref)) == 4
        @test f_um.coefficient_names == f_ref.coefficient_names
        @test size(f_um.X) == size(f_ref.X) == (N, 4)
        @test coef(f_um) ≈ coef(f_ref) atol = 1e-12 rtol = 1e-12
        @test loglikelihood(f_um) ≈ loglikelihood(f_ref) atol = 1e-12 rtol = 1e-12

        # forecast_temporal rebuilds the schema from fit.data; verify it matches too.
        nd_ref = (series = ["s1", "s1", "s1"], occasion = [9.0, 9.0, 9.0],
                  trait = ["t1", "t2", "t3"], x = [0.25, -0.5, 1.0])
        nd_um = merge(nd_ref, (x = Vector{Union{Missing, Float64}}(nd_ref.x),))
        fc_ref = forecast_temporal(f_ref, nd_ref)
        fc_um = forecast_temporal(f_um, nd_um)
        @test fc_um.est ≈ fc_ref.est atol = 1e-12 rtol = 1e-12
    end

    @testset "Vector{Union{Missing,Int}} without missing is treated as continuous" begin
        xi = collect(1:N)
        xi_um = Vector{Union{Missing, Int}}(xi)
        f_int_ref = fit_temporal_gllvm(merge(base, (x = xi,)); formula = f, temporal = tt)
        f_int_um = fit_temporal_gllvm(merge(base, (x = xi_um,)); formula = f, temporal = tt)
        @test length(coef(f_int_um)) == length(coef(f_int_ref)) == 4
        @test f_int_um.coefficient_names == f_int_ref.coefficient_names
        @test size(f_int_um.X) == size(f_int_ref.X) == (N, 4)
        @test coef(f_int_um) ≈ coef(f_int_ref) atol = 1e-12 rtol = 1e-12
        @test loglikelihood(f_int_um) ≈ loglikelihood(f_int_ref) atol = 1e-12 rtol = 1e-12
    end

    @testset "AbstractVector{Union{Missing, <:Real}} variants and interactions" begin
        x_view = view(Vector{Union{Missing, Float64}}(xv), :)
        f_view = fit_temporal_gllvm(merge(base, (x = x_view,)); formula = f, temporal = tt)
        @test length(coef(f_view)) == 4
        @test coef(f_view) ≈ coef(f_ref) atol = 1e-12 rtol = 1e-12
        @test loglikelihood(f_view) ≈ loglikelihood(f_ref) atol = 1e-12 rtol = 1e-12

        x_f32 = Float32.(xv)
        x_f32_um = Vector{Union{Missing, Float32}}(x_f32)
        f_f32_ref = fit_temporal_gllvm(merge(base, (x = x_f32,)); formula = f, temporal = tt)
        f_f32_um = fit_temporal_gllvm(merge(base, (x = x_f32_um,)); formula = f, temporal = tt)
        @test length(coef(f_f32_um)) == 4
        @test coef(f_f32_um) ≈ coef(f_f32_ref) atol = 1e-12 rtol = 1e-12
        @test loglikelihood(f_f32_um) ≈ loglikelihood(f_f32_ref) atol = 1e-12 rtol = 1e-12

        x_real = Vector{Union{Missing, Real}}(xv)
        f_real = fit_temporal_gllvm(merge(base, (x = x_real,)); formula = f, temporal = tt)
        @test length(coef(f_real)) == 4
        @test coef(f_real) ≈ coef(f_ref) atol = 1e-12 rtol = 1e-12
        @test loglikelihood(f_real) ≈ loglikelihood(f_ref) atol = 1e-12 rtol = 1e-12

        f_int = @formula(value ~ 0 + trait + trait & x)
        _, X_ref, names_ref = GLLVModels._temporal_design(f_int, merge(base, (x = xv,)))
        _, X_um, names_um = GLLVModels._temporal_design(
            f_int, merge(base, (x = Vector{Union{Missing, Float64}}(xv),)))
        @test X_um == X_ref
        @test names_um == names_ref
    end

    @testset "actual missing values still throw the PR #1287 named ArgumentError" begin
        xm = Vector{Union{Missing, Float64}}(xv)
        xm[5] = missing
        err = try
            fit_temporal_gllvm(merge(base, (x = xm,)); formula = f, temporal = tt)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test err.msg == "covariate `x` in the formula has 1 `missing` value(s) (first at row 5); " *
            "`fit_temporal_gllvm` does not drop or impute rows. Remove those rows from the data, or " *
            "fill the covariate, before fitting"

        xim = Vector{Union{Missing, Int}}(collect(1:N))
        xim[7] = missing
        err_int = try
            fit_temporal_gllvm(merge(base, (x = xim,)); formula = f, temporal = tt)
            nothing
        catch e
            e
        end
        @test err_int isa ArgumentError
        @test err_int.msg == "covariate `x` in the formula has 1 `missing` value(s) (first at row 7); " *
            "`fit_temporal_gllvm` does not drop or impute rows. Remove those rows from the data, or " *
            "fill the covariate, before fitting"

        err_direct = try
            GLLVModels._temporal_design(f, merge(base, (x = xm,)))
            nothing
        catch e
            e
        end
        @test err_direct isa ArgumentError
        @test err_direct.msg == err.msg

        # Function-wrapped missing and unused missing columns remain allowed.
        fa = fit_temporal_gllvm(merge(base, (x = xm,));
            formula = @formula(value ~ 0 + trait + coalesce(x, 0.0)), temporal = tt)
        fb = fit_temporal_gllvm(merge(base, (x = coalesce.(xm, 0.0),)); formula = f, temporal = tt)
        @test length(coef(fa)) == length(coef(fb)) == 4
        @test loglikelihood(fa) ≈ loglikelihood(fb) atol = 1e-12 rtol = 1e-12

        other = Vector{Union{Missing, Float64}}(randn(rng, N))
        other[2] = missing
        f_other = fit_temporal_gllvm(merge(base, (x = Vector{Union{Missing, Float64}}(xv), other = other));
            formula = f, temporal = tt)
        @test length(coef(f_other)) == 4
        @test loglikelihood(f_other) ≈ loglikelihood(f_ref) atol = 1e-12 rtol = 1e-12
    end
end
