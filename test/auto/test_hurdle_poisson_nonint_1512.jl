# Issue #1512: HurdlePoisson (and HurdleNB) fitters accepted non-integer Y
# (catching the InexactError from Int(y) inside the objective and returning a
# failed fit), which then caused getLV(fit, Y) / residuals(fit, Y) to throw
# InexactError. Both fitters now reject non-integer and non-finite entries up
# front with ArgumentError, while still accepting Int matrices, integer-valued
# Float64/Float32 matrices, and keeping 1e300 as a soft failure for #504.

using GLLVModels, Test, Random

function _hp1512_argerr_msg(f)
    try
        f()
    catch e
        return e isa ArgumentError ? e.msg : "not an ArgumentError: $(typeof(e))"
    end
    return "no throw"
end

@testset "Hurdle count fitters reject non-integer Y (#1512)" begin
    rng = MersenneTwister(1512)
    p, n, K = 4, 40, 1
    Y_int = [rand(rng) < 0.7 ? rand(rng, 1:5) : 0 for _ in 1:p, _ in 1:n]
    Y_flt = Float64.(Y_int)
    Y_f32 = Float32.(Y_int)

    routes = [
        ("fit_hurdle_poisson_gllvm", Y -> fit_hurdle_poisson_gllvm(Y; K = K)),
        ("fit_hurdle_poisson_gllvm", Y -> fit_gllvm(Y; family = HurdlePoisson(), K = K)),
        ("fit_hurdle_nb_gllvm",      Y -> fit_hurdle_nb_gllvm(Y; K = K)),
        ("fit_hurdle_nb_gllvm",      Y -> fit_gllvm(Y; family = HurdleNB(), K = K)),
    ]

    @testset "$caller rejects fractional and non-finite Float64" for (caller, fitter) in routes
        for bad in (0.5, 1.25, 2.7, -0.5, -1.0, NaN, Inf, -Inf)
            B = copy(Y_flt)
            B[2, 3] = bad
            msg = _hp1512_argerr_msg(() -> fitter(B))
            @test occursin(caller, msg)
            @test occursin("[2, 3]", msg)
            @test occursin(string(bad), msg)
        end
    end

    @testset "$caller rejects fractional Float32" for (caller, fitter) in routes
        B = copy(Y_f32)
        B[1, 4] = Float32(1.5)
        msg = _hp1512_argerr_msg(() -> fitter(B))
        @test occursin(caller, msg)
        @test occursin("[1, 4]", msg)
    end

    @testset "Int and integer-valued Float64/Float32 fit and support getLV/predict/residuals" begin
        for (name, fitter) in (
            ("HurdlePoisson", Y -> fit_hurdle_poisson_gllvm(Y; K = K)),
            ("HurdleNB",      Y -> fit_hurdle_nb_gllvm(Y; K = K)),
        )
            f_int = fitter(Y_int)
            f_flt = fitter(Y_flt)
            f_f32 = fitter(Y_f32)

            @test isfinite(f_int.loglik)
            @test isfinite(f_flt.loglik)
            @test isfinite(f_f32.loglik)
            @test f_flt.loglik ≈ f_int.loglik atol = 1e-8
            @test f_f32.loglik ≈ f_int.loglik atol = 1e-8

            for (fit, Y) in ((f_int, Y_int), (f_flt, Y_flt), (f_f32, Y_f32))
                Z = GLLVModels.getLV(fit, Y; rotate = false)
                P = GLLVModels.predict(fit, Y; type = :response)
                R = GLLVModels.residuals(fit, Y; rng = MersenneTwister(7))
                @test size(Z) == (n, K) && all(isfinite, Z)
                @test size(P) == (p, n) && all(isfinite, P)
                @test size(R) == (p, n) && all(isfinite, R)
            end

            @test GLLVModels.getLV(f_flt, Y_flt; rotate = false) ≈
                  GLLVModels.getLV(f_int, Y_int; rotate = false) atol = 1e-7
            @test GLLVModels.predict(f_flt, Y_flt; type = :response) ≈
                  GLLVModels.predict(f_int, Y_int; type = :response) atol = 1e-7
        end
    end

    @testset "1e300 stays a soft failure for #504 bootstrap verdict tests" begin
        for fitter in (
            Y -> fit_hurdle_poisson_gllvm(Y; K = K),
            Y -> fit_hurdle_nb_gllvm(Y; K = K),
        )
            B = copy(Y_flt)
            B[1, 1] = 1e300
            f = fitter(B)
            @test !f.converged
            @test f.loglik == -Inf
        end
    end
end
