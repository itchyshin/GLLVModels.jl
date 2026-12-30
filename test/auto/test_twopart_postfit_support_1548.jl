using GLLVModels, Test, Random

const GM = GLLVModels

function _tp_argerr_msg(f)
    try
        f()
    catch e
        return e isa ArgumentError ? e.msg : "not an ArgumentError: $(typeof(e))"
    end
    return "no throw"
end

@testset "post-fit predict/fitted/residuals refuse out-of-support Y (#1548)" begin
    Random.seed!(11270402)
    p, n, K = 3, 24, 1
    Yd = [rand() < 0.2 ? 0.0 : exp(0.3 * randn()) for t in 1:p, s in 1:n]
    Yh = Float64.(rand(0:4, p, 28))
    entries = [
        ("delta-lognormal", Y -> GM.fit_delta_lognormal_gllvm(Y; K), Yd, -0.25),
        ("hurdle-Poisson", Y -> GM.fit_hurdle_poisson_gllvm(Y; K), Yh, -1.0),
        ("delta-gamma", Y -> GM.fit_delta_gamma_gllvm(Y; K), Yd, -0.25),
        ("hurdle-NB", Y -> GM.fit_hurdle_nb_gllvm(Y; K), Yh, -1.0),
        ("ZIP", Y -> GM.fit_zip_gllvm(Y; K), Yh, -1.0),
        ("ZINB", Y -> GM.fit_zinb_gllvm(Y; K), Yh, -1.0),
    ]
    @testset "$label" for (label, fitter, Y, v) in entries
        fit = fitter(Y)
        B = copy(Y); B[2, 3] = v
        @test_throws ArgumentError fitter(B)
        for (name, f) in (("predict", predict), ("fitted", fitted), ("residuals", residuals))
            msg = _tp_argerr_msg(() -> f(fit, B))
            @test occursin("[2, 3]", msg)
            @test occursin(string(v), msg)
            @test occursin("outside the family's support", msg)
        end
        # NaN is not a missing-value marker here either
        B[2, 3] = NaN
        @test_throws ArgumentError predict(fit, B)
        @test_throws ArgumentError residuals(fit, B)
        # valid data: unchanged (finite output, same shape)
        @test size(predict(fit, Y)) == size(Y)
        @test all(isfinite, fitted(fit, Y))
        @test all(isfinite, residuals(fit, Y; rng = MersenneTwister(1)))
    end
end
