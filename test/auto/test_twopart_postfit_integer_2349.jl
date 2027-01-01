# Post-fit calls on zero-inflated and hurdle count fits, on a response that is not whole
# numbers, raise the fitters' ArgumentError, not an InexactError (refs #2349).
using Test, GLLVModels, Random

@testset "two-part count post-fit: non-integer response (#2349)" begin
    rng = MersenneTwister(2349)
    Y = Float64.(rand(rng, 0:4, 4, 14))
    X = reshape(repeat(randn(rng, 1, 14), 4, 1), 4, 14, 1)
    with(v) = (Z = copy(Y); Z[2, 3] = v; Z)
    errmsg(f) = try
        f(); "no error"
    catch e
        e isa ArgumentError ? e.msg : string(typeof(e))
    end
    whole(name, v) = "$name: Y[2, 3] = $v; counts must be whole numbers."

    plain = (fit_zip_gllvm(Y; K = 1), fit_zinb_gllvm(Y; K = 1), fit_zib_gllvm(Y; K = 1, N = 4),
             fit_hurdle_poisson_gllvm(Y; K = 1), fit_hurdle_nb_gllvm(Y; K = 1))
    cov = (fit_zip_gllvm_cov(Y; X = X, K = 1), fit_zinb_gllvm_cov(Y; X = X, K = 1),
           fit_zib_gllvm_cov(Y; X = X, K = 1, N = 4))

    @testset "$(nameof(typeof(fit)))" for fit in plain
        for v in (1.5, Inf)
            @test errmsg(() -> getLV(fit, with(v))) == whole("getLV", v)
            @test errmsg(() -> predict(fit, with(v))) == whole("predict", v)
            @test errmsg(() -> predict(fit, with(v); type = :link)) == whole("predict", v)
            @test errmsg(() -> residuals(fit, with(v))) == whole("residuals", v)
        end
    end

    @testset "$(nameof(typeof(fit)))" for fit in cov
        for v in (1.5, Inf)
            @test errmsg(() -> getLV(fit, with(v), X)) == whole("getLV", v)
        end
    end

    # Values that were never converted to Int still return what they returned.
    @testset "no new refusal: $(nameof(typeof(fit)))" for fit in plain
        zero_cell = getLV(fit, with(0.0))
        for v in (-1.0, -1.5, NaN)
            @test getLV(fit, with(v)) == zero_cell
        end
    end
    @testset "no new refusal: $(nameof(typeof(fit)))" for fit in cov
        zero_cell = getLV(fit, with(0.0), X)
        for v in (-1.0, -1.5, NaN)
            @test getLV(fit, with(v), X) == zero_cell
        end
    end
    zib = plain[3]
    for v in (-1.0, -1.5, NaN)
        @test predict(zib, with(v)) == predict(zib, with(0.0))
    end
    # ZIB residuals have no separate support check: these stopped at `Int(y)` too.
    for v in (-1.5, NaN)
        @test occursin("residuals: ", errmsg(() -> residuals(zib, with(v))))
    end
    @test residuals(zib, with(-1.0)) isa Matrix{Float64}
end
