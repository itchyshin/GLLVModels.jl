using Test
using GLLVModels, Random, Distributions

const _I1585_Y_MSG = "requires the response matrix `Y`"

function _i1585_call_inference(f, fit, Y = nothing)
    try
        Y === nothing ? f(fit) : f(fit, Y)
        return nothing
    catch e
        return e
    end
end

function _i1585_assert_y_required(f, fit)
    err = _i1585_call_inference(f, fit)
    @test err isa ArgumentError
    @test occursin(_I1585_Y_MSG, sprint(showerror, err))
end

function _i1585_assert_y_accepted(f, fit, Y)
    out = _i1585_call_inference(f, fit, Y)
    @test out === nothing
end

@testset "issue 1585: Laplace confint/vcov/coeftable require Y (refs #1585, #1584)" begin
    Random.seed!(1127)
    p, n, K = 4, 50, 1
    Yp = rand(Poisson(3), p, n)
    Yb = rand(Bernoulli(0.4), p, n)
    fit_p = fit_gllvm(Yp; family = Poisson(), K = K)
    fit_b = fit_binomial_gllvm(Yb; K = K)
    for (fit, Y) in ((fit_p, Yp), (fit_b, Yb))
        for f in (confint, vcov, coeftable)
            _i1585_assert_y_required(f, fit)
        end
        _i1585_assert_y_accepted(confint, fit, Y)
        @test vcov(fit, Y) isa AbstractMatrix
        @test coeftable(fit, Y) isa GLLVModels.GllvmCoefTable
        @test confint(fit, Y) isa NamedTuple
    end
end