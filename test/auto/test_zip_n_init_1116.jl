# Issue #1116: ZIP on mvabund::spider — default warm start can hit the iteration cap; `n_init`
# and the single budget continuation reach higher log-likelihood / proper g_tol convergence.
# Full 12×28 (K = 2) is the reported case; this file uses the same 6-species subset as
# #573's ZIP stall fixture so the regression stays CI-friendly (~4 min).
using Test, GLLVModels, Optim

# Record the `iterations` option on each L-BFGS solve. `ZIPFit.iterations` is only
# the winning solve, so a later Fisher restart or nested-Poisson guard can hide a
# continuation that was scheduled at `2 * iterations`. Same boundary spy as
# test/test_optimizer_selection.jl; recording is off unless ZIPNINIT1116_CAP_SPY[] is set.
# The push into OPTIMIZER_BOUNDARY_CALLS keeps that file's spy alive if this file
# is included later in the same process.
const ZIPNINIT1116_CAP_BUDGETS = Int[]
const ZIPNINIT1116_CAP_SPY = Ref(false)
@eval Optim begin
    function optimize(f::Function, x0::AbstractArray, method::Optim.LBFGS,
                      options::Optim.Options; kwargs...)
        if Main.ZIPNINIT1116_CAP_SPY[]
            push!(Main.ZIPNINIT1116_CAP_BUDGETS, options.iterations)
        end
        if isdefined(Main, :OPTIMIZER_BOUNDARY_CALLS)
            push!(Main.OPTIMIZER_BOUNDARY_CALLS, method)
        end
        invoke(Optim.optimize,
            Tuple{Any,AbstractArray,Optim.AbstractOptimizer,Optim.Options},
            f, x0, method, options; kwargs...)
    end
end

const ZIPNINIT1116_SPIDER_Y = Float64[
    25 0 15 2 1 0 2 0 1 3 15 16 3 0 0 0 0 0 0 0 0 7 17 11 9 3 29 15;
    10 2 20 6 20 6 7 11 1 0 1 13 43 2 0 3 0 1 1 2 1 0 0 0 1 0 0 0;
    0 0 2 0 0 0 0 0 0 1 2 0 1 0 0 0 0 0 0 0 0 16 15 20 9 6 11 14;
    4 30 9 24 9 6 16 7 0 0 1 0 18 4 0 0 0 0 0 0 0 0 0 0 2 0 0 0;
    60 1 29 7 2 11 30 2 26 22 95 96 24 14 0 0 0 0 0 0 1 2 6 3 11 0 1 6;
    4 9 1 25 17 34 16 3 0 0 0 0 22 32 3 4 2 0 3 2 2 0 0 0 6 0 0 0]

@testset "ZIP n_init spider subset (#1116)" begin
    Y = ZIPNINIT1116_SPIDER_Y
    pf = fit_poisson_gllvm(Y; K = 2)
    f1 = fit_zip_gllvm(Y; K = 2)
    @test f1.loglik >= pf.loglik - 1e-6

    f2 = fit_zip_gllvm(Y; K = 2, n_init = 2)
    @test f2.loglik >= f1.loglik - 1e-9
    @test f2.converged
    @test f2.loglik > f1.loglik + 1.0
    @test fit_gllvm(Y; family = ZIPoisson(), K = 2, n_init = 2).loglik == f2.loglik
end

# An explicit `iterations` is a hard cap. The #1116 continuation above (one more
# L-BFGS from the best point, budget `2 * iterations`) runs only when the caller
# leaves `iterations` at its default. Scheduling that second solve on top of a
# caller cap of `cap` raises the total to `3 * cap`.
@testset "explicit ZIP iterations cap is not extended (#1116)" begin
    Y = [0 1 0 4 0 2 1 3;
         3 0 0 1 5 0 2 1;
         0 0 2 0 0 6 1 2]
    cap = 4
    for fitfun in (
            () -> fit_zip_gllvm(Y; K = 1, iterations = cap),
            () -> fit_gllvm(Y; family = ZIPoisson(), K = 1, iterations = cap),
        )
        empty!(ZIPNINIT1116_CAP_BUDGETS)
        ZIPNINIT1116_CAP_SPY[] = true
        fit = try
            fitfun()
        finally
            ZIPNINIT1116_CAP_SPY[] = false
        end
        budgets = copy(ZIPNINIT1116_CAP_BUDGETS)
        @test fit.iterations <= cap
        @test cap in budgets
        @test maximum(budgets) <= cap
    end
end