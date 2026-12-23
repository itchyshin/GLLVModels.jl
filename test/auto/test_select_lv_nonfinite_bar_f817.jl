using GLLVModels, Test

# select_lv rejects a K whose log-likelihood falls below the best smaller K (a K model
# nests every smaller one). A fit whose log-likelihood was NaN or +Inf was accepted and
# became the bar: max(bar, NaN) is NaN, every later comparison with NaN is false, so each
# larger K was accepted whatever its log-likelihood, and could be chosen.
struct _SelF817Fit
    ll::Float64
    np::Int
    aic_val::Float64
end
GLLVModels._loglik(f::_SelF817Fit) = f.ll
GLLVModels._nparams(f::_SelF817Fit) = f.np
GLLVModels.StatsAPI.aic(f::_SelF817Fit) = f.aic_val
GLLVModels.StatsAPI.bic(f::_SelF817Fit, ::AbstractMatrix; mask = nothing) = f.aic_val + 5
GLLVModels.StatsAPI.bic(f::_SelF817Fit, n::Integer) = f.aic_val + 5

@testset "select_lv: a non-finite logLik does not switch off the non-monotone check" begin
    Y = zeros(4, 20)
    sweep(tbl) = select_lv(Y; Kmax = length(tbl), criterion = :aic, warm_start = false,
                           _fitter = (Y; family, K, kwargs...) -> _SelF817Fit(tbl[K].ll, 10K, tbl[K].aic))
    status(sel, k) = only(a.status for a in sel.attempts if a.K == k)

    # control: with a finite K = 2 the collapsed K = 3 is rejected (true on main as well)
    sel = sweep([(ll = -100.0, aic = 210.0), (ll = -99.0, aic = 215.0), (ll = -500.0, aic = 50.0)])
    @test status(sel, 3) === :nonmonotone
    @test sel.best_k == 1

    for bad in (NaN, Inf)
        # K = 3 is 400 log-likelihood units below K = 1 and carries the smallest AIC
        sel = sweep([(ll = -100.0, aic = 210.0), (ll = bad, aic = NaN), (ll = -500.0, aic = 50.0)])
        @test status(sel, 3) === :nonmonotone
        @test !(3 in sel.K)
        @test sel.best_k == 1
        @test 2 in sel.K                                   # the non-finite fit stays in the table
        @test occursin("not finite", only(a.message for a in sel.attempts if a.K == 2))

        # a later K above the finite bar is still accepted and can win
        sel = sweep([(ll = -100.0, aic = 210.0), (ll = bad, aic = NaN), (ll = -90.0, aic = 50.0)])
        @test status(sel, 3) === :ok
        @test sel.best_k == 3

        # non-finite at K = 1: the bar starts at the first finite fit
        sel = sweep([(ll = bad, aic = NaN), (ll = -100.0, aic = 210.0), (ll = -500.0, aic = 50.0)])
        @test status(sel, 2) === :ok
        @test status(sel, 3) === :nonmonotone
        @test sel.best_k == 2
    end
end
