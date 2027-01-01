# Issue #1422: all-zero Poisson GLLVM is not reported converged, and the warning says so.
using Test, GLLVModels, Distributions, Random

@testset "All-zero Poisson fit is not converged (#1422)" begin
    Y = zeros(Int, 6, 45)
    fit = fit_gllvm(Y; family = Poisson(), K = 2, iterations = 80)
    @test isfinite(fit.loglik)
    @test !fit.converged

    # Predictor-informed route.
    Xlv = reshape(sin.(1:45), :, 1)
    fx = fit_poisson_gllvm(Y; K = 1, X_lv = Xlv, iterations = 80)
    @test isfinite(fx.loglik)
    @test !fx.converged

    # Only observed cells count: a non-zero value under `mask = false` or a zero weight
    # does not make the data informative.
    Ym = copy(Y); Ym[2, 7] = 3
    M = trues(size(Y)); M[2, 7] = false
    @test !fit_poisson_gllvm(Ym; K = 1, mask = M, iterations = 80).converged
    @test !fit_poisson_gllvm(Ym; K = 1, weights = Float64.(M), iterations = 80).converged
    # A species with no weighted cell is not identified: refused, as when it is masked out (#1832).
    W = ones(size(Y)); W[3, :] .= 0
    @test_throws ArgumentError fit_poisson_gllvm(Y; K = 1, weights = W, iterations = 80)
end

@testset "One all-zero species leaves the verdict to the optimiser (#1422)" begin
    rng = Random.Xoshiro(20261113)
    Y = [rand(rng, Poisson(exp(0.8 + 0.5 * sin(i + 2j)))) for i in 1:6, j in 1:50]
    @test fit_poisson_gllvm(Y; K = 1).converged
    Y[2, :] .= 0
    @test fit_poisson_gllvm(Y; K = 1).converged
end

@testset "select_lv refuses an all-zero Poisson response with a clear message (#1422)" begin
    Y = zeros(Int, 5, 30)
    message(f) = try f(); "" catch e; sprint(showerror, e) end
    clear(msg) = occursin("select_lv", msg) && occursin("every observed count in Y is zero", msg)
    @test clear(message(() -> select_lv(Y; family = Poisson(), Kmax = 2)))
    @test clear(message(() -> select_lv(Y; family = Poisson(), Kmax = 2, require_converged = true)))
    @test clear(message(() -> fit_gllvm(Y; family = Poisson())))      # K omitted: the same sweep

    # Only observed cells count.
    Ym = copy(Y); Ym[2, 7] = 3
    M = trues(size(Y)); M[2, 7] = false
    @test clear(message(() -> select_lv(Ym; family = Poisson(), Kmax = 1, mask = M)))

    # Another failure keeps its own message.
    stub(Y; kwargs...) = error("stand-in failure")
    @test occursin("stand-in failure",
                   message(() -> select_lv(Ym; family = Poisson(), Kmax = 1, _fitter = stub)))
end

@testset "Bootstrap leaves out all-zero replicates (#1422)" begin
    Y = zeros(Int, 1, 20); Y[1, 4] = 1        # one count: about a third of the replicates are all zero
    fit = fit_poisson_gllvm(Y; K = 1)
    @test fit.converged
    ci = confint(fit, Y; method = :bootstrap, n_boot = 40, seed = 5, parm = "beta")
    @test 0 < ci.n_converged < 40
    @test all(isfinite, ci.lower) && all(isfinite, ci.upper)
end

@testset "The warning agrees with the flag (#1422)" begin
    # Every call of the test: the fit and the text of its all-zero-column warning.
    function warned(f)
        logs, fit = Test.collect_test_logs(f; min_level = Base.CoreLogging.Warn)
        texts = [string(l.message) for l in logs]
        return fit, only(filter(m -> occursin("have no non-zero count in any observed cell", m), texts))
    end
    says_false(m) = occursin("reported as not converged (`converged = false`)", m)
    says_true(m) = occursin("`converged = true` does not mean it is identified", m)

    # Every species all zero: the fit reports false.
    Y = zeros(Int, 6, 45)
    Ym = copy(Y); Ym[2, 7] = 3
    M = trues(size(Y)); M[2, 7] = false
    for f in (() -> fit_gllvm(Y; family = Poisson(), K = 2, iterations = 80),
              () -> fit_poisson_gllvm(Y; K = 1, n_init = 2, iterations = 80),
              () -> fit_poisson_gllvm(Y; K = 1, X_lv = reshape(sin.(1:45), :, 1), iterations = 80),
              () -> fit_poisson_gllvm(Ym; K = 1, mask = M, iterations = 80),
              () -> fit_poisson_gllvm(Ym; K = 1, weights = Float64.(M), iterations = 80),
              () -> fit_poisson_gllvm(Y; K = 1, aghq = 5, iterations = 80))
        fit, text = warned(f)
        @test !fit.converged
        @test says_false(text)
        @test !says_true(text)
    end

    # One species all zero: the fit reports true, and the text stays as it was.
    rng = Random.Xoshiro(20261113)
    Y1 = [rand(rng, Poisson(exp(0.8 + 0.5 * sin(i + 2j)))) for i in 1:6, j in 1:50]
    Y1[2, :] .= 0
    fit, text = warned(() -> fit_poisson_gllvm(Y1; K = 1))
    @test fit.converged
    @test says_true(text)
    @test !says_false(text)
end
