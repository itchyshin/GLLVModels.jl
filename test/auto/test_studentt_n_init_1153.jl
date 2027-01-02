# Issue #1153: the single default start of fit_studentt_gllvm can end below the highest
# maximum while reporting converged = true. With the shared scale (disp_group = :shared)
# the seed-2 draw of the issue ends near -234.36; random loading starts reach about -229.2 or higher.
# `n_init` (opt-in, default 1) keeps the best of several starts.
using Test, DelimitedFiles, GLLVModels, Logging

@testset "Student-t n_init (#1153)" begin
    Y = readdlm(joinpath(@__DIR__, "..", "fixtures", "studentt_default_start_1153", "Y.csv"), ',', Float64)
    f1 = fit_studentt_gllvm(Y; K = 2)
    f6 = fit_studentt_gllvm(Y; K = 2, n_init = 6)
    # Which maximum a start reaches depends on rounding (Julia version, --check-bounds);
    # six starts reached between -229.52 and -228.84 and one start between -235.25 and
    # -234.35 in the runs on 1.10 and 1.13.
    @test f6.loglik >= -230.0
    @test f6.loglik > f1.loglik + 4
    # f6.converged is not asserted: since the stationarity test (refs #505) every one of the
    # six starts is refused on 1.13, each with a higher point nearby (by 0.003 to 0.6).
    # With no converged start, the refused ones are ranked by log-likelihood.
    one = fit_studentt_gllvm(Y; K = 2, n_init = 1)
    @test one.loglik == f1.loglik && one.Λ == f1.Λ
    # the front door (one scale per trait there) passes the keyword on
    g = fit_gllvm(Y; family = StudentTFamily(), K = 2, n_init = 2)
    s2 = fit_studentt_gllvm(Y; K = 2, disp_group = :species, n_init = 2)
    @test g.loglik == s2.loglik
    @test s2.loglik >= -228.1887
    @test_throws ArgumentError fit_studentt_gllvm(Y; K = 2, n_init = 0)

    # A fit flagged only for ν at the Gaussian limit is not passed over for a lower one.
    cand(ll, converged, nu_boundary) = (; loglik = ll, converged, nu_boundary)
    better = GLLVModels._studentt_better_start
    @test better(cand(-228.0, false, true), cand(-234.0, true, false))
    @test !better(cand(-234.0, true, false), cand(-228.0, false, true))
    @test !better(cand(-228.0, false, false), cand(-234.0, true, false))
end

# A scale running to zero lifts the log-likelihood without limit, so such a start must not be
# kept over one that describes the data.
@testset "Student-t n_init ranks a run-away start last" begin
    Y = [1.0 2.0 4.0 3.0; 10.0 30.0 20.0 40.0]
    cand(ll, converged, σ; nu_boundary = false) = (; loglik = ll, converged, nu_boundary, σ)
    better(a, b) = GLLVModels._studentt_better_start(a, b, Y)
    proper = cand(-20.0, true, 0.5)
    for runaway in (cand(95.0, false, 1e-5),
                    cand(95.0, false, 1e-5; nu_boundary = true),   # ν at the limit too
                    cand(95.0, false, [0.5, 1e-4]))                # one trait's σ
        @test better(proper, runaway)
        @test !better(runaway, proper)
        @test better(cand(-30.0, false, 0.5), runaway)             # also over an unconverged fit
    end
    # A converged fit with a small σ (nearly noise-free data) is ranked as before.
    @test better(cand(95.0, true, 1e-5), proper)
    # Two run-away fits are ranked as before.
    @test better(cand(95.0, false, 1e-5), cand(90.0, false, 1e-5))
    # Each trait's σ is compared with that trait's own spread, not the pooled one.
    @test !GLLVModels._studentt_runaway(cand(0.0, false, [2e-3, 2e-2]), Y)
    @test GLLVModels._studentt_runaway(cand(0.0, false, [5e-4, 2e-2]), Y)

    # A response with 60% zeros. Some starts run σ to about 1e-6 of the spread and end with the
    # highest log-likelihood (about 43.6); others stay away from zero.
    Z = [0.0 0.0 3.12 0.75 -0.04 1.5 0.0 -1.8 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.98
         0.0 -1.15 0.0 0.0 -0.6 0.0 0.0 0.0 0.0 0.0 0.22 -0.79 0.0 0.88 0.0 1.81
         -1.14 0.54 -1.23 1.15 0.0 -0.35 0.0 -1.54 -0.54 -0.9 -0.14 0.0 0.0 0.0 1.16 0.0
         0.0 0.02 0.0 0.0 0.0 -0.58 0.35 0.0 0.21 0.0 0.37 0.51 0.0 0.0 0.0 0.24]
    logger = Test.TestLogger(min_level = Logging.Warn)
    fit = with_logger(() -> fit_studentt_gllvm(Z; K = 1, n_init = 6), logger)
    @test !GLLVModels._studentt_runaway(fit, Z)
    # Only the warnings of the returned fit are shown: at most one about an unsettled scale,
    # and it names that fit's σ.
    scale = [string(r.message) for r in logger.logs if occursin("did not settle", string(r.message))]
    @test length(scale) <= 1
    @test all(m -> occursin("σ = $(fit.σ)", m), scale)
end

@testset "Student-t n_init shows the warnings of the returned start only" begin
    starts = [(; id = 1, ll = 1.0), (; id = 2, ll = 3.0), (; id = 3, ll = 2.0)]
    fitter(Y; s) = (@warn "start $(starts[s].id)"; starts[s])
    search(f) = argmax(c -> c.ll, [f(nothing; s = s) for s in 1:3])
    best = @test_logs (:warn, "start 2") GLLVModels._log_chosen_start_only(search, fitter)
    @test best.id == 2
end

@testset "Student-t unknown keyword names the public function" begin
    Y = [1.0 2.0 4.0 3.0; 10.0 30.0 20.0 40.0]
    for n_init in (1, 2)
        err = try
            fit_studentt_gllvm(Y; K = 1, n_init, disp_grup = :species)
            nothing
        catch e
            e
        end
        @test err isa MethodError
        msg = sprint(showerror, err)
        @test occursin("fit_studentt_gllvm", msg)
        @test occursin("disp_grup", msg)
        @test !occursin("_fit_studentt_gllvm_start(", first(split(msg, "Closest candidates")))
    end
    # The list of accepted keywords is that of the single-start fitter.
    start = only(methods(GLLVModels._fit_studentt_gllvm_start))
    @test sort(collect(GLLVModels._STUDENTT_KEYWORDS)) == sort(filter(!=(:K), Base.kwarg_decl(start)))
end

# A converged start must be kept over an unconverged one with a higher log-likelihood whose σ is
# small but above the run-away threshold. The fits are made up: on a real table, whether a start
# converges depends on rounding (Julia version, --check-bounds).
@testset "Student-t n_init keeps a converged start over a higher unconverged one" begin
    Y = [1.0 2.0 4.0 3.0; 10.0 30.0 20.0 40.0]
    fit(ll, converged, σ) = (; loglik = ll, converged, nu_boundary = false, σ)
    low, high = fit(-75.6, true, [0.6, 6.0]), fit(-71.1, false, [4e-3, 6.0])
    @test !GLLVModels._studentt_runaway(high, Y)
    for made_up in ([low, high, high], [high, low, high], [high, high, low])
        queue = copy(made_up)
        kept = GLLVModels._best_of_starts((Y; kwargs...) -> popfirst!(queue), Y, 1, 3, (;);
            better = (a, b) -> GLLVModels._studentt_better_start(a, b, Y))
        @test isempty(queue)
        @test kept === low
    end
end
