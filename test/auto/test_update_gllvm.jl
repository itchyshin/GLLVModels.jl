using GLLVModels, Test, Random, Distributions, Statistics
using StatsModels: @formula

@testset "update(fit::GllvmFit, ...)" begin
    @testset "prior-table fit replay reproduces exact fit" begin
        rng = MersenneTwister(20261226)
        p, n = 3, 28
        names = ["oak", "pine", "birch"]
        Y = [0.4, -0.3, 1.1] .+ 0.65 .* randn(rng, p, n)
        Y_orig = copy(Y)

        priors = (
            prior = ["normal(0.25, 0.8)", "gamma(0.9, 2.5)"],
            class = ["fixef", "residual_sd"],
            coef = ["oak::(Intercept)", "(Intercept)"],
            dpar = ["mu", "sigma"],
            scale = ["link", "natural_sd"],
        )
        fit = fit_gllvm(Y; family = Normal(), K = 0, priors = priors,
            response_names = names, g_tol = 1e-8, iterations = 400)
        @test fit isa GllvmFit
        @test fit.converged

        # Mutating the caller's matrix after fitting must not affect replay.
        Y[1, 1] += 100.0
        replayed = update(fit)
        @test replayed isa GllvmFit
        @test replayed.converged
        @test abs(replayed.logLik - fit.logLik) <= 1e-10
        @test maximum(abs, coef(replayed) .- coef(fit)) <= 1e-10
        @test abs(replayed.pars.σ_eps - fit.pars.σ_eps) <= 1e-10
        @test replayed.prior_metadata.resolved_targets == fit.prior_metadata.resolved_targets
        @test abs(replayed.prior_metadata.fixed_effect_penalty -
                  fit.prior_metadata.fixed_effect_penalty) <= 1e-10
        @test abs(replayed.prior_metadata.residual_sd_penalty -
                  fit.prior_metadata.residual_sd_penalty) <= 1e-10
        @test abs(replayed.prior_metadata.total_penalty -
                  fit.prior_metadata.total_penalty) <= 1e-10
        @test abs(replayed.prior_metadata.objective -
                  fit.prior_metadata.objective) <= 1e-10

        # Student-t prior replay.
        t_priors = (
            prior = ["student_t(0.0, 1.2, 4.0)"],
            class = ["fixef"],
            coef = ["pine::(Intercept)"],
            dpar = ["mu"],
            scale = ["link"],
        )
        t_fit = fit_gllvm(Y_orig; family = Normal(), K = 0, priors = t_priors,
            response_names = names, g_tol = 1e-8)
        t_rep = update(t_fit)
        @test abs(t_rep.logLik - t_fit.logLik) <= 1e-10
        @test maximum(abs, coef(t_rep) .- coef(t_fit)) <= 1e-10
        @test abs(t_rep.prior_metadata.fixed_effect_penalty -
                  t_fit.prior_metadata.fixed_effect_penalty) <= 1e-10

        # Replay for control = gllvmTMBcontrol(fixed_effect_priors = ...) and sd = Inf.
        spec_fep = (coefficient = ["pine"], mean = [0.5], sd = [0.4])
        ctrl_fit = fit_gllvm(Y_orig; family = Normal(), K = 0, response_names = names,
            control = gllvmTMBcontrol(fixed_effect_priors = spec_fep), g_tol = 1e-8)
        ctrl_rep = update(ctrl_fit)
        @test abs(ctrl_rep.logLik - ctrl_fit.logLik) <= 1e-10
        @test maximum(abs, coef(ctrl_rep) .- coef(ctrl_fit)) <= 1e-10
        @test abs(ctrl_rep.prior_metadata.fixed_effect_penalty -
                  ctrl_fit.prior_metadata.fixed_effect_penalty) <= 1e-10

        inf_fit = fit_gllvm(Y_orig; family = Normal(), K = 0, response_names = names,
            fixed_effect_priors = (coefficient = ["oak"], mean = [0.0], sd = [Inf]))
        inf_rep = update(inf_fit)
        @test abs(inf_rep.logLik - inf_fit.logLik) <= 1e-10
        @test maximum(abs, coef(inf_rep) .- coef(inf_fit)) <= 1e-10
        @test inf_rep.prior_metadata.total_penalty == 0.0

        # Formula intercept-only Gaussian prior-table fit replays identically.
        f_fit = gllvm(@formula(y ~ 1), Y_orig, NamedTuple(); family = Normal(), K = 0,
            priors = priors, response_names = names, g_tol = 1e-8)
        f_rep = update(f_fit)
        @test abs(f_rep.logLik - f_fit.logLik) <= 1e-10
        @test maximum(abs, coef(f_rep) .- coef(f_fit)) <= 1e-10
    end

    @testset "prior-table fit overrides" begin
        rng = MersenneTwister(20261227)
        p, n = 3, 30
        names = ["oak", "pine", "birch"]
        Y1 = [0.2, -0.5, 0.9] .+ 0.7 .* randn(rng, p, n)
        Y2 = Y1 .+ 1.5

        priors_weak = (
            prior = ["normal(0.0, 2.0)"],
            class = ["fixef"],
            coef = ["oak::(Intercept)"],
            dpar = ["mu"],
            scale = ["link"],
        )
        priors_strong = (
            prior = ["normal(3.0, 0.2)"],
            class = ["fixef"],
            coef = ["oak::(Intercept)"],
            dpar = ["mu"],
            scale = ["link"],
        )

        fit = fit_gllvm(Y1; family = Normal(), K = 0, priors = priors_weak,
            response_names = names, g_tol = 1e-8, iterations = 350)

        # Override priors: keeps Y1, response_names, g_tol, iterations.
        updated_p = update(fit; priors = priors_strong)
        direct_p = fit_gllvm(Y1; family = Normal(), K = 0, priors = priors_strong,
            response_names = names, g_tol = 1e-8, iterations = 350)
        @test abs(updated_p.logLik - direct_p.logLik) <= 1e-10
        @test maximum(abs, coef(updated_p) .- coef(direct_p)) <= 1e-10
        @test abs(coef(updated_p)[1] - 3.0) < abs(coef(fit)[1] - 3.0)

        # Chained update replays the updated prior fit identically.
        chained = update(updated_p)
        @test abs(chained.logLik - updated_p.logLik) <= 1e-10
        @test maximum(abs, coef(chained) .- coef(updated_p)) <= 1e-10

        # Override via fixed_effect_priors and control replaces saved priors cleanly.
        fep_spec = (coefficient = ["birch"], mean = [-2.0], sd = [0.25])
        upd_fep = update(fit; fixed_effect_priors = fep_spec)
        upd_ctrl = update(fit; control = gllvmTMBcontrol(fixed_effect_priors = fep_spec))
        dir_fep = fit_gllvm(Y1; family = Normal(), K = 0, response_names = names,
            fixed_effect_priors = fep_spec, g_tol = 1e-8, iterations = 350)
        @test abs(upd_fep.logLik - dir_fep.logLik) <= 1e-10
        @test abs(upd_ctrl.logLik - dir_fep.logLik) <= 1e-10
        @test maximum(abs, coef(upd_fep) .- coef(dir_fep)) <= 1e-10

        # Override Y (both keyword and positional) keeps priors & options.
        upd_y_kw = update(fit; Y = Y2)
        upd_y_pos = update(fit, Y2)
        dir_y2 = fit_gllvm(Y2; family = Normal(), K = 0, priors = priors_weak,
            response_names = names, g_tol = 1e-8, iterations = 350)
        @test abs(upd_y_kw.logLik - dir_y2.logLik) <= 1e-10
        @test abs(upd_y_pos.logLik - dir_y2.logLik) <= 1e-10
        @test maximum(abs, coef(upd_y_kw) .- coef(dir_y2)) <= 1e-10

        # Override optimizer and g_tol while keeping data & priors.
        upd_opt = update(fit; optimizer = :bfgs, g_tol = 1e-9, iterations = 250)
        @test upd_opt.converged
        @test abs(upd_opt.logLik - fit.logLik) <= 1e-8
        @test upd_opt.pars.update_call.optimizer === :bfgs
        @test upd_opt.pars.update_call.g_tol == 1e-9
        @test upd_opt.pars.update_call.iterations == 250

        # Dropping priors and increasing K refits an unpenalized Gaussian GLLVM.
        upd_unpen = update(fit; priors = nothing, K = 1)
        @test upd_unpen isa GllvmFit
        @test upd_unpen.model.K == 1
        @test upd_unpen.prior_metadata === nothing
        @test upd_unpen.pars.mean_design === :trait_intercepts

        # Overriding K = 1 while retaining Gaussian prior table hits fit_gllvm's contract error.
        @test_throws ArgumentError update(fit; K = 1)

        # Switching family to Binomial with a prior table works cleanly.
        Y_bin = Int.(rand(MersenneTwister(20261228), p, n) .< 0.5)
        bin_priors = (
            prior = ["normal(0.0, 1.5)"],
            class = ["fixef"],
            coef = ["oak::(Intercept)"],
            dpar = ["mu"],
            scale = ["link"],
        )
        upd_bin = update(fit; family = Binomial(), Y = Y_bin, K = 1,
            priors = bin_priors, iterations = 80)
        @test upd_bin isa GllvmCovFit
        @test upd_bin.prior_metadata !== nothing
    end

    @testset "evaluate = false returns reconstructed call without fitting" begin
        rng = MersenneTwister(20261229)
        p, n = 3, 24
        names = ["sp1", "sp2", "sp3"]
        Y = randn(rng, p, n)
        priors = (
            prior = ["normal(0.0, 1.0)"],
            class = ["fixef"],
            coef = ["sp1::(Intercept)"],
            dpar = ["mu"],
            scale = ["link"],
        )
        fit = fit_gllvm(Y; family = Normal(), K = 0, priors = priors,
            response_names = names, g_tol = 1e-7, iterations = 250)

        spec = update(fit; evaluate = false)
        @test spec isa NamedTuple
        @test keys(spec) == (:fn, :Y, :kwargs)
        @test spec.fn === fit_gllvm
        @test spec.Y == Y
        @test spec.kwargs.family == Normal()
        @test spec.kwargs.K == 0
        @test spec.kwargs.response_names == names
        @test spec.kwargs.g_tol == 1e-7
        @test spec.kwargs.iterations == 250
        @test spec.kwargs.priors.prior == ["normal(0.0, 1.0)"]

        # Executing the returned spec reproduces the exact fit.
        from_spec = spec.fn(spec.Y; spec.kwargs...)
        @test abs(from_spec.logLik - fit.logLik) <= 1e-12
        @test maximum(abs, coef(from_spec) .- coef(fit)) <= 1e-12

        # Mutating spec.Y does not corrupt fit's saved data.
        spec.Y[1, 1] += 50.0
        @test update(fit; evaluate = false).Y == Y

        # Overrides with evaluate = false do not run optimization (even if invalid for optimizer).
        new_priors = (
            prior = ["normal(1.0, 0.5)"],
            class = ["fixef"],
            coef = ["sp2::(Intercept)"],
            dpar = ["mu"],
            scale = ["link"],
        )
        spec2 = update(fit; priors = new_priors, g_tol = 1e-9, evaluate = false)
        @test spec2.kwargs.priors === new_priors
        @test spec2.kwargs.g_tol == 1e-9
        @test spec2.kwargs.iterations == 250
        @test spec2.kwargs.K == 0
        @test spec2.kwargs.response_names == names

        refit_direct = update(fit; priors = new_priors, g_tol = 1e-9)
        refit_from_spec2 = spec2.fn(spec2.Y; spec2.kwargs...)
        @test abs(refit_from_spec2.logLik - refit_direct.logLik) <= 1e-12
        @test maximum(abs, coef(refit_from_spec2) .- coef(refit_direct)) <= 1e-12

        # Non-Bool evaluate is refused with ArgumentError.
        @test_throws ArgumentError update(fit; evaluate = 1)
        @test_throws ArgumentError update(fit; evaluate = "false")
    end

    @testset "ordinary GllvmFit refusal without Y and refit with explicit Y" begin
        rng = MersenneTwister(20261230)
        p, n = 4, 30
        Λ_true = [0.9 0.0; 0.6 0.7; -0.5 0.6; 0.3 -0.8]
        Z_true = randn(rng, 2, n)
        Y = [0.3, -0.4, 0.8, -0.2] .+ Λ_true * Z_true .+ 0.4 .* randn(rng, p, n)

        # 1. Zero-mean fit_gaussian_gllvm
        fit_zero = fit_gaussian_gllvm(Y; K = 1)
        @test fit_zero isa GllvmFit
        @test fit_zero.converged

        # Calling update(fit) without Y refuses cleanly with ArgumentError (NOT MethodError).
        err = try
            update(fit_zero)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("Y", err.msg)
        @test occursin("ordinary GllvmFit", err.msg)

        @test_throws ArgumentError update(fit_zero; K = 2)
        @test_throws ArgumentError update(fit_zero; Y = nothing)
        @test_throws ArgumentError update(fit_zero; evaluate = false)
        @test_throws ArgumentError update(fit_zero; Y = [1.0, 2.0, 3.0])
        @test_throws ArgumentError update(fit_zero, Y; Y = Y)

        # Supplying Y reproduces the fit.
        rep_kw = update(fit_zero; Y = Y)
        rep_pos = update(fit_zero, Y)
        @test rep_kw isa GllvmFit
        @test rep_kw.model.K == 1
        @test abs(rep_kw.logLik - fit_zero.logLik) <= 1e-10
        @test abs(rep_pos.logLik - fit_zero.logLik) <= 1e-10
        @test abs(rep_kw.pars.σ_eps - fit_zero.pars.σ_eps) <= 1e-10
        @test maximum(abs, sigma_y_site(rep_kw) .- sigma_y_site(fit_zero)) <= 1e-9

        # Updating rank K = 2 works via keyword and positional Y.
        fit_k2 = update(fit_zero; Y = Y, K = 2)
        fit_k2_pos = update(fit_zero, Y; K = 2)
        @test fit_k2.model.K == 2
        @test fit_k2.converged
        @test fit_k2.logLik >= fit_zero.logLik - 1e-6
        @test abs(fit_k2.logLik - fit_k2_pos.logLik) <= 1e-10

        # evaluate = false with explicit Y returns spec without fitting.
        ord_spec = update(fit_zero; Y = Y, K = 2, evaluate = false)
        @test ord_spec.fn === fit_gaussian_gllvm
        @test ord_spec.Y === Y
        @test ord_spec.kwargs.K == 2
        @test abs(ord_spec.fn(ord_spec.Y; ord_spec.kwargs...).logLik - fit_k2.logLik) <= 1e-12

        # 2. Per-trait intercept fit_gllvm(Y; family = Normal(), K = 1)
        fit_int = fit_gllvm(Y; family = Normal(), K = 1)
        @test fit_int isa GllvmFit
        @test fit_int.pars.mean_design === :trait_intercepts
        @test_throws ArgumentError update(fit_int)

        rep_int = update(fit_int; Y = Y)
        @test rep_int.pars.mean_design === :trait_intercepts
        @test abs(rep_int.logLik - fit_int.logLik) <= 1e-10
        @test maximum(abs, coef(rep_int) .- coef(fit_int)) <= 1e-10

        fit_int_k2 = update(fit_int; Y = Y, K = 2)
        @test fit_int_k2.model.K == 2
        @test fit_int_k2.pars.mean_design === :trait_intercepts
        @test fit_int_k2.logLik >= fit_int.logLik - 1e-6

        # 3. Ordinary GllvmFit with X covariates and custom optimizer / g_tol
        X = zeros(Float64, p, n, 1)
        x_site = randn(rng, n)
        for t in 1:p
            X[t, :, 1] .= x_site
        end
        fit_x = fit_gaussian_gllvm(Y; K = 1, X = X, optimizer = :bfgs, g_tol = 1e-8)
        rep_x = update(fit_x; Y = Y, X = X)
        @test abs(rep_x.logLik - fit_x.logLik) <= 1e-10
        @test maximum(abs, coef(rep_x) .- coef(fit_x)) <= 1e-10
        @test optimizer_info(rep_x).requested === :bfgs

        # A refit that leaves out an input the fit was made with is refused, not
        # silently fitted as a different model.
        @test_throws ArgumentError update(fit_x; Y = Y)
        offs = fill(0.5, p, n)
        fit_off = fit_gllvm(Y; family = Normal(), K = 1, offset = offs)
        @test_throws ArgumentError update(fit_off; Y = Y)
        @test abs(update(fit_off; Y = Y, offset = offs).logLik - fit_off.logLik) <= 1e-8
        msk = trues(p, n)
        msk[1, 1] = false
        fit_msk = fit_gllvm(Y; family = Normal(), K = 1, mask = msk)
        @test_throws ArgumentError update(fit_msk; Y = Y)
        @test abs(update(fit_msk; Y = Y, mask = msk).logLik - fit_msk.logLik) <= 1e-8

        # 4. Switching family via update(fit; Y = ..., family = Poisson(), K = 1)
        Y_counts = rand(MersenneTwister(20261231), Poisson(3.0), p, n)
        fit_pois = update(fit_zero; Y = Y_counts, family = Poisson(), K = 1)
        @test fit_pois isa PoissonFit
        @test size(fit_pois.Λ) == (p, 1)

        # 5. Upgrading an ordinary GllvmFit to a prior-table fit via update
        ptab = (prior = ["normal(0.0, 1.0)"], class = ["fixef"],
                coef = ["trait_1::(Intercept)"], dpar = ["mu"], scale = ["link"])
        fit_prior = update(fit_zero; Y = Y, K = 0, priors = ptab)
        @test fit_prior isa GllvmFit
        @test fit_prior.prior_metadata !== nothing
        # And the resulting prior-table fit can now be replayed without Y!
        @test abs(update(fit_prior).logLik - fit_prior.logLik) <= 1e-10
    end

    @testset "zero method ambiguities for update" begin
        ambs = Test.detect_ambiguities(GLLVModels; recursive = false)
        update_ambs = filter(ambs) do (m1, m2)
            m1.name === :update || m2.name === :update
        end
        @test isempty(update_ambs)
    end
end
