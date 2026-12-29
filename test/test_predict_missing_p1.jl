# gllvm-parity-tag: P1
#
# Numeric twin of gllvmTMB's predict_missing() at P1 (9539352f66f2db2cc26b1c393e67212a359b60c9),
# row postfit/POSTFIT-SURFACE-predict_missing. No R at test time: R's recorded values are read from
# test/fixtures/predict_missing_p1.toml (generated once by test/fixtures/gen_predict_missing_p1.R
# against a lane-local gllvmTMB install at the pin; it records R version, commit and the data
# sha256).
#
# Fixture: the data of test/fixtures/ns_numeric_p1.toml [main] (p = 6 traits, n = 200 units,
# UNCENTRED), with 69 cells masked: traits 2 and 5 in every unit u with u % 10 == 3, trait 1 in
# every unit with u % 7 == 4. The mask is recorded in the fixture and read back here.
# R: value ~ 0 + trait + latent(0 + trait | unit, d = 2, unique = FALSE) with
# miss_control(response = "include"), so the masked cells stay in the likelihood as unobserved
# cells; predict_missing(fit) returns the fitted linear predictor (trait mean plus
# Lambda * posterior-mode score given the unit's observed cells) at each masked cell.
# <-> fit_gaussian_gllvm(Y; K = 2, X = one-hot trait design, mask = mask) and
#     predict_missing(fit, Y; mask = mask). The Julia fit takes the trait means through an
# explicit one-hot X (with X = nothing the masked Gaussian route fits a zero-mean model).
# Both fits converge to the same optimum (log-likelihoods compared). The R fit converged with a
# positive-definite Hessian (asserted).
#
# Limits, disclosed: the mask pattern was chosen when many masks made
# fit_gaussian_gllvm(...; mask) throw PosDefException (Cholesky in _gaussian_data_nll); that
# robustness bug is fixed (#716, test/test_masked_gaussian_posdef.jl). The mask here is benign (light missingness, at most three masked cells per unit), so this twin does
# not cover heavy or irregular missingness. Under the Gaussian identity link the response-scale
# values equal the link-scale values, so the :response check exercises that path but adds no
# independent numeric evidence.
using Test
using GLLVModels
using TOML
using SHA

const _PM_DIR = joinpath(@__DIR__, "fixtures")

@testset "predict_missing twin: gllvmTMB P1 (9539352f6)" begin
    pmf = joinpath(_PM_DIR, "predict_missing_p1.toml")
    nsf = joinpath(_PM_DIR, "ns_numeric_p1.toml")
    if !(isfile(pmf) && isfile(nsf))
        @warn "predict_missing P1 fixture absent; twin gate NOT RUN" pmf
        @test_skip false
    else
        fx = TOML.parsefile(pmf)
        ns = TOML.parsefile(nsf)
        @test fx["gllvmtmb_commit"] == "9539352f66f2db2cc26b1c393e67212a359b60c9"
        m = fx["main"]
        dp = joinpath(_PM_DIR, m["data_file"])
        @test bytes2hex(sha256(read(dp))) == m["data_sha256"]
        @test m["converged"] && m["pd_hessian"]
        tn = String.(ns["trait_names"])
        p, n = Int(ns["p"]), Int(ns["n_unit"])
        Y = zeros(Float64, p, n)
        open(dp) do io
            readline(io)
            for line in eachline(io)
                isempty(line) && continue
                a = split(line, ",")
                Y[findfirst(==(strip(a[2], '"')), tn), parse(Int, strip(a[1], '"'))] = parse(Float64, a[3])
            end
        end
        mu = Int.(m["masked_unit"]); mt = Int.(m["masked_trait"])
        @test length(mu) == length(mt) == Int(m["n_masked"])
        mask = trues(p, n)
        for i in eachindex(mu)
            mask[mt[i], mu[i]] = false
        end
        @test count(!, mask) == Int(m["n_masked"])
        X = zeros(Float64, p, n, p)
        for t in 1:p
            X[t, :, t] .= 1.0
        end
        Ym = copy(Y)
        Ym[.!mask] .= 0.0                  # the masked values are never read
        # The claim is the R logLik/predict twin, not production g_tol = 1e-6.
        fit = fit_gaussian_gllvm(Ym; K = 2, X = X, mask = mask, g_tol = 1e-3)
        @test fit.converged
        @test isapprox(fit.logLik, Float64(m["loglik"]); atol = 1e-6, rtol = 0)   # same optimum as R's masked fit

        out = predict_missing(fit, Ym; mask = mask, type = :link)
        # same cells, same order as R's rows (R: model_row ascending = unit, then trait)
        @test out.col == mu
        @test out.row == mt
        r_link = Float64.(m["est_link"])
        # the R values are not degenerate: not one constant, not zero, and they vary across traits
        @test length(unique(round.(r_link; digits = 3))) > length(r_link) ÷ 2
        @test maximum(abs, r_link) > 0.5
        @test isapprox(out.est, r_link; atol = 1e-5, rtol = 0)   # predict_missing, link scale
        # identity link: R's response-scale values are the link-scale values
        outr = predict_missing(fit, Ym; mask = mask, type = :response)
        @test isapprox(outr.est, Float64.(m["est_response"]); atol = 1e-5, rtol = 0)   # predict_missing, response scale
        # a masked cell's prediction does not read its own value
        Y2 = copy(Y)
        Y2[.!mask] .= 123.0
        out2 = predict_missing(fit, Y2; mask = mask, type = :link)
        @test isapprox(out2.est, out.est; atol = 1e-8, rtol = 0)
        # mask = nothing means every cell observed, so no rows (R's zero-argument call instead reads
        # the mask stored in the fit; Julia's fit does not store one, see the predict_missing docstring)
        @test isempty(predict_missing(fit, Ym).est)

        retained = GLLVModels.WideGaussianFit(fit, Ym, X, tn, collect(1:n))
        quad = predict_missing(retained; se = true)
        joint = predict_missing(retained; se = true, se_route = :joint)
        joint_load = predict_missing(retained; se = true, se_route = :joint_load)
        @test quad.est == joint.est == joint_load.est
        @test quad.est ≈ out.est
        @test quad.response == tn[out.row]
        @test quad.unit == out.col
        @test all(quad.se_prediction .> quad.se_confidence)
        @test all(joint.se_prediction .> joint.se_confidence)
        @test all(joint_load.se_prediction .> joint_load.se_confidence)
        @test any(abs.(quad.se_confidence - joint.se_confidence) .> 1e-6)
        @test any(abs.(joint.se_confidence - joint_load.se_confidence) .> 1e-6)
        settings = (; se = true, se_route = :sim, n_sim = 64, sim_seed = 681)
        sim = predict_missing(retained; settings...)
        @test sim == predict_missing(retained; settings...)
        @test sim.est == joint_load.est
        @test sim.model_row == joint_load.model_row
        @test all(sim.q_lo_conf .<= sim.q_lo_conf90 .<= sim.q_hi_conf90 .<= sim.q_hi_conf)
        @test all(sim.q_lo_pred .<= sim.q_lo_pred90 .<= sim.q_hi_pred90 .<= sim.q_hi_pred)
        data = fit.integration.data
        unmeasured = GLLVModels.AGHQGaussianData(data.responses, falses(size(data.mask)),
                                                 data.offset, data.design)
        @test_throws ArgumentError GLLVModels._gaussian_missing_boot_reml(fit, unmeasured)

    end
end

@testset "Retained Gaussian missing-response rows" begin
    data = (station = [70, 20, 60, 10, 50, 30],
            a = [1.0, missing, 3.0, 4.0, missing, 5.0],
            b = [3.5, 4.0, 2.5, 5.5, missing, 6.0])
    include_policy = miss_control(response = "include")
    include_fit = gllvm(:(responses(a, b) ~ 1), data; unit = :station, missing = include_policy)
    report = predict_missing(include_fit; se = true)
    @test report.original_row == [2, 5, 5]
    @test report.model_row == [3, 9, 10]
    @test report.station == [20, 50, 50]
    @test report.response == ["a", "a", "b"]
    @test report.est ≈ [3.25, 3.25, 4.3]
    @test all(report.se_prediction .> report.se_confidence)
    @test predict_missing(include_fit; format = :r_table).trait == report.response

    drop_fit = gllvm(:(responses(a, b) ~ 1), data; unit = :station, missing = miss_control())
    @test isempty(predict_missing(drop_fit).est)
    @test nobs(include_fit) == nobs(drop_fit) == 9
    @test loglikelihood(include_fit) == loglikelihood(drop_fit)
end

@testset "Gaussian missing-response bootstrap refit counts" begin
    point = [5.0, 2.0]
    eta_pivots = [1.0 3.0 999.0 999.0; -2.0 0.0 999.0 999.0]
    obs_pivots = [0.0 4.0 999.0 999.0; -3.0 1.0 999.0 999.0]
    report = @test_logs (:warn, r"Only 1 of 4 bootstrap refits converged") begin
        GLLVModels._gaussian_missing_bootstrap_summary(point, eta_pivots, obs_pivots, 1)
    end
    @test report.n_boot_ok == [1, 1]
    @test all(all(isnan, column) for (key, column) in pairs(report) if key != :n_boot_ok)

    half = GLLVModels._gaussian_missing_bootstrap_summary(point, eta_pivots, obs_pivots, 2)
    @test half.n_boot_ok == [2, 2]
    @test half.se_confidence ≈ fill(sqrt(2), 2)
    @test half.se_prediction ≈ fill(sqrt(8), 2)
    @test half.q_lo_conf ≈ [2.05, 2.05]
    @test half.q_hi_pred ≈ [4.90, 4.90]
end
