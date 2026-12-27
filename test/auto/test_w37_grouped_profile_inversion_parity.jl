using GLLVModels, Test

@testset "Grouped variance profile inversion at numerical limits" begin
    invert = GLLVModels._profile_invert_callback
    point = GLLVModels._profile_lr_refit
    reenters = GLLVModels._profile_trace_reenters
    receipt(v, stage, nll) = (accepted=true, objective_nll=nll, status=:accepted,
        provenance=(model=:w37, fixed_variance=v, stage=stage))
    profile(f) = (v, stage) -> receipt(v, stage, f(v) / 2)
    upper = (side=:upper, inside_v=0.0, outside_v=2.0, cutoff=1.0)
    lower = (side=:lower, inside_v=2.0, outside_v=0.0, cutoff=1.0)

    @testset "Asymmetric roots and a tight non-dyadic crossing" begin
        # gllvmTMB .profile_bounds on v = (0, .7, 1.7, 2, 2.5, 4.5),
        # mle_val = 0, mle_par = 2, crit = 0.5 gives the same analytic roots.
        f = profile(v -> ((v - 2) / (v < 2 ? 0.5 : 1.5))^2)
        for (side, edge, root) in ((:lower, 0., 1.5), (:upper, 4.5, 3.5))
            result = invert(0, f; side, inside_v=2., outside_v=edge, cutoff=1., tol_D=1e-12)
            @test result.status === :root_verified
            @test result.endpoint ≈ root atol=1e-12 rtol=0
            @test abs(result.endpoint_check.lr - 1) <= 1e-12
            @test result.bracket.inside.lr <= 1 <= result.bracket.outside.lr
            @test all(p -> min(edge, 2) <= p.fixed_variance <= max(edge, 2), result.points)
        end
        tight = invert(0, profile(v -> 3v); upper..., tol_D=eps(1.0))
        @test tight.status === :root_verified
        @test abs(tight.endpoint - 1/3) <= eps(1/3)
        @test abs(tight.endpoint_check.lr - 1) <= eps(1.0)
    end

    @testset "Failed evaluations never supply a crossing" begin
        for bad in (NaN, Inf, -Inf, GLLVModels._NLL_SENTINEL)
            @test_throws ArgumentError invert(bad, profile(identity); upper...)
            for fail_at in (:bracket_inside, :bracket_outside, :root_iteration, :endpoint_verify)
                callback = (v, stage) -> receipt(v, stage, stage === fail_at ? bad : v / 2)
                result = invert(0, callback; upper...)
                @test result.status === :invalid_refit && isnan(result.endpoint)
                @test result.points[end].stage === fail_at
                @test result.points[end].status === :invalid_objective
                @test isnan(result.points[end].lr)
            end
        end
        for fail_at in (:root_iteration, :endpoint_verify)
            callback = (v, stage) -> receipt(v, stage, stage === fail_at ? -0.01 : v / 2)
            result = invert(0, callback; upper...)
            @test result.status === :baseline_not_maximized && isnan(result.endpoint)
            @test result.points[end].raw_lr == -0.02
        end
        mismatch = (v, stage) -> merge(receipt(v, stage, v / 2),
            (provenance=(model=stage === :endpoint_verify ? :foreign : :w37, stage=stage),))
        @test_throws ArgumentError invert(0, mismatch; upper...)
        @test_throws ArgumentError point(0, 1, (v, stage) -> receipt(v, stage, missing))
        @test_throws ArgumentError point(0, 1, (v, stage) -> receipt(missing, stage, 0))
    end

    @testset "Flat segments, local dips and discontinuities" begin
        @test invert(0, profile(_ -> 0.); upper...).status === :invalid_bracket
        flat = profile(v -> 2max(v - 1, 0))
        @test invert(0, flat; upper...).endpoint == 1.5
        dip = profile(v -> v == 0.25 ? 0.75 : v)
        prior = [point(0, v, dip) for v in (0.5, 0.25)]
        @test invert(0, dip; upper..., observed=prior).status === :root_verified
        jump = profile(v -> v < 1 ? 0. : 2.)
        result = invert(0, jump; upper..., maxiter=100)
        @test result.status === :root_not_verified && isnan(result.endpoint)
        @test nextfloat(result.bracket.inside.fixed_variance) == result.bracket.outside.fixed_variance
        @test allunique(p.fixed_variance for p in result.points)
    end

    @testset "Exact bracket roots need verification but no bisection" begin
        for (args, f) in ((upper, identity), (lower, v -> 2 - v))
            for key in (:inside_v, :outside_v)
                bracket = merge(args, NamedTuple{(key,)}((1.0,)))
                result = invert(0, profile(f); bracket..., maxiter=0)
                @test result.status === :root_verified
                @test result.endpoint == 1.0
                @test [p.stage for p in result.points] ==
                    [:bracket_inside, :bracket_outside, :endpoint_verify]
            end
        end
        # A failed outer refit must still veto an exact inner crossing.
        bad = profile(v -> v == 1 ? 1.0 : Inf)
        @test invert(0, bad; upper..., inside_v=1.0).status === :invalid_refit
        drift = (v, stage) -> receipt(v, stage, stage === :endpoint_verify ? 0.25 : v / 2)
        refused = invert(0, drift; upper..., inside_v=1.0, maxiter=1)
        @test refused.status === :root_not_verified
        @test refused.endpoint_check !== nothing && refused.endpoint_check.lr == 0.5
        @test isnan(refused.endpoint)
    end

    @testset "Boundary residual uses the same tolerance as a finite root" begin
        # 1 + tol rounds up to nextfloat(1), whose residual exceeds tol.
        tol = 0.75eps(1.0)
        result = invert(0, profile(v -> iszero(v) ? nextfloat(1.0) : 2 - v);
            lower..., tol_D=tol)
        @test result.status === :root_verified
        @test result.endpoint == 1.0 && !result.at_boundary
        for (lr, expected) in ((0.0, :boundary_inside), (1.0, :boundary_crossing),
                (1.0 - 2.0^-20, :boundary_crossing), (1.0 + 2.0^-20, :boundary_crossing))
            side = invert(0, profile(v -> iszero(v) ? lr : 0.0); lower..., tol_D=2.0^-20)
            @test side.status === expected
            @test side.endpoint == 0.0 && side.at_boundary
            @test side.endpoint_check.lr == lr
        end
    end

    @testset "Bisection makes representable progress" begin
        u = nextfloat(0.0)
        for (a, b, mid) in ((u, 5u, 3u), (floatmax()/2, floatmax(), 0.75floatmax()))
            exact = profile(v -> v == mid ? 1.0 : v < mid ? 0.0 : 2.0)
            result = invert(0, exact; upper..., inside_v=a, outside_v=b, maxiter=1)
            @test result.status === :root_verified
            @test result.endpoint == mid
        end
        for (a, b, side) in ((1.0, nextfloat(1.0), :upper), (u, 0.0, :lower))
            jump = profile(v -> v == a ? 0.0 : 2.0)
            result = invert(0, jump; side, inside_v=a, outside_v=b, cutoff=1, maxiter=10)
            @test result.status === :root_not_verified
            @test isnan(result.endpoint) && result.endpoint_check === nothing
            @test length(result.points) == 2
        end
        tiny = big"1e-500"
        for v in (tiny, -tiny)
            @test_throws ArgumentError point(0, v, profile(identity))
            @test_throws ArgumentError invert(0, profile(identity); upper..., center_v=v)
            @test_throws ArgumentError invert(0, profile(identity); upper..., inside_v=v)
            @test_throws ArgumentError invert(0, profile(identity); lower..., outside_v=v)
        end
        @test_throws ArgumentError invert(0, profile(identity); upper..., outside_v=0.0)
        @test_throws ArgumentError invert(0, profile(identity); lower..., outside_v=3.0)
        @test_throws ArgumentError invert(0, profile(identity); upper..., center_v=1.0)
        for invalid in (NaN, Inf, -Inf, -1.0, 0.0)
            @test_throws ArgumentError invert(0, profile(identity); upper..., cutoff=invalid)
            @test_throws ArgumentError invert(0, profile(identity); upper..., tol_D=invalid)
        end
    end

    @testset "Outward order and incompatible repeated refits" begin
        p(v, lr) = (fixed_variance=v, lr=lr, refit_accepted=true)
        # Subtracting either variance from the center rounds to the same distance.
        for pts in ([p(1., 0.), p(2., 2.)], [p(2., 2.), p(1., 0.)])
            @test reenters(pts, 1e20, :lower, 1., 1e-4)
            @test !reenters(pts, 0., :upper, 1., 1e-4)
        end
        @test reenters([p(1., nextfloat(1.)), p(2., 0.)], 0., :upper, 1., 0.75eps(1.))
        @test !reenters([p(1., 2.), p(2., 1.), p(3., Inf)], 0., :upper, 1., 1e-4)
        for history in ([0., 2.], [2., 0.])
            prior = [point(0, 0.5, profile(_ -> lr)) for lr in history]
            result = invert(0, profile(identity); upper..., observed=prior)
            @test result.status === :nonmonotone_profile
            @test isnan(result.endpoint)
        end
    end

    @testset "Replaying a retained refit uses the same numerical scale" begin
        # The point stores Float64, while its unmodified receipt retains the Real input.
        prior = point(0, 0.5, (v, stage) -> receipt(v, stage, 1//6))
        @test prior.refit_receipt.objective_nll === 1//6
        @test invert(0, profile(v -> 2v/3); upper..., observed=[prior]).status === :root_verified
        altered = merge(prior, (objective_nll=nextfloat(prior.objective_nll),))
        @test_throws ArgumentError invert(0, profile(identity); upper..., observed=[altered])
        incomplete = merge(prior, (refit_receipt=(accepted=true,),))
        @test_throws ArgumentError invert(0, profile(identity); upper..., observed=[incomplete])
    end
end
