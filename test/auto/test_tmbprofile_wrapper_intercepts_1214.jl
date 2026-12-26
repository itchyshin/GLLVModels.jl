using GLLVModels, Test, Random

# tmbprofile_wrapper on a fit that estimated an intercept design without a caller X
# (fit_gllvm(Y; family = Normal(), K)): every refit of the trace threw for want of
# the design and was swallowed, so the trace was the single point θ̂ while the
# bounds (from profile_ci, which supplies the design) were fine.
@testset "tmbprofile_wrapper: intercept-design fit and level" begin
    rng = MersenneTwister(1214)
    p, n = 5, 60
    Λ = reshape([1.0, 0.8, -0.6, 0.5, 0.3], p, 1)
    y = Λ * randn(rng, 1, n) .+ 0.5 .* randn(rng, p, n) .+ collect(1.0:p)
    fi = fit_gllvm(y; family = GLLVModels.Normal(), K = 1)
    @test length(fi.pars.β) == p

    r = tmbprofile_wrapper(fi, "sigma_eps"; y = y)
    @test r.method === :profile
    @test length(r.theta) >= 3
    # `estimate` is on the SD scale and `theta` on the working (log SD) scale
    θ̂ = log(r.estimate)
    @test minimum(r.theta) < θ̂ < maximum(r.theta)
    @test issorted(r.theta)
    @test all(isfinite, r.nll)
    # the curve has its minimum at the estimate and rises on both sides
    i0 = findfirst(x -> isapprox(x, θ̂; atol = 1e-12), r.theta)
    @test i0 !== nothing
    @test r.nll[i0] ≈ -fi.logLik
    @test r.nll[1] > r.nll[i0] && r.nll[end] > r.nll[i0]
    # same trace with the design passed explicitly
    X = GLLVModels._trait_intercept_design(p, n)
    rx = tmbprofile_wrapper(fi, "sigma_eps"; y = y, X = X)
    @test rx.theta ≈ r.theta
    @test rx.nll ≈ r.nll

    # the batch wrapper reaches the same route
    d = profile_curve_targets(fi, ["beta[1]"]; y = y)
    @test length(d["beta[1]"].theta) >= 3

    # level is validated before any refit
    fit = fit_gaussian_gllvm(y .- collect(1.0:p); K = 1)
    for bad in (1.5, 0, 1, -0.1, NaN)
        e = try tmbprofile_wrapper(fit, 1; y = y, level = bad) catch err; err end
        @test e isa ArgumentError
        @test occursin("level must be in (0, 1)", e.msg)
    end
end
