using GLLVModels, Test, Random, Logging, StableRNGs

# Refs #2328. Three things about the Student-t fitter: the site mode is solved to the mode,
# the scale-collapse warning is given also when an estimated ν is at its bound, and a fit
# that stops beside a singular site says so and names the other curvature setting.

@testset "Student-t site mode is reached within the default iteration limit (#2328)" begin
    # One site from the program in the issue, with the parameters as literals. The Fisher-type
    # search converges only linearly here: after its 100 iterations it was short of the mode,
    # and the Laplace term was -9.247 where the value at the mode is -9.661.
    Λ = reshape([-1.0129314958260864, 0.3267447268658014, -0.0634151731635647, 1.3414955265468318,
                 0.0, 0.7117482785040855, -0.4108119953435902, -0.4681561580661], 4, 2)
    β = [-0.22660711690901694, 0.3992612048907472, -0.31868619146600186, 0.5064099610255516]
    σ = 0.6619543184781613
    y = reshape([2.0980941308627363, -0.7088636483460496, 0.5013642215735526, 4.130889957287991], 4, 1)
    v(; kw...) = GLLVModels.studentt_marginal_loglik_laplace(y, Λ, β, σ; ν = 4.0, kw...)
    @test v() ≈ -9.661264231737 atol = 1e-6
    @test v() ≈ v(maxiter = 100_000, tol = 1e-12) atol = 1e-6
end

@testset "Student-t scale collapse is found when another ν is at its bound (#2328)" begin
    # Trait 1 is a sine wave, which has lighter tails than a normal, so its ν runs to the
    # bound. Trait 2 is 60% zeros, so its σ runs to zero.
    n = 100
    y2 = randn(StableRNG(2), n)
    y2[1:60] .= 0.0
    Y = vcat(sin.(1.0:n)', y2')
    f = @test_logs (:warn, r"of trait 2: ") match_mode = :any fit_studentt_gllvm(
        Y; K = 0, disp_group = :species)
    @test f.nu_boundary
    @test !f.converged
end

@testset "Student-t fit beside a singular site names hessian = :fisher (#2328)" begin
    function draw(seed, p, n)
        r = StableRNG(seed)
        β = 0.5 .* randn(r, p)
        Λ = 0.8 .* randn(r, p, 1)
        t4 = randn(r, p, n) ./ sqrt.(dropdims(sum(abs2, randn(r, 4, p, n); dims = 1); dims = 1) ./ 4)
        return β .+ Λ * randn(r, 1, n) .+ 0.6 .* t4
    end
    Y = draw(1011, 4, 50)
    f = @test_logs (:warn, r"nearly singular at site \(column\) \d+.*hessian = :fisher") match_mode = :any fit_studentt_gllvm(
        Y; K = 1, nu = 4.0, disp_group = :species)
    @test !f.converged
    @test f.hessian === :observed                       # the default curvature is kept
    @test isfinite(f.loglik) && all(isfinite, f.Λ) && all(isfinite, f.σ)   # so are the numbers

    # A fit that converges gets no warning.
    g = @test_logs min_level = Logging.Warn fit_studentt_gllvm(draw(1002, 4, 50); K = 1, nu = nothing)
    @test g.converged
end

@testset "Student-t keeps a finite fit when the search cannot start (#2328)" begin
    # With one huge outlier the likelihood cannot be evaluated at the starting values, so
    # the only finite fit comes from the retry in rescaled units. That retry does not
    # converge; its estimates must still be returned, not the starting values.
    function draw(seed, n)
        r = StableRNG(seed)
        β = 0.5 .* randn(r, 4)
        Λ = 0.8 .* randn(r, 4, 1)
        z = randn(r, 1, n)                               # drawn before the noise
        t4 = randn(r, 4, n) ./ sqrt.(dropdims(sum(abs2, randn(r, 4, 4, n); dims = 1); dims = 1) ./ 4)
        return β .+ Λ * z .+ 0.6 .* t4
    end
    for (seed, n, outlier, nu) in ((3, 50, 1e4, 4.0), (1, 40, 1e15, nothing))
        Y = draw(seed, n)
        Y[1, 1] = outlier
        f = fit_studentt_gllvm(Y; K = 1, nu = nu, disp_group = :species)
        @test isfinite(f.loglik)
        @test !f.converged
        @test f.iterations > 0
        @test f.σ != ones(4)
        @test f.loglik ≈ GLLVModels.studentt_marginal_loglik_laplace(Y, f.Λ, f.β, f.σ; ν = f.ν)
    end
end
