using Test, GLLVModels, LinearAlgebra, Random, Distributions, SpecialFunctions, Tables

# Completely independent 2D composite Simpson integrator for the rank-1 nested
# Poisson-lognormal marginal log-likelihood (shares zero code with GLLVModels).
function _independent_poisson_nested_nll(Y::AbstractMatrix, beta::AbstractVector,
        lambda::AbstractVector, psi::AbstractVector;
        offset=zeros(size(Y)), nz::Int=160, nu::Int=120, Lz::Float64=8.0, Lu::Float64=8.0)
    p, n = size(Y)
    hz = 2 * Lz / nz
    hu = 2 * Lu / nu
    zs = [-Lz + j * hz for j in 0:nz]
    wz = [j == 0 || j == nz ? 1.0 : (isodd(j) ? 4.0 : 2.0) for j in 0:nz] .* (hz / 3)
    us = [-Lu + j * hu for j in 0:nu]
    wu = [j == 0 || j == nu ? 1.0 : (isodd(j) ? 4.0 : 2.0) for j in 0:nu] .* (hu / 3)
    total_ll = 0.0
    for s in 1:n
        # Evaluate log integrand at each z node
        log_terms_z = Vector{Float64}(undef, nz + 1)
        for (iz, z) in enumerate(zs)
            acc = logpdf(Normal(0.0, 1.0), z)
            for t in 1:p
                y = Int(Y[t, s])
                mu = beta[t] + offset[t, s] + lambda[t] * z
                if psi[t] == 0.0
                    acc += logpdf(Poisson(exp(mu)), y)
                else
                    sig = sqrt(psi[t])
                    # Inner 1D Simpson integral over u ~ N(0, 1)
                    lterms = [log(wu[iu]) + logpdf(Normal(0.0, 1.0), u) +
                              logpdf(Poisson(exp(mu + sig * u)), y)
                              for (iu, u) in enumerate(us)]
                    m = maximum(lterms)
                    acc += m + log(sum(exp.(lterms .- m)))
                end
            end
            log_terms_z[iz] = log(wz[iz]) + acc
        end
        mz = maximum(log_terms_z)
        total_ll += mz + log(sum(exp.(log_terms_z .- mz)))
    end
    return -total_ll
end

@testset "aghq_psi_profile parity (Arc G5)" begin
    @testset "export visibility and zero method ambiguities" begin
        @test :aghq_psi_profile in names(GLLVModels)
        amb = detect_ambiguities(GLLVModels; recursive=false)
        psi_amb = filter(pair -> any(m -> m.name == :aghq_psi_profile, pair), amb)
        @test isempty(psi_amb)
        @test isempty(amb)
    end

    @testset "independent direct quadrature and AD gradient verification" begin
        Y_small = [2 0 4 1 3;
                   1 3 2 5 0;
                   0 2 1 2 4]
        beta = [0.2, -0.1, 0.35]
        lambda = [0.55, -0.40, 0.45]

        # 1) Exact zero variance on trait 1, positive on traits 2 and 3
        psi_zero = [0.0, 0.25, 0.36]
        truth_zero = _independent_poisson_nested_nll(Y_small, beta, lambda, psi_zero)
        prob_zero = GLLVModels._aghq_poisson_nested_problem(Y_small; k=15,
            fixed_psi=[0.0, 0.0, 0.0], free_psi_indices=[2, 3])
        theta_zero = vcat(beta, lambda, [0.5 * log(0.25), 0.5 * log(0.36)])
        caches_zero = prob_zero.adapt(theta_zero)
        nll_zero = prob_zero.objective(theta_zero, caches_zero)
        @test isapprox(nll_zero, truth_zero; rtol=1e-6)

        # 2) Positive fixed variance on trait 1, positive on traits 2 and 3
        psi_pos = [0.16, 0.25, 0.36]
        truth_pos = _independent_poisson_nested_nll(Y_small, beta, lambda, psi_pos)
        prob_pos = GLLVModels._aghq_poisson_nested_problem(Y_small; k=15,
            fixed_psi=[0.16, 0.0, 0.0], free_psi_indices=[2, 3])
        caches_pos = prob_pos.adapt(theta_zero)
        nll_pos = prob_pos.objective(theta_zero, caches_pos)
        @test isapprox(nll_pos, truth_pos; rtol=1e-6)

        # 3) ForwardDiff gradient on frozen outer caches matches finite differences
        f = x -> prob_pos.objective(x, caches_pos)
        g_ad = GLLVModels.ForwardDiff.gradient(f, theta_zero)
        h = 1e-5
        g_fd = [begin
            e = zeros(length(theta_zero)); e[j] = h
            (f(theta_zero + e) - f(theta_zero - e)) / (2h)
        end for j in eachindex(theta_zero)]
        @test maximum(abs.(g_ad .- g_fd)) < 1e-6
    end

    @testset "nested rank-1 Poisson AGHQ profile: zero-delta, U-shape, Tables.jl, and trait lookup" begin
        rng = MersenneTwister(8123)
        n = 45
        p = 3
        z_true = randn(rng, n)
        beta_true = [0.2, -0.15, 0.45]
        lam_true = [0.65, -0.45, 0.55]
        sd_true = [0.45, 0.50, 0.65]
        Y = Matrix{Int}(undef, p, n)
        for s in 1:n, t in 1:p
            eta = beta_true[t] + lam_true[t] * z_true[s] + sd_true[t] * randn(rng)
            Y[t, s] = rand(rng, Poisson(exp(eta)))
        end

        fit = GLLVModels.fit_poisson_nested_aghq(Y; aghq=11,
            trait_names=["a", "b", "c"],
            aghq_control=(multistart=false, n_adapt=200))
        @test fit.converged
        @test isfinite(fit.loglik)
        @test all(fit.ψ .> 0.0)

        # Profile trait "a" (index 1) across a grid around fitted variance
        psi1_hat = fit.ψ[1]
        grid_in = [0.02, 0.10, 0.50, 0.90]
        prof = aghq_psi_profile(fit, "a", grid_in)

        # Tables.jl interface and exact column schema
        @test Tables.istable(prof)
        @test Tables.schema(prof).names == (:trait, :variance, :nll, :delta_nll, :status)
        ct = Tables.columntable(prof)
        @test Tables.columnnames(ct) == (:trait, :variance, :nll, :delta_nll, :status)
        @test all(==("a"), ct.trait)
        @test issorted(ct.variance)
        @test length(unique(ct.variance)) == length(ct.variance)
        @test 0.0 in ct.variance
        @test psi1_hat in ct.variance
        for v in grid_in
            @test v in ct.variance
        end

        # All rows converged and status is "ok"
        @test all(==("ok"), ct.status)
        @test all(x -> !ismissing(x) && isfinite(x), ct.nll)
        @test all(x -> !ismissing(x) && isfinite(x), ct.delta_nll)

        # Exact zero-delta at fitted variance psi1_hat
        idx_hat = findfirst(==(psi1_hat), ct.variance)
        @test idx_hat !== nothing
        @test abs(ct.delta_nll[idx_hat]) < 1e-5
        @test isapprox(ct.nll[idx_hat], -fit.loglik; atol=1e-5)

        # Nonnegative delta_nll across grid (within tiny numerical tolerance)
        @test all(d -> d >= -1e-6, ct.delta_nll)

        # U-shaped profile curve around fitted optimum: endpoints strictly above optimum
        @test ct.delta_nll[1] > 0.05
        @test ct.delta_nll[end] > 0.05

        # Independent direct quadrature check at variance = 0.0 and a positive grid point (0.10)
        # Refit at variance = 0.0 directly to inspect its parameters and verify against Simpson
        prob0 = GLLVModels._aghq_poisson_nested_problem(Y; k=11,
            fixed_psi=[0.0, 0.0, 0.0], free_psi_indices=[2, 3])
        start0 = vcat(fit.β, vec(fit.Λ), 0.5 .* log.(fit.ψ[2:3]))
        res0 = GLLVModels.aghq_outer_optimize(start0, prob0.adapt, prob0.objective;
            GLLVModels._aghq_outer_controls(fit.integration.controls)...)
        @test res0.converged
        p0 = res0.parameters
        truth0 = _independent_poisson_nested_nll(Y, p0[1:3], p0[4:6], [0.0, exp(2p0[7]), exp(2p0[8])])
        @test isapprox(ct.nll[1], truth0; rtol=1e-6)

        # Positive grid point verification (variance = 0.10)
        prob_pos10 = GLLVModels._aghq_poisson_nested_problem(Y; k=11,
            fixed_psi=[0.10, 0.0, 0.0], free_psi_indices=[2, 3])
        res_pos10 = GLLVModels.aghq_outer_optimize(start0, prob_pos10.adapt, prob_pos10.objective;
            GLLVModels._aghq_outer_controls(fit.integration.controls)...)
        @test res_pos10.converged
        p10 = res_pos10.parameters
        truth10 = _independent_poisson_nested_nll(Y, p10[1:3], p10[4:6], [0.10, exp(2p10[7]), exp(2p10[8])])
        idx_10 = findfirst(==(0.10), ct.variance)
        @test idx_10 !== nothing
        @test isapprox(ct.nll[idx_10], truth10; rtol=1e-6)

        # Trait lookup by Int, Symbol, and 4-arg (with explicit Y) all agree
        prof_int = aghq_psi_profile(fit, 1, [0.10])
        prof_sym = aghq_psi_profile(fit, :a, [0.10])
        prof_4arg = aghq_psi_profile(fit, Y, "a", [0.10])
        @test prof_int == prof_sym
        @test prof_int == prof_4arg

        # Perturbed suboptimal fit triggers "better_than_fit"
        sub_fit = GLLVModels.PoissonNestedAGHQFit(
            fit.β .+ 0.35, fit.Λ, fit.ψ, fit.link, fit.loglik - 2.0,
            true, fit.iterations, fit.theta_packed, fit.trait_names,
            fit.integration, fit.offset)
        prof_sub = aghq_psi_profile(sub_fit, "a", [0.10])
        @test any(r -> r.status == "better_than_fit" && r.delta_nll < -1e-6, prof_sub)

        # Forced optimization failure produces status "failed" with missing nll / delta_nll
        prof_fail = aghq_psi_profile(fit, "a", [0.10];
            aghq_control=(n_adapt=1, grad_tol=0.0, grad_tol_rel=0.0, f_tol=0.0))
        @test all(r -> r.status == "failed" && ismissing(r.nll) && ismissing(r.delta_nll), prof_fail)
    end

    @testset "loadings-only fits need the explicit native rule" begin
        rng = MersenneTwister(42)
        n = 25
        z = randn(rng, n)
        Y = [rand(rng, Poisson(exp(0.3 + 0.5 * z[s]))) for t in 1:3, s in 1:n]
        fit_p = fit_poisson_gllvm(Y; K=1, aghq=7, aghq_control=(multistart=false,))
        @test fit_p.converged
        @test fit_p.integration.actual === :aghq

        @test_throws ArgumentError aghq_psi_profile(fit_p, :t1, [0.05, 0.25])
        prof_p = aghq_psi_profile(fit_p, :t1, [0.05, 0.25];
                                  trait_names=["t1", "t2", "t3"], rule=:native)
        @test Tables.istable(prof_p)
        @test prof_p[1].variance == 0.0
        @test prof_p[1].trait == "t1"
        @test abs(prof_p[1].delta_nll) < 1e-5
        @test prof_p[1].status == "ok"
        @test prof_p == aghq_psi_profile(fit_p, Y, 1, [0.05, 0.25];
                                         trait_names=["t1", "t2", "t3"], rule=:native)
    end

    @testset "input validation and unsupported fit refusals" begin
        Y = [1 2 3 4 1 3 2 2 1 3;
             3 2 4 5 1 3 2 4 2 1;
             2 1 3 2 4 2 1 3 2 2]
        fit_ok = fit_poisson_gllvm(Y; K=1, aghq=5, aghq_control=(multistart=false,))
        @test fit_ok.converged

        # Variance validation
        @test_throws ArgumentError aghq_psi_profile(fit_ok, 1, Float64[]; rule=:native)
        @test_throws ArgumentError aghq_psi_profile(fit_ok, 1, [-0.01]; rule=:native)
        @test_throws ArgumentError aghq_psi_profile(fit_ok, 1, [NaN]; rule=:native)
        @test_throws ArgumentError aghq_psi_profile(fit_ok, 1, [Inf]; rule=:native)
        @test_throws ArgumentError aghq_psi_profile(fit_ok, 1, [true]; rule=:native)

        # Trait validation
        @test_throws ArgumentError aghq_psi_profile(fit_ok, 0, [0.1]; rule=:native)
        @test_throws ArgumentError aghq_psi_profile(fit_ok, 4, [0.1]; rule=:native)
        @test_throws ArgumentError aghq_psi_profile(fit_ok, true, [0.1]; rule=:native)
        @test_throws ArgumentError aghq_psi_profile(fit_ok, "nope", [0.1]; rule=:native)
        @test_throws ArgumentError aghq_psi_profile(fit_ok, "", [0.1]; rule=:native)

        # Wrong Y passed to 4-arg form
        @test_throws ArgumentError aghq_psi_profile(fit_ok, Y .+ 1, 1, [0.1]; rule=:native)
        @test_throws DimensionMismatch aghq_psi_profile(fit_ok, Y[1:2, :], 1, [0.1]; rule=:native)

        # Non-rank-1 fit (K = 2)
        fit_k2 = fit_poisson_gllvm(Y; K=2, aghq=3, aghq_control=(multistart=false,))
        @test_throws ArgumentError aghq_psi_profile(fit_k2, 1, [0.1]; rule=:native)

        # Non-AGHQ (Laplace) fit
        fit_lap = fit_poisson_gllvm(Y; K=1, aghq=false)
        @test_throws ArgumentError aghq_psi_profile(fit_lap, 1, [0.1]; rule=:native)

        # Non-converged fit
        fit_unconv = GLLVModels.PoissonFit(fit_ok.β, fit_ok.Λ, fit_ok.link, fit_ok.loglik,
            false, fit_ok.iterations, fit_ok.alpha_lv, fit_ok.theta_packed,
            fit_ok.hessian, fit_ok.integration, fit_ok.offset, fit_ok.weights)
        @test_throws ArgumentError aghq_psi_profile(fit_unconv, 1, [0.1]; rule=:native)

        # Penalised / finite-ridge fit
        i = fit_ok.integration
        pen_info = GLLVModels.AGHQFitInfo(i.requested, i.actual, i.k, i.requested_k,
            i.node_count, i.reason, true, 10.0, i.controls, i.base_controls,
            i.result, i.caches, i.data, i.input_digest, i.mode_gradient_max)
        fit_pen = GLLVModels._poisson_with_integration(fit_ok, pen_info)
        @test_throws ArgumentError aghq_psi_profile(fit_pen, 1, [0.1]; rule=:native)

        # Masked / incomplete data fit
        mask = trues(size(Y)); mask[1, 1] = false
        fit_mask = fit_poisson_gllvm(Y; K=1, aghq=5, mask=mask, aghq_control=(multistart=false,))
        @test_throws ArgumentError aghq_psi_profile(fit_mask, 1, [0.1]; rule=:native)

        # Unsupported fit type
        @test_throws ArgumentError aghq_psi_profile((not_a_fit=1,), 1, [0.1])
    end
end

@testset "Ordinary nested Poisson formula and pinned profile" begin
    fixtures = joinpath(@__DIR__, "..", "fixtures")
    rows = readlines(joinpath(fixtures, "poisson_aghq_diagnostics.csv"))[2:end]
    columns = parse.(Int, replace.(stack(split.(rows, ',')), '"' => ""))
    wide = (; t1=columns[1,:], t2=columns[2,:], t3=columns[3,:], unit=columns[4,:])
    n = length(wide.unit)
    long = (; unit=reverse(repeat(wide.unit, 3)),
            response=reverse(repeat(["t1", "t2", "t3"]; inner=n)),
            value=reverse(vcat(wide.t1, wide.t2, wide.t3)))
    ƒw = :(responses(t1, t2, t3) ~ 1 + latent(1 | unit, d=1, unique=true))
    ƒl = :(value ~ 0 + response + latent(0 + response | unit, d=1, unique=true))
    wide_fit = gllvm(ƒw, wide; unit=:unit, family=Poisson(), aghq=15)
    long_fit = gllvm(ƒl, long; unit=:unit, response=:response, family=Poisson(), aghq=15)
    ref_rows = readlines(joinpath(fixtures, "poisson_aghq_psi_profile_r.csv"))[2:end]
    function reference_row(row)
        _, trait, variance, nll, delta, status = split(replace(row, '"' => ""), ',')
        (trait=String(trait), variance=parse(Float64, variance), nll=parse(Float64, nll),
         delta_nll=parse(Float64, delta), status=String(status))
    end
    expected = reference_row.(ref_rows[1:2])
    for fit in (wide_fit, long_fit)
        @test fit.converged
        @test fit.integration.k == 15
        @test nobs(fit) == 165
        @test loglikelihood(fit) ≈ -268.842627033906 atol=1e-7 rtol=0
        @test fit.ψ[2] ≈ 1e-12 atol=0 rtol=1e-12
        snapshot = copy(fit.theta_packed)
        profile = aghq_psi_profile(fit, "t2", [0.02, 0.0, 0.02])
        @test getproperty.(profile, :trait) == getproperty.(expected, :trait)
        @test getproperty.(profile, :variance) == getproperty.(expected, :variance)
        @test getproperty.(profile, :status) == getproperty.(expected, :status)
        @test getproperty.(profile, :nll) ≈ getproperty.(expected, :nll) atol=1e-7 rtol=0
        @test getproperty.(profile, :delta_nll) ≈ getproperty.(expected, :delta_nll) atol=1e-7 rtol=0
        @test fit.theta_packed == snapshot
    end

    # Move only the focal SD on a copy and recalculate its saved likelihood,
    # as in the live R oracle. The zero-variance refit now improves the fit.
    above_floor = reference_row.(ref_rows[end-2:end])
    focal_sd = parse(Float64, first(split(ref_rows[end], ',')))
    θ = copy(wide_fit.theta_packed)
    θ[8] = log(focal_sd)
    Y = wide_fit.integration.data.responses
    problem = GLLVModels._aghq_poisson_nested_problem(Y; k=15, free_psi_indices=1:3)
    profiled = GLLVModels.PoissonNestedAGHQFit(wide_fit.β, wide_fit.Λ, exp.(2 .* θ[7:9]),
        wide_fit.link, -problem.objective(θ, problem.adapt(θ)), true, wide_fit.iterations,
        θ, wide_fit.trait_names, wide_fit.integration, wide_fit.offset)
    profile = aghq_psi_profile(profiled, "t2", [0.02])
    @test getproperty.(profile, :variance) ≈ getproperty.(above_floor, :variance) atol=1e-15 rtol=0
    @test getproperty.(profile, :status) == ["better_than_fit", "ok", "ok"]
    @test getproperty.(profile, :delta_nll) ≈ getproperty.(above_floor, :delta_nll) atol=1e-7 rtol=0

    # The numeric floor applies to the fitted anchor only. User points are retained.
    grid = GLLVModels._aghq_psi_validate_grid
    @test grid([0.02], (0.99e-6)^2) == [0.0, 0.02]
    @test grid([0.02], (1e-6)^2) == [0.0, 0.02]
    @test grid([0.02], (1.01e-6)^2) == [0.0, (1.01e-6)^2, 0.02]
    @test grid([1e-14, 0.02], (1e-6)^2) == [0.0, 1e-14, 0.02]

    ordinary = gllvm(:(responses(t1, t2, t3) ~ 1 + latent(1 | unit, d=1, unique=false)),
                      wide; unit=:unit, family=Poisson(), aghq=15)
    @test ordinary.integration.actual === :aghq
    @test_throws ArgumentError aghq_psi_profile(ordinary, "t2", [0.02])
    @test_throws ArgumentError gllvm(ƒw, wide; unit=:unit, family=Poisson())
    @test_throws ArgumentError gllvm(ƒw, wide; unit=:unit, family=Poisson(), aghq=true)
    @test_throws ArgumentError gllvm(ƒw, wide; unit=:unit, family=Poisson(), aghq=15, weights=fill(2.0,n))
    @test_throws ArgumentError gllvm(ƒl, map(c -> c[1:end-1], long);
                                    unit=:unit, response=:response, family=Poisson(), aghq=15)
    @test_throws ArgumentError gllvm(ƒl, map(c -> [c; last(c)], long);
                                    unit=:unit, response=:response, family=Poisson(), aghq=15)
end
