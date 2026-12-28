module W42AGHQIsdmParity

using Test, LinearAlgebra, Distributions, ForwardDiff, GLLVModels, TOML, SHA
const G = GLLVModels
include(joinpath(@__DIR__, "..", "fixtures", "aghq_p1", "aghq_p1_helpers.jl"))
include(joinpath(@__DIR__, "..", "fixtures", "isdm", "isdm_fixture_io.jl"))

# Differences of values only, including the mixed partials. Richardson
# extrapolation cancels the O(h^2) error without differentiating through AD.
function differences(f, x, h = 0.001)
    E = Matrix{Float64}(I, length(x), length(x))
    d(u) = (f(x + u) - f(x - u)) / 2
    d2(u, v) = ((f(x+u+v) - f(x+u-v)) - (f(x-u+v) - f(x-u-v))) / 4
    U = eachcol(h * E)
    g = [(8d(u) - d(2u)) / (6h) for u in U]
    H = [(16d2(u, v) - d2(2u, 2v)) / (12h^2) for u in U, v in U]
    return g, H
end

function check_frozen(q, θ)
    cache = q.adapt(θ)
    f = x -> q.objective(x, cache)
    g, H = differences(f, θ)
    @test maximum(abs, ForwardDiff.gradient(f, θ) - g) < 1e-8
    @test maximum(abs, ForwardDiff.hessian(f, θ) - H) < 1e-7
    return g, H
end

@testset "Wave 42 AGHQ and iSDM" begin
    @testset "R P1 objectives at R parameters (9539352f6)" begin
        fx = TOML.parsefile(AGHQ_P1_TOML)
        for family in ("GAUSSIAN", "POISSON")
            c = fx["case"]["AGHQ-AUTO-K-" * family]
            ds, r = fx["dataset"][c["dataset"]], c["r"]
            @test bytes2hex(open(sha256, joinpath(AGHQ_P1_DIR, ds["file"]))) == ds["sha256"]
            Y, _ = aghq_p1_load(ds)
            gaussian = family == "GAUSSIAN"
            problem = gaussian ? G.aghq_gaussian_problem : G.aghq_poisson_problem
            q = problem(Y, 1; k = r["k"])
            θ = vcat(r["beta"], gaussian ? [log(r["sigma_eps"])] : Float64[], r["lambda"])
            @test abs(q.objective(θ, q.adapt(θ)) + r["loglik"]) < 1e-6
        end
        for name in ("predict", "ms3", "psi4")
            unique = name == "psi4"
            c = unique ? isdm_psi_case(name) : isdm_case(name)
            r = (unique ? isdm_psi_r_values() : isdm_r_values())["cases"][name]
            t = isdm_table(c.formula, read_isdm_csv(c.csv); family = c.family)
            b = [r["b_fix"][only(findall(==(n), r["b_fix_names"]))] for n in t.X_names]
            L = reshape(r["Lambda_B_colmajor"], :, t.K)
            ll = isdm_marginal_loglik_laplace(t, L, b; theta_diag_B = get(r, "theta_diag_B", nothing))
            @test abs(ll - r["loglik"]) < 1e-6
        end
    end

    @testset "Gaussian, exact at own adaptation for odd and even orders" begin
        Y = [0.3 -0.4 NaN; 1.7 0.0 NaN; -1.0 0.3 NaN]
        mask = Bool[1 0 0; 1 1 0; 1 1 0]
        off = [0.2 NaN NaN; -0.1 0.4 NaN; 0.6 -0.2 NaN]
        L = [0.9 0.0; 0.1 -0.7; -0.6 0.4]
        b = [-0.2, 0.5, -1.0]
        σ = 0.4
        θ = vcat(b, log(σ), G.pack_lambda(L))
        truth = sum(1:2) do j
            i = findall(mask[:, j])
            logpdf(MvNormal(b[i] + off[i,j], L[i,:]*L[i,:]' + σ^2*I), Y[i,j])
        end
        for k in 1:9
            q = G.aghq_gaussian_problem(Y, 2; k, mask, offset = off)
            a = q.adapt(θ)
            @test abs(q.objective(θ, a) + truth) <= 16eps(abs(truth))
            @test a[3].mode == zeros(2) && a[3].logjac == 0
            k == 3 && check_frozen(q, θ)
        end

        # Masking the first trait leaves just [1,1]. At this scale forming
        # L'L/σ² + I in Float64 loses the entire prior in the null direction.
        for k in (1, 5)
            q = G.aghq_gaussian_problem(reshape([missing, 1.0], 2, 1), 2; k)
            x = [0.0, 0.0, log(1e-9), 1.0, 1.0, 1.0]
            a = q.adapt(x)
            @test a[1].mode ≈ [0.5, 0.5] atol = 1e-12
            @test a[1].logjac ≈ x[3] - log(2.0)/2 atol = 1e-13
            @test -q.objective(x, a) ≈ logpdf(Normal(0, sqrt(2.0)), 1.0) atol = 1e-12
        end
    end

    @testset "Poisson, fixed and re-adapted objectives" begin
        # y=3, intercept + offset = 0.2. R 0a46dda92, R/aghq-control.R:
        # .aghq_grid(1,k), root = 1/sqrt(1 + L² exp(η_mode)), normalized
        # dpois * dnorm at mode + root * nodes, times root * exp(logw).
        r = [-2.3626765022438363, -2.3626464838563970, -2.3626465825997753, -2.3626465821073479]
        θ = [-0.1, 0.25]
        # Independent real-line integral by Simpson's rule. The omitted
        # tails are bounded by the standard normal mass outside [-12,12].
        function exact(x)
            f(z) = let η = x[1] + 0.3 + x[2]*z
                exp(3η - exp(η) - log(6.0)) * pdf(Normal(), z)
            end
            h = 24/600
            return -log(h/3 * (f(-12) + f(12) +
                sum((isodd(j) ? 4 : 2) * f(-12 + j*h) for j in 1:599)))
        end
        errors = Float64[]
        for (i, k) in enumerate((3, 5, 7, 9))
            q = G.aghq_poisson_problem([3.0 -1.0], 1; k, mask = Bool[1 0], offset = [0.3 NaN])
            adapted = x -> q.objective(x, q.adapt(x))
            @test abs(adapted(θ) + r[i]) < 1e-12
            push!(errors, abs(adapted(θ) - exact(θ)))
            g, H = check_frozen(q, θ)
            # At low order the curvature with nodes held fixed need not
            # represent the fully adapted marginal (#1739).
            if k == 3
                @test maximum(abs, H - last(differences(adapted, θ))) > 1e-4
            elseif k == 9
                ga, Ha = differences(adapted, θ)
                @test maximum(abs, ga - ForwardDiff.gradient(exact, θ)) < 1e-8
                @test maximum(abs, Ha - ForwardDiff.hessian(exact, θ)) < 1e-6
            end
        end
        @test errors[1] > errors[2] > errors[3] > errors[4]
        @test errors[4] < 5e-12
        # Non-diagonal two-axis curvature with distinct missing patterns.
        Y = [2.0 0.0; 5.0 missing; 0.0 3.0]
        off = [-0.2 0.1; 0.5 NaN; -0.3 0.7]
        q = G.aghq_poisson_problem(Y, 2; k = 5, offset = off)
        L = [0.4 0.0; -0.35 0.8; 0.6 0.3]
        b = [-0.1, -0.4, 0.3]
        x = vcat(b, G.pack_lambda(L))
        for (s, cache) in enumerate(q.adapt(x))
            i = findall(q.data.mask[:,s])
            μ = exp.(b[i] + off[i,s] + L[i,:]*cache.mode)
            H = I + L[i,:]' * Diagonal(μ) * L[i,:]
            @test norm(L[i,:]' * (q.data.responses[i,s] - μ) - cache.mode) < 1e-11
            @test cache.inverse_root * cache.inverse_root' ≈ inv(H) atol = 1e-13
            @test cache.logjac ≈ -logdet(H)/2 atol = 1e-13
        end
        check_frozen(q, x)
    end

    @testset "Poisson, extreme exposures and counts" begin
        for (y, b) in ((0.0, 50.0), (1e8, -50.0), (0.0, -800.0), (0.0, 800.0))
            q = G.aghq_poisson_problem(fill(y, 1, 1), 1; k = 5, offset = fill(b, 1, 1))
            x = [0.0, 1.0]
            a = q.adapt(x)
            z = only(a[1].mode)
            μ = exp(b + z)
            @test isfinite(q.objective(x, a))
            @test abs((y - μ - z)/(1 + μ)) < 1e-11
            @test a[1].logjac ≈ -log1p(μ)/2 atol = 1e-12
        end
        y = 1e13
        q = G.aghq_poisson_problem(fill(y, 1, 1), 1; k = 3)
        x = [log(y), 0.0]
        a = q.adapt(x)
        # Binary64 subtraction of log(y!) loses about 0.01 here.
        η = BigFloat(x[1])
        ref = y*η - exp(η) - G.loggamma(BigFloat(y) + 1)
        @test -q.objective(x, a) ≈ Float64(ref) atol = 1e-11
        @test ForwardDiff.hessian(v -> q.objective(v, a), x)[1,1] ≈ y rtol = 1e-13
        # At the largest admitted count the [2,2] direction can erase
        # the eigenvalue 1 from the explicit Gram matrix.
        huge = 2.0^53
        rank1 = G.aghq_poisson_problem(reshape([missing, huge], 2, 1), 2; k = 3)
        x2 = [0.0, log(huge), 0.0, 2.0, 2.0]
        c2 = rank1.adapt(x2)
        @test only(c2).logjac ≈ -log1p(8huge)/2 atol = 1e-12
        @test isfinite(rank1.objective(x2, c2))
        bad = G.aghq_poisson_problem(fill(3, 1, 1), 1; k = 3, mode_maxiter = 1)
        @test_throws ErrorException bad.adapt([0.0, 1.0])
    end

    @testset "Cloglog tails, scores and curvature" begin
        setprecision(BigFloat, 256) do
            for η in [-50.0:0.5:50.0; -20+1e-9; -5+1e-10; log(log(2))]
                λ = exp(BigFloat(η))
                p = -expm1(-λ)
                q = exp(-λ)
                lp = λ < 1 ? log(p) : log1p(-q)
                s = λ*q/p
                w = s * (λ/p - 1)
                @test G._isdm_log_cloglog_p(η) ≈ Float64(lp) rtol = 2e-13
                @test G._isdm_cloglog_fisher(η) ≈ Float64(λ*s) rtol = 2e-13
                for y in (0, 1)
                    @test G._isdm_dbinom_cloglog(y, η) ≈ Float64(y == 1 ? lp : -λ) rtol = 2e-13
                    @test G._isdm_cloglog_score(y, η) ≈ Float64(y == 1 ? s : -λ) rtol = 2e-13
                    @test G._isdm_cloglog_obs_weight(y, η) ≈ Float64(y == 1 ? w : λ) rtol = 5e-13
                end
                @test G._isdm_dbinom_cloglog(2, η, 3) ≈ Float64(log(big(3)) + 2lp - λ) rtol = 2e-13
            end
        end
        @test G._isdm_row_logpdf(2, 0.0, -800.0) == 0
        @test G._isdm_row_logpdf(2, 1.0, -800.0) == -800.0
    end

    @testset "Observed cell curvature, damping and retry" begin
        cell = ([0.0], [1], [1], [50.0], ones(1, 1))
        @test !last(G._isdm_cell_mode(cell...; maxiter = 3))
        z, ok = G._isdm_cell_mode_retry(cell...; maxiter = 3)
        @test ok && abs(z[1] + exp(50 + z[1])) < 1e-11
        @test !last(G._isdm_cell_mode_retry(cell...; maxiter = 0))
        # A tiny change in z can still move eta by a whole unit.
        large = ([0.0], [1], [1], [-20.0], fill(1e12, 1, 1))
        @test !last(G._isdm_cell_mode(large...; maxiter = 1))
        zl, ok = G._isdm_cell_mode_retry(large...)
        @test ok && abs(zl[1] + 1e12 * exp(-20 + 1e12*zl[1])) < 1e-20
        zs, ok = G._isdm_cell_mode_retry(cell[1:4]..., ones(1, 2))
        @test ok && norm(zs .+ exp(50 + sum(zs))) < 1e-10
        mixed = ([3., 0., 1., 1.], [2, 1, 2, 1], [1, 1, 2, 2],
                 [0.8, -1.0, -0.2, -19.5], [0.7 0.0; -0.4 0.5])
        z, ok = G._isdm_cell_mode_retry(mixed...; z_init = [25., -8.])
        lp = v -> G._isdm_cell_logpost(mixed..., v)
        @test ok && norm(ForwardDiff.gradient(lp, z)) < 1e-11
        retry, success = G._isdm_cell_mode_retry(mixed...; z_init = [2000., 0.])
        @test success && norm(retry - z) < 1e-11
        g, H = differences(lp, z)
        @test norm(g) < 1e-9 && isposdef(Symmetric(-H))
        @test maximum(abs, ForwardDiff.hessian(lp, z) - H) < 1e-7
        @test G._isdm_cell_value_at(mixed..., z) ≈ lp(z) - logdet(Symmetric(-H))/2 atol = 1e-8
    end

    @testset "iSDM differential at shared, unique and frequency-weighted designs" begin
        for name in ("predict", "predict_default", "ms3", "srcform_mixed")
            c = name == "predict_default" ? isdm_psi_case(name) : isdm_case(name)
            data = read_isdm_csv(c.csv)
            if name == "ms3"
                # Explicit weights are refused by both public interfaces.
                # Integer frequencies repeat rows INSIDE each latent unit.
                freq = [s == "survey" ? 3 : s == "gbif" ? 2 : 1 for s in data.isdm_source]
                @test_throws ArgumentError isdm_table(c.formula, data; family = c.family, weights = freq)
                idx = [i for i in eachindex(freq) for _ in 1:freq[i]]
                data = map(col -> col[idx], data)
            end
            t = isdm_table(c.formula, data; family = c.family)
            pX, p = size(t.X, 2), length(t.trait_levels)
            b = [0.2sin(i) for i in 1:pX]
            L = t.K == 0 ? zeros(p, 0) : reshape([0.65, -0.35], p, 1)
            θ = t.unique ? G._isdm_pack(b, L, [-0.7, -0.4]) : G._isdm_pack(b, L)
            function marginal(v, tol)
                β, A, d = t.unique ? G._isdm_unpack_unique(v, pX, p, t.K)[1:3] :
                                    (G._isdm_unpack(v, pX, p, t.K)..., nothing)
                isdm_marginal_loglik_laplace(t, A, β; theta_diag_B = d, tol)
            end
            g = G.isdm_laplace_grad(t, θ)
            @test g !== nothing && all(isfinite, g)
            # Resolve the mode at both perturbations. No external polishing
            # of the Float64 objective or borrowing the analytic gradient.
            function central(x, h, tol)
                [(marginal(x + v, tol) - marginal(x - v, tol)) / (2h)
                 for v in eachcol(h * Matrix{eltype(x)}(I, length(x), length(x)))]
            end
            ref = central(BigFloat.(θ), big"1e-12", big"1e-25")
            @test maximum(abs, g - ref) < 1e-9
            @test maximum(abs, g - central(θ, 1e-5, 1e-9)) < 1e-7
            if t.K > 0
                @test G.isdm_laplace_grad(t, θ; maxiter = 0) === nothing
                @test marginal(θ, 1e-12) ≈ marginal(θ, 1e-9) atol = 1e-11
            else
                bad = copy(θ)
                bad[1] = 800.0
                @test marginal(bad, 1e-9) == -Inf
                @test G.isdm_laplace_grad(t, bad) === nothing
            end
        end
    end
end

end # module
