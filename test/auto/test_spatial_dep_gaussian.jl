using GLLVModels
using Test
using Random
using LinearAlgebra
using SparseArrays
import Distributions

# Dense trait-major marginal: vec(Y') ~ N(vec(μ'), Σ ⊗ R + diag(σ²) ⊗ I).
function _dense_spatial_dep_loglik(Y, A, Q, Σ, σ2, μ)
    p, n = size(Y)
    R = Matrix(A) * (Matrix(Q) \ Matrix(A'))
    V = kron(Σ, R) + kron(Diagonal(σ2), Matrix{Float64}(I, n, n))
    y = vec(transpose(Y))
    m = vec(transpose(μ))
    return Distributions.logpdf(Distributions.MvNormal(m, Symmetric((V .+ V') ./ 2)), y)
end

function _simulate_spatial_dep(rng, locs, nodes, tris, μ, Σ, κ, σ)
    Cdiag, G = spde_fem(nodes, tris)
    A = spde_projector(nodes, tris, locs)
    Q = spde_precision(Cdiag, G, κ, 1.0)
    N = size(nodes, 1)
    p = size(Σ, 1)
    Z = randn(rng, N, p)
    W = cholesky(Symmetric(Matrix(Q))).U \ Z
    spatial = A * (W * cholesky(Symmetric(Σ)).L')
    Y = μ .+ transpose(spatial) .+ σ .* randn(rng, p, size(locs, 1))
    return Y, A, Q
end

@testset "spatial_dep Gaussian Arc 1" begin
    @testset "marginal loglik matches the dense Gaussian" begin
        nodes, tris = spde_mesh_grid((0.0, 1.0), (0.0, 1.0); nx = 3, ny = 3)
        locs = [0.2 0.3; 0.25 0.75; 0.5 0.45; 0.8 0.2; 0.7 0.85]
        Cdiag, G = spde_fem(nodes, tris)
        A = spde_projector(nodes, tris, locs)
        κ = 1.4
        Q = spde_precision(Cdiag, G, κ, 1.0)
        Σ = [1.1 0.4; 0.4 0.8]
        σ2 = [0.3, 0.5]
        μ = [0.2 -0.1 0.0 0.4 -0.2; -0.3 0.1 0.2 -0.4 0.05]
        Random.seed!(19)
        Y = μ .+ randn(2, 5)
        ll = spatial_dep_gaussian_marginal_loglik(Y, A, Q, Σ, σ2; μ = μ)
        dense = _dense_spatial_dep_loglik(Y, A, Q, Σ, σ2, μ)
        @test ll ≈ dense atol = 1e-6 rtol = 1e-6
        # A length-p μ is a per-trait intercept.
        μ0 = fill(0.25, 2)
        ll_vec = spatial_dep_gaussian_marginal_loglik(Y, A, Q, Σ, σ2; μ = μ0)
        ll_mat = spatial_dep_gaussian_marginal_loglik(Y, A, Q, Σ, σ2; μ = repeat(μ0, 1, 5))
        @test ll_vec ≈ ll_mat atol = 1e-8

        s = 1.7
        σ2_1 = 0.4
        Y1 = Y[1:1, :]
        μ1 = fill(0.3, 1, 5)
        Qf = spde_precision(Cdiag, G, κ, 1 / sqrt(s))
        ll_dep = spatial_dep_gaussian_marginal_loglik(Y1, A, Q, fill(s, 1, 1), [σ2_1]; μ = μ1)
        ll_uni = spde_gaussian_marginal_loglik(vec(Y1), A, Qf, σ2_1; μ = 0.3)
        @test ll_dep ≈ ll_uni atol = 1e-6 rtol = 1e-6

        @test spatial_dep_gaussian_marginal_loglik(Y, A, Q, [1.0 2.0; 2.0 1.0], σ2; μ = μ) == -Inf
        @test spatial_dep_gaussian_marginal_loglik(Y, A, Q, Σ, [-0.1, 0.2]; μ = μ) == -Inf
        @test_throws DimensionMismatch spatial_dep_gaussian_marginal_loglik(
            Y, A, Q, ones(3, 3), σ2; μ = μ)
    end

    @testset "parameter recovery and accessors" begin
        # Seeded 8×8 grid. The Matérn scale and the nugget share a ridge, so the
        # bands below are finite-sample recovery bands for this design, not
        # numerical tolerances on the likelihood.
        Random.seed!(3)
        nodes, tris = spde_mesh_grid((0.0, 8.0), (0.0, 8.0); nx = 8, ny = 8)
        locs = nodes
        κ = 1.0
        Σ = [12.0 7.2; 7.2 10.0]
        σ = [0.5, 0.55]
        β = [0.5, -0.4]
        μ = β .* ones(2, size(locs, 1))
        Y, = _simulate_spatial_dep(Random.default_rng(), locs, nodes, tris, μ, Σ, κ, σ)
        fit = fit_spatial_dep_gllvm(Y, locs; mesh = (nodes, tris),
                                   family = Distributions.Normal(),
                                   κ_init = 1.0, g_tol = 1e-4, iterations = 200)
        @test fit isa SpatialDepGaussianFit
        @test fit.converged
        @test isfinite(loglikelihood(fit))
        Qhat = spde_precision(spde_fem(nodes, tris)..., fit.κ, 1.0)
        ll_hat = spatial_dep_gaussian_marginal_loglik(Y, fit.A, Qhat, fit.Σ, fit.σ2; μ = fit.β * ones(1, size(Y, 2)))
        @test loglikelihood(fit) ≈ ll_hat atol = 1e-5
        Cdiag, G = spde_fem(nodes, tris)
        A = spde_projector(nodes, tris, locs)
        Qtrue = spde_precision(Cdiag, G, κ, 1.0)
        ll_true = spatial_dep_gaussian_marginal_loglik(Y, A, Qtrue, Σ, σ .^ 2; μ = μ)
        @test loglikelihood(fit) >= ll_true - 1e-2

        @test fit.β[:, 1] ≈ β atol = 0.75
        @test fit.κ ≈ κ rtol = 0.3
        ρ = Σ[1, 2] / sqrt(Σ[1, 1] * Σ[2, 2])
        @test extract_Sigma(fit).R[1, 2] ≈ ρ atol = 0.3
        @test extract_Sigma(fit).R[1, 2] > 0
        @test extract_Sigma(fit).Sigma ≈ fit.Σ
        @test extract_Sigma(fit).kappa == fit.κ
        @test maximum(abs, extract_Sigma(fit).Sigma .- Σ) < 4
        @test sqrt.(fit.σ2) ≈ σ atol = 0.4

        @test nobs(fit) == length(Y)
        @test dof(fit) == length(fit.θ)
        @test aic(fit) ≈ 2 * dof(fit) - 2 * loglikelihood(fit)
        @test bic(fit) ≈ dof(fit) * log(nobs(fit)) - 2 * loglikelihood(fit)
        @test bic(fit, Y) ≈ bic(fit)
        @test coef(fit) == vec(fit.β)
        V = vcov(fit)
        se = stderror(fit)
        @test size(V) == (length(fit.θ), length(fit.θ))
        @test all(isfinite, V)
        @test all(se .> 0)
        @test all(isfinite, se)
        @test se ≈ sqrt.(diag(V))
        ci = confint(fit; level = 0.95)
        @test ci.term == fit.terms
        @test ci.se ≈ se
        @test all(ci.lower .< ci.estimate .< ci.upper)
        @test ci.pd_hessian
        @test size(fitted(fit)) == size(Y)
        @test residuals(fit) ≈ Y .- fitted(fit)
        @test fitted(fit, Y) ≈ fitted(fit) atol = 1e-8
        @test vcov(fit, Y) ≈ V
        @test_throws ArgumentError confint(fit; method = :profile)
        @test_throws ArgumentError extract_Sigma(fit; level = :unit)
    end

    @testset "covariates and mesh object" begin
        Random.seed!(3)
        nodes, tris = spde_mesh_grid((0.0, 8.0), (0.0, 8.0); nx = 8, ny = 8)
        locs = nodes
        X = locs[:, 1] .- (sum(locs[:, 1]) / size(locs, 1))
        β = [0.3 0.8; -0.2 -0.5]
        D = [ones(size(locs, 1)) X]
        μ = β * D'
        Σ = [12.0 7.2; 7.2 10.0]
        σ = [0.5, 0.55]
        κ = 1.0
        Y, = _simulate_spatial_dep(Random.default_rng(), locs, nodes, tris, μ, Σ, κ, σ)
        fit = fit_spatial_dep_gllvm(Y, locs; mesh = (nodes, tris), X = X,
                                   κ_init = 1.0, g_tol = 1e-4, iterations = 200)
        @test fit.converged
        @test fit.β ≈ β atol = 0.75
        @test fit.κ ≈ κ rtol = 0.3
        @test sqrt.(fit.σ2) ≈ σ atol = 0.4
        @test size(coef(fit)) == (4,)
        Cdiag, G = spde_fem(nodes, tris)
        A = spde_projector(nodes, tris, locs)
        mesh = GLLVModels.GllvmTMBMesh(locs, ["x", "y"], nodes, tris, size(nodes, 1),
                                       A, nothing, Cdiag, G)
        quick = fit_spatial_dep_gllvm(Y, mesh; X = X, iterations = 1, g_tol = 1e-2)
        @test quick isa SpatialDepGaussianFit
        @test size(quick.Y) == size(Y)
        via_kw = fit_spatial_dep_gllvm(Y; mesh = mesh, X = X, iterations = 1, g_tol = 1e-2)
        @test via_kw isa SpatialDepGaussianFit
    end

    @testset "validation" begin
        Y = randn(3, 6)
        locs = rand(6, 2)
        nodes, tris = spde_mesh_grid(locs; nx = 3, ny = 3)
        @test_throws ArgumentError fit_spatial_dep_gllvm(Y)
        msg = try
            fit_spatial_dep_gllvm(Y, randn(3, 2))
            ""
        catch err
            sprint(showerror, err)
        end
        @test occursin("not implemented yet", msg)
        @test occursin("mesh", msg)
        @test occursin("SPDE", msg)
        @test_throws ArgumentError fit_spatial_dep_gllvm(Y, locs)
        @test_throws ArgumentError fit_spatial_dep_gllvm(Y, rand(5, 2); mesh = (nodes, tris))
        @test_throws ArgumentError fit_spatial_dep_gllvm(Y, rand(6, 3); mesh = (nodes, tris))
        @test_throws ArgumentError fit_spatial_dep_gllvm(Y, locs; mesh = :not_a_mesh)
        @test_throws ArgumentError fit_spatial_dep_gllvm(Y, (nodes, tris))
        @test_throws ArgumentError fit_spatial_dep_gllvm(Y, locs; mesh = (nodes, tris),
                                                          family = Distributions.Poisson())
        @test_throws ArgumentError fit_spatial_dep_gllvm(Y, locs; mesh = (nodes, tris), rho = 0.4)
        @test_throws ArgumentError fit_spatial_dep_gllvm(Y, locs; mesh = (nodes, tris), K = 1)
        @test_throws ArgumentError fit_spatial_dep_gllvm(Y, locs; mesh = (nodes, tris), α = 3)
        @test_throws ArgumentError fit_spatial_dep_gllvm(Y, locs; mesh = (nodes, tris), iterations = 0)
        @test_throws ArgumentError fit_spatial_dep_gllvm(Y, locs; mesh = (nodes, tris), κ_init = -1)
        bad = copy(Y)
        bad[1, 1] = NaN
        @test_throws ArgumentError fit_spatial_dep_gllvm(bad, locs; mesh = (nodes, tris))
        @test_throws ArgumentError fit_spatial_dep_gllvm(Y, locs; mesh = (nodes, tris), X = rand(5, 1))
        @test_throws ArgumentError fit_spatial_dep_gllvm(Y, locs; mesh = (nodes[:, 1:1], tris))
    end

    @testset "the fit does not depend on the units" begin
        # The recovery design below: the field is well identified there.
        Random.seed!(3)
        nodes, tris = spde_mesh_grid((0.0, 8.0), (0.0, 8.0); nx = 8, ny = 8)
        locs = nodes
        Y, = _simulate_spatial_dep(Random.default_rng(), locs, nodes, tris,
                                   zeros(2, size(locs, 1)), [12.0 7.2; 7.2 10.0], 1.0,
                                   [0.5, 0.55])
        base = fit_spatial_dep_gllvm(Y, locs; mesh = (nodes, tris))
        # Coordinates in units 1000 times smaller: same likelihood, κ / 1000.
        far = fit_spatial_dep_gllvm(Y, 1000 .* locs; mesh = (1000 .* nodes, tris))
        @test far.loglik ≈ base.loglik atol = 1e-3
        @test far.κ * 1000 ≈ base.κ rtol = 1e-2
        # A response with a large variance is fitted, not refused.
        s = 5000.0
        big = fit_spatial_dep_gllvm(s .* Y, locs; mesh = (nodes, tris))
        @test big.loglik ≈ base.loglik - length(Y) * log(s) atol = 1e-2
        @test big.κ ≈ base.κ rtol = 1e-2
    end

    @testset "exports and ambiguities" begin
        @test :SpatialDepGaussianFit in names(GLLVModels)
        @test :spatial_dep_gaussian_marginal_loglik in names(GLLVModels)
        doc = string(Base.Docs.doc(Base.Docs.Binding(GLLVModels, :fit_spatial_dep_gllvm)))
        @test occursin("Experimental", doc)
        ambs = detect_ambiguities(GLLVModels)
        bad = filter(ambs) do pair
            any(pair) do m
                occursin("SpatialDepGaussianFit", string(m.sig)) ||
                    m.name === :fit_spatial_dep_gllvm ||
                    m.name === :spatial_dep_gaussian_marginal_loglik
            end
        end
        @test isempty(bad)
    end
end
