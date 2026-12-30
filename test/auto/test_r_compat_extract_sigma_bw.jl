using GLLVModels, Test, Random, LinearAlgebra, SparseArrays

# Thin R-compatibility wrappers `extract_Sigma_B` and `extract_Sigma_W`
# mirroring `gllvmTMB`'s `extract_Sigma_B()` / `extract_Sigma_W()` (refs #1649).

module _ExtractSigmaBWNothingStub
    using GLLVModels
    struct NothingSigmaFit end
    GLLVModels.extract_Sigma(::NothingSigmaFit; level::Symbol = :unit, part::Symbol = :total) = nothing
end

@testset "R-compatible extract_Sigma_B and extract_Sigma_W wrappers" begin
    @testset "exported from GLLVModels" begin
        @test isdefined(GLLVModels, :extract_Sigma_B)
        @test isdefined(GLLVModels, :extract_Sigma_W)
        @test :extract_Sigma_B in names(GLLVModels)
        @test :extract_Sigma_W in names(GLLVModels)
    end

    @testset "GllvmFit (J1: no W tier, no diag)" begin
        rng = MersenneTwister(164901)
        p, K, n = 4, 2, 200
        Λ_true = 0.6 .* randn(rng, p, K)
        Y = Λ_true * randn(rng, K, n) .+ 0.4 .* randn(rng, p, n)
        fit = fit_gaussian_gllvm(Y; K = K)

        sb = @test_logs extract_Sigma_B(fit)
        ref_b = extract_Sigma(fit; level = :unit, part = :total)
        @test keys(sb) == (:Sigma_B, :R_B)
        @test sb.Sigma_B == ref_b.Sigma
        @test sb.R_B == ref_b.R
        @test size(sb.Sigma_B) == (p, p)
        @test size(sb.R_B) == (p, p)
        @test sb.Sigma_B ≈ sb.Sigma_B' atol = 1e-12
        @test sb.R_B ≈ sb.R_B' atol = 1e-12
        @test all(isapprox.(diag(sb.R_B), 1.0; atol = 1e-12))

        sw = @test_logs extract_Sigma_W(fit)
        ref_w = extract_Sigma(fit; level = :unit_obs, part = :total)
        @test keys(sw) == (:Sigma_W, :R_W)
        @test sw.Sigma_W == ref_w.Sigma
        @test sw.R_W == ref_w.R
        @test sw.Sigma_W ≈ (fit.pars.σ_eps^2) .* Matrix(I, p, p) atol = 1e-10
        @test sw.R_W ≈ Matrix(I, p, p) atol = 1e-12
    end

    @testset "GllvmFit (J2: W tier + diag)" begin
        rng = MersenneTwister(164902)
        p, K_B, K_W, n = 4, 1, 1, 250
        Λ_B = 0.6 .* randn(rng, p, K_B)
        Λ_W = 0.4 .* randn(rng, p, K_W)
        σ_B = 0.2 .+ 0.1 .* rand(rng, p)
        σ_W = 0.2 .+ 0.1 .* rand(rng, p)
        Y = Λ_B * randn(rng, K_B, n) .+ σ_B .* randn(rng, p, n) .+
            Λ_W * randn(rng, K_W, n) .+ σ_W .* randn(rng, p, n) .+
            0.3 .* randn(rng, p, n)
        fit = fit_gaussian_gllvm(Y; K = K_B, K_W = K_W, has_diag = true)

        sb = @test_logs extract_Sigma_B(fit)
        sw = @test_logs extract_Sigma_W(fit)
        ref_b = extract_Sigma(fit; level = :unit, part = :total)
        ref_w = extract_Sigma(fit; level = :unit_obs, part = :total)

        @test keys(sb) == (:Sigma_B, :R_B)
        @test keys(sw) == (:Sigma_W, :R_W)
        @test sb.Sigma_B == ref_b.Sigma
        @test sb.R_B == ref_b.R
        @test sw.Sigma_W == ref_w.Sigma
        @test sw.R_W == ref_w.R
        @test sb.Sigma_B ≈ sb.Sigma_B' atol = 1e-12
        @test sw.Sigma_W ≈ sw.Sigma_W' atol = 1e-12
        @test all(isapprox.(diag(sb.R_B), 1.0; atol = 1e-12))
        @test all(isapprox.(diag(sw.R_W), 1.0; atol = 1e-12))
    end

    # has_diag with K_W == 0: `Sigma_B` is the identified total and contains `Sigma_W` (#1307).
    @testset "GllvmFit (has_diag, K_W = 0): Sigma_B is the identified total" begin
        rng = MersenneTwister(164905)
        p, n = 4, 200
        Λ_B = 0.6 .* randn(rng, p, 1)
        Y = Λ_B * randn(rng, 1, n) .+ (0.3 .+ 0.2 .* rand(rng, p)) .* randn(rng, p, n)
        fit = fit_gaussian_gllvm(Y; K = 1, has_diag = true)
        @test fit.model.K_W == 0
        sb = extract_Sigma_B(fit)
        sw = extract_Sigma_W(fit)
        @test sb.Sigma_B == extract_Sigma(fit; level = :unit).Sigma
        @test sb.Sigma_B ≈ sigma_y_site(fit) rtol = 1e-12
        @test all(diag(sw.Sigma_W) .> 0)
        # The sum counts Sigma_W twice.
        @test diag(sb.Sigma_B .+ sw.Sigma_W) .- diag(sigma_y_site(fit)) ≈ diag(sw.Sigma_W) rtol = 1e-8
    end

    @testset "TwoLevelFit" begin
        rng = MersenneTwister(164903)
        p, K_B, K_W, nindiv, nobs = 3, 1, 1, 40, 4
        Λ_B = 0.6 .* randn(rng, p, K_B)
        Λ_W = 0.4 .* randn(rng, p, K_W)
        σ²_B = 0.1 .+ 0.1 .* rand(rng, p)
        σ²_W = 0.1 .+ 0.1 .* rand(rng, p)
        indiv = repeat(1:nindiv, inner = nobs)
        Y = zeros(p, nindiv * nobs)
        col = 0
        for _ in 1:nindiv
            b = Λ_B * randn(rng, K_B) .+ sqrt.(σ²_B) .* randn(rng, p)
            for _ in 1:nobs
                col += 1
                Y[:, col] = b .+ Λ_W * randn(rng, K_W) .+ sqrt.(σ²_W) .* randn(rng, p)
            end
        end
        fit = fit_twolevel_gaussian(Y, indiv; K_B = K_B, K_W = K_W)

        sb = @test_logs extract_Sigma_B(fit)
        sw = @test_logs extract_Sigma_W(fit)
        ref_b = extract_Sigma(fit; level = :unit, part = :total)
        ref_w = extract_Sigma(fit; level = :unit_obs, part = :total)

        @test keys(sb) == (:Sigma_B, :R_B)
        @test keys(sw) == (:Sigma_W, :R_W)
        @test sb.Sigma_B == ref_b.Sigma
        @test sb.R_B == ref_b.R
        @test sw.Sigma_W == ref_w.Sigma
        @test sw.R_W == ref_w.R
        @test sb.Sigma_B ≈ fit.Σ_B atol = 1e-12
        @test sw.Sigma_W ≈ fit.Σ_W atol = 1e-12

        @test sb.Sigma_B ≈ sb.Sigma_B' atol = 1e-12
        @test sw.Sigma_W ≈ sw.Sigma_W' atol = 1e-12
        @test sb.R_B ≈ sb.R_B' atol = 1e-12
        @test sw.R_W ≈ sw.R_W' atol = 1e-12
        @test all(isapprox.(diag(sb.R_B), 1.0; atol = 1e-12))
        @test all(isapprox.(diag(sw.R_W), 1.0; atol = 1e-12))
        @test all(abs.(sb.R_B) .<= 1.0 + 1e-12)
        @test all(abs.(sw.R_W) .<= 1.0 + 1e-12)
    end

    @testset "nothing pass-through matches R NULL" begin
        stub = _ExtractSigmaBWNothingStub.NothingSigmaFit()
        @test extract_Sigma_B(stub) === nothing
        @test extract_Sigma_W(stub) === nothing
    end

    @testset "non-Gaussian and unsupported-level behaviour" begin
        rng = MersenneTwister(164904)
        p, n = 3, 40
        η = 0.5 .* randn(rng, p, 1) * randn(rng, 1, n)
        Yp = [rand(rng, GLLVModels.Distributions.Poisson(exp(η[i, j] + 0.5))) for i in 1:p, j in 1:n]
        fit_p = fit_poisson_gllvm(Yp; K = 1)
        # `extract_Sigma` has a Poisson method (refs #1650), so the unit tier is returned;
        # there is no within-unit tier.
        out = extract_Sigma_B(fit_p)
        @test out.Sigma_B == extract_Sigma(fit_p; level = :unit, part = :total).Sigma
        @test_throws ArgumentError extract_Sigma_W(fit_p)

        # GroupedGaussianFit with only `:unit` supports extract_Sigma_B, refuses extract_Sigma_W.
        Y = [1.0 3.0; 2.0 4.0]
        D = [1.0 0.0; 0.0 1.0; 1.0 0.0; 0.0 1.0]
        term = GroupingTerm(:unit; mode = :indep)
        grouped = GroupedGaussianFit([1.0, 2.0], 0.7,
            [Matrix(Diagonal([0.25, 0.36]))], [term],
            [1.0, 2.0, log(0.5), log(0.6), log(0.7)],
            -10.0, true, 1e-7, -0.1, false, 7, :converged, D,
            Union{String,Symbol}["trait1", "trait2"],
            ["trait1", "trait2", "unit.log_sd[1]", "unit.log_sd[2]", "log_sigma_eps"],
            size(Y), Y, [sparse([1, 2], [1, 1], ones(2), 2, 1)])
        sb_g = extract_Sigma_B(grouped)
        ref_g = extract_Sigma(grouped; level = :unit, part = :total)
        @test keys(sb_g) == (:Sigma_B, :R_B)
        @test sb_g.Sigma_B == ref_g.Sigma
        @test sb_g.R_B == ref_g.R
        @test_throws ArgumentError extract_Sigma_W(grouped)

        # PrecisionMultivariateFit accepts only :phy/:phylo/:residual, so both :unit and :unit_obs throw ArgumentError.
        phy = PrecisionPhy(random_balanced_tree(2; branch_length = 0.5))
        precision = PrecisionMultivariateFit([1.0, 2.0], reshape([0.5, 0.2], 2, 1),
            [0.1, 0.2], [0.3, 0.4], :explicitunique, 1, phy, [1, 2], zeros(7),
            -11.0, false, 0.02, -0.3, true, 42.0, 4, :gradient_not_converged,
            Y, D, size(Y), Union{String,Symbol}["trait1", "trait2"])
        @test_throws ArgumentError extract_Sigma_B(precision)
        @test_throws ArgumentError extract_Sigma_W(precision)
    end
end
