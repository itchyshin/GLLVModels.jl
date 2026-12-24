# VP(fit::GllvmFit) and VP export mirroring R gllvmTMB::VP() (refs #1649).
using Test
using LinearAlgebra
using Random
using GLLVModels

@testset "VP export and VP(::GllvmFit) (#1649)" begin
    @testset "VP is exported from GLLVModels" begin
        @test :VP in names(GLLVModels)
        @test VP === GLLVModels.VP
    end

    @testset "standard Gaussian K > 0 fit (rr_B, residual)" begin
        rng = MersenneTwister(12231)
        p, K, n = 4, 1, 60
        Λ_true = reshape([0.8, 0.6, 0.4, -0.3], p, K)
        y = Λ_true * randn(rng, K, n) .+ 0.5 .* randn(rng, p, n)
        fit = fit_gaussian_gllvm(y; K = K)
        @test fit.converged

        M = VP(fit)
        @test M isa Matrix{Float64}
        @test size(M) == (p, 2)
        @test all(x -> isfinite(x) && 0.0 <= x <= 1.0, M)
        @test all(i -> isapprox(sum(@view M[i, :]), 1.0; atol = 1e-12), 1:p)

        rr_B = vec(sum(abs2, fit.pars.Λ; dims = 2))
        resid = fill(fit.pars.σ_eps^2, p)
        tot = rr_B .+ resid
        @test M[:, 1] ≈ rr_B ./ tot atol = 1e-12
        @test M[:, 2] ≈ resid ./ tot atol = 1e-12
        @test M[:, 1] ≈ extract_proportions(fit) atol = 1e-12
        @test M[:, 1] ≈ GLLVModels.proportions(fit; component = :shared) atol = 1e-12
        @test M[:, 2] ≈ GLLVModels.proportions(fit; component = :residual) atol = 1e-12
    end

    @testset "K > 0, has_diag = true fit (rr_B, diag_B, diag_W, residual)" begin
        rng = MersenneTwister(12232)
        p, K, n = 4, 1, 60
        Λ_true = reshape([0.8, 0.5, 0.4, -0.3], p, K)
        y = Λ_true * randn(rng, K, n) .+
            sqrt.([0.2, 0.1, 0.3, 0.15]) .* randn(rng, p, n) .+
            0.4 .* randn(rng, p, n)
        fit = fit_gaussian_gllvm(y; K = K, has_diag = true)

        M = VP(fit)
        @test M isa Matrix{Float64}
        @test size(M) == (p, 4)
        @test all(x -> isfinite(x) && 0.0 <= x <= 1.0, M)
        @test all(i -> isapprox(sum(@view M[i, :]), 1.0; atol = 1e-12), 1:p)

        rr_B = vec(sum(abs2, fit.pars.Λ; dims = 2))
        diag_B = Vector{Float64}(fit.pars.σ²_B)
        diag_W = Vector{Float64}(fit.pars.σ²_W)
        resid = fill(fit.pars.σ_eps^2, p)
        tot = rr_B .+ diag_B .+ diag_W .+ resid
        @test M[:, 1] ≈ rr_B ./ tot atol = 1e-12
        @test M[:, 2] ≈ diag_B ./ tot atol = 1e-12
        @test M[:, 3] ≈ diag_W ./ tot atol = 1e-12
        @test M[:, 4] ≈ resid ./ tot atol = 1e-12
        @test M[:, 1] ≈ extract_proportions(fit) atol = 1e-12

        # Synthetic fit with diag_B only (σ²_W === nothing): 3 columns (rr_B, diag_B, residual)
        model_db = GllvmModel(3, 1, 0, true, 0, false)
        pars_db = (σ_eps = 0.5, Λ = reshape([0.6, 0.8, 0.4], 3, 1),
                   β = Float64[], β_fixed = Bool[], alpha_lv = nothing,
                   Λ_W = nothing, σ²_B = [0.2, 0.3, 0.1], σ²_W = nothing,
                   Λ_phy = nothing, σ_phy = nothing, θ_packed = Float64[], n_sites = 10)
        fit_db = GllvmFit(model_db, pars_db, 0.0, 0, true, nothing, 0.0)
        M_db = VP(fit_db)
        @test size(M_db) == (3, 3)
        rr_B_db = [0.36, 0.64, 0.16]
        tot_db = rr_B_db .+ [0.2, 0.3, 0.1] .+ 0.25
        @test M_db[:, 1] ≈ rr_B_db ./ tot_db atol = 1e-12
        @test M_db[:, 2] ≈ [0.2, 0.3, 0.1] ./ tot_db atol = 1e-12
        @test M_db[:, 3] ≈ fill(0.25, 3) ./ tot_db atol = 1e-12
        @test all(i -> isapprox(sum(@view M_db[i, :]), 1.0; atol = 1e-12), 1:3)
    end

    @testset "K > 0, K_W > 0 fit (rr_B, rr_W, residual)" begin
        rng = MersenneTwister(12233)
        p, K, K_W, n = 5, 1, 1, 60
        Λ_B_t = reshape([0.7, 0.5, 0.4, -0.3, 0.2], p, K)
        Λ_W_t = reshape([0.3, 0.4, -0.2, 0.3, 0.5], p, K_W)
        y = Λ_B_t * randn(rng, K, n) .+ Λ_W_t * randn(rng, K_W, n) .+ 0.5 .* randn(rng, p, n)
        fit = fit_gaussian_gllvm(y; K = K, K_W = K_W)

        M = VP(fit)
        @test M isa Matrix{Float64}
        @test size(M) == (p, 3)
        @test all(x -> isfinite(x) && 0.0 <= x <= 1.0, M)
        @test all(i -> isapprox(sum(@view M[i, :]), 1.0; atol = 1e-12), 1:p)

        rr_B = vec(sum(abs2, fit.pars.Λ; dims = 2))
        rr_W = vec(sum(abs2, fit.pars.Λ_W; dims = 2))
        resid = fill(fit.pars.σ_eps^2, p)
        tot = rr_B .+ rr_W .+ resid
        @test M[:, 1] ≈ rr_B ./ tot atol = 1e-12
        @test M[:, 2] ≈ rr_W ./ tot atol = 1e-12
        @test M[:, 3] ≈ resid ./ tot atol = 1e-12
        @test M[:, 1] ≈ extract_proportions(fit) atol = 1e-12
    end

    @testset "phylogenetic fits (K_phy > 0 and/or has_phy_unique = true)" begin
        rng = MersenneTwister(12234)
        p, K, n = 4, 1, 16
        T_phy = randn(rng, p, p)
        S_raw = T_phy * T_phy' + 0.5 * I
        d_inv = 1.0 ./ sqrt.(diag(S_raw))
        Σ_phy = Matrix(Symmetric((d_inv .* S_raw) .* d_inv'))
        y = randn(rng, p, n)

        # K_phy > 0 only: rr_B, phylo_rr, residual
        fit_rr = fit_gaussian_gllvm(y; K = K, K_phy = 1, Σ_phy = Σ_phy)
        M_rr = VP(fit_rr)
        @test M_rr isa Matrix{Float64}
        @test size(M_rr) == (p, 3)
        @test all(x -> isfinite(x) && 0.0 <= x <= 1.0, M_rr)
        @test all(i -> isapprox(sum(@view M_rr[i, :]), 1.0; atol = 1e-12), 1:p)
        rr_B = vec(sum(abs2, fit_rr.pars.Λ; dims = 2))
        phylo_rr = vec(sum(abs2, fit_rr.pars.Λ_phy; dims = 2))
        resid = fill(fit_rr.pars.σ_eps^2, p)
        tot = rr_B .+ phylo_rr .+ resid
        @test M_rr[:, 1] ≈ rr_B ./ tot atol = 1e-12
        @test M_rr[:, 2] ≈ phylo_rr ./ tot atol = 1e-12
        @test M_rr[:, 3] ≈ resid ./ tot atol = 1e-12
        @test M_rr[:, 2] ≈ phylo_signal(fit_rr) atol = 1e-12

        # has_phy_unique = true only: rr_B, phylo_diag, residual
        fit_pu = fit_gaussian_gllvm(y; K = K, has_phy_unique = true, Σ_phy = Σ_phy)
        M_pu = VP(fit_pu)
        @test size(M_pu) == (p, 3)
        @test all(x -> isfinite(x) && 0.0 <= x <= 1.0, M_pu)
        @test all(i -> isapprox(sum(@view M_pu[i, :]), 1.0; atol = 1e-12), 1:p)
        rr_B_pu = vec(sum(abs2, fit_pu.pars.Λ; dims = 2))
        phylo_diag = abs2.(Vector{Float64}(fit_pu.pars.σ_phy))
        resid_pu = fill(fit_pu.pars.σ_eps^2, p)
        tot_pu = rr_B_pu .+ phylo_diag .+ resid_pu
        @test M_pu[:, 1] ≈ rr_B_pu ./ tot_pu atol = 1e-12
        @test M_pu[:, 2] ≈ phylo_diag ./ tot_pu atol = 1e-12
        @test M_pu[:, 3] ≈ resid_pu ./ tot_pu atol = 1e-12
        @test M_pu[:, 2] ≈ phylo_signal(fit_pu) atol = 1e-12

        # Both K_phy > 0 and has_phy_unique = true: rr_B, phylo_rr, phylo_diag, residual
        fit_both = fit_gaussian_gllvm(y; K = K, K_phy = 1, has_phy_unique = true, Σ_phy = Σ_phy)
        M_both = VP(fit_both)
        @test size(M_both) == (p, 4)
        @test all(x -> isfinite(x) && 0.0 <= x <= 1.0, M_both)
        @test all(i -> isapprox(sum(@view M_both[i, :]), 1.0; atol = 1e-12), 1:p)
        rr_B_b = vec(sum(abs2, fit_both.pars.Λ; dims = 2))
        phylo_rr_b = vec(sum(abs2, fit_both.pars.Λ_phy; dims = 2))
        phylo_diag_b = abs2.(Vector{Float64}(fit_both.pars.σ_phy))
        resid_b = fill(fit_both.pars.σ_eps^2, p)
        tot_b = rr_B_b .+ phylo_rr_b .+ phylo_diag_b .+ resid_b
        @test M_both[:, 1] ≈ rr_B_b ./ tot_b atol = 1e-12
        @test M_both[:, 2] ≈ phylo_rr_b ./ tot_b atol = 1e-12
        @test M_both[:, 3] ≈ phylo_diag_b ./ tot_b atol = 1e-12
        @test M_both[:, 4] ≈ resid_b ./ tot_b atol = 1e-12
        @test (M_both[:, 2] .+ M_both[:, 3]) ≈ phylo_signal(fit_both) atol = 1e-12
    end

    @testset "edge cases: empty components and zero-total rows" begin
        model_empty = GllvmModel(3, 0, 0, false, 0, false)
        pars_empty = (σ_eps = 0.0, Λ = zeros(Float64, 3, 0),
                      β = Float64[], β_fixed = Bool[], alpha_lv = nothing,
                      Λ_W = nothing, σ²_B = nothing, σ²_W = nothing,
                      Λ_phy = nothing, σ_phy = nothing, θ_packed = Float64[], n_sites = 5)
        fit_empty = GllvmFit(model_empty, pars_empty, 0.0, 0, true, nothing, 0.0)
        @test_throws ArgumentError VP(fit_empty)

        model_z = GllvmModel(3, 1, 0, false, 0, false)
        pars_z = (σ_eps = 0.0, Λ = reshape([0.5, 0.0, 0.3], 3, 1),
                  β = Float64[], β_fixed = Bool[], alpha_lv = nothing,
                  Λ_W = nothing, σ²_B = nothing, σ²_W = nothing,
                  Λ_phy = nothing, σ_phy = nothing, θ_packed = Float64[], n_sites = 5)
        fit_z = GllvmFit(model_z, pars_z, 0.0, 0, true, nothing, 0.0)
        M_z = VP(fit_z)
        @test size(M_z) == (3, 1)
        @test M_z[1, 1] ≈ 1.0
        @test isnan(M_z[2, 1])
        @test M_z[3, 1] ≈ 1.0
    end

    @testset "VP(::TwoLevelFit) regression" begin
        rng = MersenneTwister(12235)
        indiv = repeat(1:6; inner = 4)
        p, n = 3, length(indiv)
        Y = randn(rng, p, n)
        fit_tl = fit_twolevel_gaussian(Y, indiv; K_B = 1, K_W = 1)
        M_tl = VP(fit_tl)
        @test M_tl isa Matrix{Float64}
        @test size(M_tl, 1) == p
        @test size(M_tl, 2) >= 1
        @test all(x -> isfinite(x) && 0.0 <= x <= 1.0, M_tl)
        @test all(i -> isapprox(sum(@view M_tl[i, :]), 1.0; atol = 1e-10), 1:p)
    end

    @testset "unsupported fit type throws ArgumentError naming GllvmFit and TwoLevelFit" begin
        err = try
            VP((not_a_fit = true,))
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        msg = sprint(showerror, err)
        @test occursin("GllvmFit", msg)
        @test occursin("TwoLevelFit", msg)
    end
end
