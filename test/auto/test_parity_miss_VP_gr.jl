# Parity row miss_VP_gr: VP / gr / phylo_rr / spde deprecated aliases.
using Test, LinearAlgebra, Random, GLLVModels

const _FIXTURE_DIR = joinpath(@__DIR__, "..", "fixtures", "parity_miss_VP_gr")
const _JSON_PATH = joinpath(_FIXTURE_DIR, "parity_miss_VP_gr.json")

function _parity_close(a::Real, b::Real)
    aa, bb = float(a), float(b)
    return abs(aa - bb) <= 1e-6 + 1e-4 * max(abs(aa), abs(bb))
end

function _parity_vectors_close(va, vb)
    length(va) == length(vb) || return false
    return all(_parity_close(va[i], vb[i]) for i in eachindex(va))
end

@testset "parity miss_VP_gr deprecated aliases" begin
    @testset "phylo_rr marker matches phylo_latent fit" begin
        rng = MersenneTwister(20261206)
        newick = "(((s1:2,s2:2):1,(s3:1,s4:1):2):1,((s5:1.5,s6:1.5):1,(s7:1,s8:1):1.5):1.5);"
        phy = augmented_phy(newick; correlation = true)
        C = GLLVModels.sigma_phy_dense(phy)
        tips = copy(phy.leaf_names)
        sort!(tips)
        p, m = 3, 8
        beta = [-0.2, 0.1, 0.3]
        Λ = [0.5 0.2; 0.2 0.4; -0.1 0.3]
        g = cholesky(Symmetric(C + 1e-12I)).L * randn(rng, m, 2)
        Y = beta .+ Λ * g' .+ 0.25 .* randn(rng, p, m)
        species = tips
        fit_canon = fit_phylo_latent_gllvm(Y, species; d = 2, vcv = C, tip_labels = tips, g_tol = 1e-4)
        kw_rr = phylo_rr(:species; d = 2)
        @test kw_rr isa PhyloLatentKeyword
        @test kw_rr == phylo_latent(:species; d = 2)
        fit_alias = fit_phylo_latent_keyword(Y, species, kw_rr; vcv = C, tip_labels = tips, g_tol = 1e-4)
        @test fit_canon.loglik ≈ fit_alias.loglik rtol = 0 atol = 1e-10
        @test fit_canon.loading ≈ fit_alias.loading
    end

    @testset "gr marker matches phylo_indep(common=true) fit" begin
        rng = MersenneTwister(99)
        p, n = 3, 12
        Y = randn(rng, p, n)
        groups = repeat(1:4; inner = 3)
        L = randn(rng, 4, 4)
        K = Matrix(Symmetric(L * L' + 0.5I))
        fit_canon = fit_kernel_indep_gllvm(Y, K, groups; common = true)
        kw_gr = gr(:species)
        @test kw_gr == phylo_indep(:species; common = true)
        fit_alias = fit_gr_keyword(Y, K, groups, kw_gr)
        @test fit_canon.loglik ≈ fit_alias.loglik rtol = 0 atol = 1e-12
    end

    @testset "spde marker matches spatial_indep marker kind" begin
        @test spde(:coords, :trait) isa SpatialIndepKeyword
        @test spatial_indep() isa SpatialIndepKeyword
    end

    @testset "VP two-level shares" begin
        rng = MersenneTwister(42)
        indiv = repeat(1:6; inner = 4)
        p, n = 3, length(indiv)
        Y = randn(rng, p, n)
        fit = fit_twolevel_gaussian(Y, indiv; K_B = 1, K_W = 1)
        M = VP(fit)
        @test size(M, 1) == p
        @test all(x -> isfinite(x) && x >= 0, M)
        @test all(i -> isapprox(sum(view(M, i, :)), 1.0; atol = 1e-10), 1:p)
        props = extract_proportions(fit; format = :wide)
        @test length(props.trait) == p
    end

    # R `as.vector` on a matrix is column-major: column 1 (all traits), then
    # column 2, and so on. Row order is `rownames` (R's trait order).
    function _r_vp_matrix(vp)
        names = String.(vp["colnames"])
        shares = Float64.(vp["shares"])
        k = length(names)
        k > 0 || error("VP fixture has no column names")
        ntrait, rem = divrem(length(shares), k)
        rem == 0 || error("VP shares length $(length(shares)) is not a multiple of $k columns")
        return names, reshape(shares, ntrait, k)
    end

    # Trait × key grid from the long response table. `trait_levels` and
    # `key_levels` set the row and column order (R factor levels).
    function _wide_responses(traits, keys, values, trait_levels, key_levels)
        p = length(trait_levels)
        n = length(key_levels)
        Y = Matrix{Float64}(undef, p, n)
        ti = Dict(string(t) => i for (i, t) in enumerate(trait_levels))
        ki = Dict(string(k) => j for (j, k) in enumerate(key_levels))
        filled = falses(p, n)
        for (t, k, v) in zip(traits, keys, values)
            i = ti[string(t)]
            j = ki[string(k)]
            filled[i, j] && error("duplicate response at trait=$t, key=$k")
            Y[i, j] = Float64(v)
            filled[i, j] = true
        end
        all(filled) || error("response grid is missing a trait × key cell")
        return Y
    end

    function _toml_matrix(rows)
        return Matrix{Float64}(reduce(hcat, (Float64.(row) for row in rows))')
    end

    _toml_path = joinpath(_FIXTURE_DIR, "parity_miss_VP_gr.toml")
    if isfile(_toml_path)
        using TOML
        data = TOML.parsefile(_toml_path)
        @testset "R fixture pins ($(basename(_toml_path)))" begin
            prov = data["provenance"]
            @test prov["seed"] == 20261206
            @test String(prov["gllvmTMB_sha"]) == "1763c294b874ef2eb55dac73383d157d5200b7f5"
            @test String(prov["r_version"]) == "4.6.0"

            pl = data["phylo_latent_twin"]
            @test isfinite(pl["loglik_latent"]) && isfinite(pl["loglik_rr"])
            @test _parity_close(pl["loglik_latent"], pl["loglik_rr"])
            coef_latent = Float64.(pl["coef_latent"])
            @test length(coef_latent) == 3
            @test all(isfinite, coef_latent)

            gr = data["gr_twin"]
            @test isfinite(gr["loglik_gr"]) && isfinite(gr["loglik_phylo_indep"])
            @test _parity_close(gr["loglik_gr"], gr["loglik_phylo_indep"])

            vp = data["vp_twolevel"]
            col_names, M = _r_vp_matrix(vp)
            @test col_names == ["rr_B", "diag_W", "residual"]
            @test size(M) == (3, 3)
            for i in 1:size(M, 1)
                @test all(x -> isfinite(x) && x >= 0, @view M[i, :])
                @test _parity_close(sum(@view M[i, :]), 1.0)
            end

            @testset "Julia phylo_latent and gr versus saved responses" begin
                tips = String.(pl["tip_label"])
                Y = _wide_responses(pl["trait"], pl["species"], pl["value"],
                    ["t1", "t2", "t3"], tips)
                C = _toml_matrix(pl["Cphy"])
                fit = fit_phylo_latent_gllvm(Y, tips; d = 2, vcv = C, tip_labels = tips)
                @test _parity_close(fit.loglik, pl["loglik_latent"])
                # Fixed effects. Loadings and the shared residual variance are
                # not in the fixture, so those variance components are not asserted.
                @test _parity_vectors_close(fit.beta, coef_latent)
                # Same responses and Cphy as the R `gr` / `phylo_indep` twin.
                fit_gr = fit_kernel_indep_gllvm(Y, C, collect(1:length(tips)); common = true)
                @test _parity_close(fit_gr.loglik, gr["loglik_gr"])
            end

            @testset "Julia variance shares versus R VP on saved responses" begin
                # R model: trait intercepts, latent(0 + trait | unit, d = 1,
                # unique = FALSE), indep(0 + trait | unit_observation), Gaussian
                # residual. `VP(::TwoLevelFit)` is a different component set and
                # is not compared.
                trait_levels = String.(vp["rownames"])
                uo = String.(vp["unit_observation"])
                units = String.(vp["unit"])
                obs_levels = unique(uo)
                Y = _wide_responses(vp["trait"], uo, vp["value"], trait_levels, obs_levels)
                unit_of = Dict(uo[i] => units[i] for i in eachindex(uo))
                unit_levels = unique(units)
                unit_ids = [findfirst(==(unit_of[o]), unit_levels) for o in obs_levels]
                n_obs = length(obs_levels)
                n_unit = length(unit_levels)
                src_b = SourceCovariance(Matrix{Float64}(I, n_unit, n_unit);
                    groups = unit_ids, name = :unit, mode = :latent, rank = 1, unique = false)
                src_w = SourceCovariance(Matrix{Float64}(I, n_obs, n_obs);
                    groups = collect(1:n_obs), name = :unit_obs, mode = :indep)
                fit = fit_gaussian_sources(Y; sources = [src_b, src_w])
                @test _parity_close(fit.loglik, vp["loglik"])
                rr_B = diag(fit.trait_covariances[1])
                diag_W = diag(fit.trait_covariances[2])
                resid = fit.sigma_eps^2
                total = rr_B .+ diag_W .+ resid
                share_col = Dict(col_names[j] => M[:, j] for j in eachindex(col_names))
                # `diag_W` and `residual` both add an observation-level diagonal
                # (`Diagonal(d) + σ² I`), so the split is not identified. Assert
                # the latent share and the summed within-observation share only.
                @test _parity_vectors_close(rr_B ./ total, share_col["rr_B"])
                @test _parity_vectors_close((diag_W .+ resid) ./ total,
                    share_col["diag_W"] .+ share_col["residual"])
            end

            # `spde_pair` is not asserted. Per-trait `fit_spde_gaussian` on the
            # saved lon/lat does not meet the scorecard comparator against
            # `loglik_spatial_indep`, and the fixture stores no mesh or SPDE
            # parameters to match.
        end
    else
        @test_skip "R fixture $(basename(_toml_path)) not generated yet (run generate_parity_miss_VP_gr.R)"
    end
end