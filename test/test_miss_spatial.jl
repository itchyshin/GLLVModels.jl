using GLLVModels, Test, DelimitedFiles, Distributions

const _MISS_SPATIAL_FIXTURE = joinpath(@__DIR__, "parity", "fixtures", "miss_spatial")

# Scorecard comparator: |a-b| <= 1e-6 + 1e-4*max(|a|,|b|).
_miss_spatial_close(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))

function _miss_spatial_read_estimates(path)
    raw = readdlm(path, ',', String; skipstart = 1)
    out = Dict{String,Float64}()
    for i in 1:size(raw, 1)
        key = strip(strip(raw[i, 1]), ['"', ' '])
        val = strip(strip(raw[i, 2]), ['"', ' '])
        out[key] = parse(Float64, val)
    end
    return out
end

@testset "spatial_latent formula term" begin
    term = :(spatial_latent(0 + trait | coords, d = 2))
    spec = GLLVModels._parse_spatial_latent_term(term)
    @test spec.d == 2
    @test spec.unique == false
    @test spec.rho == 1

    spec1 = GLLVModels._parse_spatial_latent_term(:(spatial_latent(0 + trait | coords)))
    @test spec1.d == 1

    mesh_term = :(spatial_latent(0 + trait | coords, d = 1, mesh = mesh, coords = coords))
    @test GLLVModels._parse_spatial_latent_term(mesh_term).d == 1

    @test_throws ArgumentError GLLVModels._parse_spatial_latent_term(:(spatial_latent(1 + x | coords, d = 1)))
    @test_throws ArgumentError GLLVModels._parse_spatial_latent_term(:(spatial_latent(1 | site)))
    @test_throws ArgumentError GLLVModels._parse_spatial_latent_term(:(spatial_latent(coords | trait, d = 1)))
    @test_throws ArgumentError GLLVModels._parse_spatial_latent_term(:(indep(0 + trait | g)))
    spec_u = GLLVModels._parse_spatial_latent_term(:(spatial_latent(0 + trait | coords, unique = true)))
    @test spec_u.unique == true
    spec_rho = GLLVModels._parse_spatial_latent_term(:(spatial_latent(0 + trait | coords, rho = 0.5)))
    @test spec_rho.rho == 0.5
    @test_throws ArgumentError GLLVModels._parse_spatial_latent_term(:(spatial_latent(0 + trait | coords, d = 0)))
    @test_throws ArgumentError GLLVModels._parse_spatial_latent_term(:(spatial_latent(0 + trait | coords, foo = 1)))

    Y = randn(2, 3)
    nodes = zeros(1, 2)
    tris = zeros(Int, 1, 3)
    locs = zeros(1, 2)
    @test_throws ArgumentError spatial_latent(Y, nodes, tris, locs; d = 1, unique = true)
    @test_throws ArgumentError spatial_latent(:(spatial_latent(0 + trait | coords, unique = true)),
                                             Y, nodes, tris, locs)
    @test_throws ArgumentError spatial_latent(:(spatial_latent(0 + trait | coords, rho = 0.5)),
                                             Y, nodes, tris, locs)
    @test_throws ArgumentError spatial_latent(Y, nodes, tris, locs; d = 3)
    @test_throws ArgumentError spatial_latent(Y, nodes, tris, locs; d = 1, rho = 0.2)
    @test_throws ArgumentError spatial_latent(Y, nodes, tris, locs; d = 1, K = 1)
    @test_throws ArgumentError spatial_latent(:(spatial_latent(0 + trait | coords, d = 2)),
                                             Y, nodes, tris, locs; d = 1)
end

@testset "miss_spatial Gaussian spatial_latent vs gllvmTMB" begin
    est_path = joinpath(_MISS_SPATIAL_FIXTURE, "r_estimates.csv")
    @test isfile(est_path)
    R = _miss_spatial_read_estimates(est_path)
    nodes = readdlm(joinpath(_MISS_SPATIAL_FIXTURE, "nodes.csv"), ',', Float64)
    tris = readdlm(joinpath(_MISS_SPATIAL_FIXTURE, "tris.csv"), ',', Int)
    locs = readdlm(joinpath(_MISS_SPATIAL_FIXTURE, "locs.csv"), ',', Float64)
    Y = readdlm(joinpath(_MISS_SPATIAL_FIXTURE, "Y.csv"), ',', Float64)

    # Fitter defaults (g_tol = 1e-5). Gaussian Laplace is the exact marginal.
    fit = spatial_latent(:(spatial_latent(0 + trait | coords, d = 1)),
                         Y, nodes, tris, locs; family = Normal())
    @test fit isa SPDELatentFit
    @test size(fit.Λ, 2) == 1
    @test size(fit.Λ, 1) == size(Y, 1)
    @test fit.converged

    # R stores Λ with the shared field scale absorbed (τ fixed at 1).
    # Julia reports (Λ, τ) separately; the identified loading is Λ/τ.
    # The K = 1 column sign is aligned to R's first loading.
    lam_r = [R["lambda_1_1"], R["lambda_2_1"], R["lambda_3_1"]]
    lam_j = vec(fit.Λ) ./ fit.τ
    align = sign(lam_r[1]) * sign(lam_j[1])
    lam_aligned = align .* lam_j

    pairs = [
        ("loglik", fit.loglik, R["loglik"]),
        ("kappa", fit.κ, R["kappa"]),
        ("sigma2", fit.dispersion, R["sigma2"]),
        ("sigma_eps", sqrt(fit.dispersion), R["sigma_eps"]),
        ("beta_1", fit.β[1], R["beta_1"]),
        ("beta_2", fit.β[2], R["beta_2"]),
        ("beta_3", fit.β[3], R["beta_3"]),
        ("lambda_1_1", lam_aligned[1], lam_r[1]),
        ("lambda_2_1", lam_aligned[2], lam_r[2]),
        ("lambda_3_1", lam_aligned[3], lam_r[3]),
    ]
    for (name, julia, r) in pairs
        absdiff = abs(julia - r)
        reldiff = absdiff / max(abs(julia), abs(r))
        println("MISS_SPATIAL ", name, " julia=", julia, " R=", r,
                " abs=", absdiff, " rel=", reldiff)
        @test _miss_spatial_close(julia, r)
    end
end

function _miss_spatial_check(tag, name, julia, r)
    absdiff = abs(julia - r)
    denom = max(abs(julia), abs(r))
    reldiff = denom == 0 ? 0.0 : absdiff / denom
    println("MISS_SPATIAL ", tag, " ", name, " julia=", julia, " R=", r,
            " abs=", absdiff, " rel=", reldiff)
    @test _miss_spatial_close(julia, r)
end

@testset "spatial_indep / spatial_scalar / spatial_dep formula terms" begin
    indep = GLLVModels._parse_spatial_mode_term(:(spatial_indep(0 + trait | coords)), :spatial_indep)
    @test indep.common == false
    @test indep.rho == 1
    tied = GLLVModels._parse_spatial_mode_term(
        :(spatial_indep(0 + trait | coords, common = true)), :spatial_indep)
    @test tied.common == true
    scalar = GLLVModels._parse_spatial_mode_term(:(spatial_scalar(0 + trait | coords)), :spatial_scalar)
    @test scalar.common == true
    dep = GLLVModels._parse_spatial_mode_term(
        :(spatial_dep(0 + trait | coords, mesh = mesh, rho = 1)), :spatial_dep)
    @test dep.rho == 1

    @test_throws ArgumentError GLLVModels._parse_spatial_mode_term(
        :(spatial_indep(coords | trait)), :spatial_indep)
    @test_throws ArgumentError GLLVModels._parse_spatial_mode_term(
        :(spatial_dep(1 + x | coords)), :spatial_dep)
    @test_throws ArgumentError GLLVModels._parse_spatial_mode_term(
        :(spatial_scalar(0 + trait | coords, common = true)), :spatial_scalar)
    @test_throws ArgumentError GLLVModels._parse_spatial_mode_term(
        :(spatial_indep(0 + trait | coords, d = 1)), :spatial_indep)
    # gllvmTMB 0.9.1 spatial_indep has no unique argument (match.call
    # unused argument). The wide traits() form without it is a separate pin.
    @test_throws ArgumentError GLLVModels._parse_spatial_mode_term(
        :(spatial_indep(0 + trait | coords, unique = true)), :spatial_indep)
    @test_throws ArgumentError GLLVModels._parse_spatial_mode_term(
        :(spatial_dep(0 + trait | coords, d = 3)), :spatial_dep)

    Y = randn(2, 3)
    nodes = zeros(1, 2)
    tris = zeros(Int, 1, 3)
    locs = zeros(1, 2)
    @test_throws ArgumentError spatial_indep(
        :(spatial_indep(0 + trait | coords, unique = true)), Y, nodes, tris, locs)
    @test_throws ArgumentError spatial_indep(Y, nodes, tris, locs; rho = 0.5)
    @test_throws ArgumentError spatial_indep(Y, nodes, tris, locs; family = Poisson())
    @test_throws ArgumentError spatial_indep(:(spatial_indep(0 + trait | coords, common = true)),
                                            Y, nodes, tris, locs; common = false)
    @test_throws ArgumentError spatial_scalar(Y, nodes, tris, locs; common = true)
    @test_throws ArgumentError spatial_scalar(:(spatial_scalar(0 + trait | coords, rho = 1)),
                                             Y, nodes, tris, locs)
    @test_throws ArgumentError spatial_dep(Y, nodes, tris, locs; d = 2)
    @test_throws ArgumentError spatial_dep(Y, nodes, tris, locs; K = 2)
    @test_throws ArgumentError spatial_dep(Y, nodes, tris, locs; unique = false)
    @test_throws ArgumentError spatial_dep(:(spatial_dep(0 + trait | coords, rho = 0.5)),
                                          Y, nodes, tris, locs)
    Ybad = copy(Y)
    Ybad[1, 1] = NaN
    @test_throws ArgumentError spatial_indep(Ybad, nodes, tris, locs)
end

@testset "miss_spatial Gaussian spatial_indep vs gllvmTMB" begin
    R = _miss_spatial_read_estimates(joinpath(_MISS_SPATIAL_FIXTURE, "r_estimates_indep.csv"))
    nodes = readdlm(joinpath(_MISS_SPATIAL_FIXTURE, "nodes.csv"), ',', Float64)
    tris = readdlm(joinpath(_MISS_SPATIAL_FIXTURE, "tris.csv"), ',', Int)
    locs = readdlm(joinpath(_MISS_SPATIAL_FIXTURE, "locs.csv"), ',', Float64)
    Y = readdlm(joinpath(_MISS_SPATIAL_FIXTURE, "Y.csv"), ',', Float64)

    fit = spatial_indep(:(spatial_indep(0 + trait | coords)), Y, nodes, tris, locs)
    @test fit isa SPDEIndepFit
    @test fit.common == false
    @test fit.converged
    @test length(fit.τ) == size(Y, 1)

    # tau_3 is not asserted. On this draw the trait-3 spatial variance is
    # negligible next to the nugget, and the two optimisers stop at different
    # points on that flat direction (Julia τ ≈ 1.6e3, R τ ≈ 11.6). loglik,
    # κ, σ², the intercepts, and the two identified scales do meet the comparator.
    pairs = [
        ("loglik", fit.loglik, R["loglik"]),
        ("kappa", fit.κ, R["kappa"]),
        ("sigma2", fit.σ2, R["sigma2"]),
        ("sigma_eps", sqrt(fit.σ2), R["sigma_eps"]),
        ("beta_1", fit.β[1], R["beta_1"]),
        ("beta_2", fit.β[2], R["beta_2"]),
        ("beta_3", fit.β[3], R["beta_3"]),
        ("tau_1", fit.τ[1], R["tau_1"]),
        ("tau_2", fit.τ[2], R["tau_2"]),
    ]
    for (name, julia, r) in pairs
        _miss_spatial_check("indep", name, julia, r)
    end
end

@testset "miss_spatial Gaussian spatial_scalar vs gllvmTMB" begin
    R = _miss_spatial_read_estimates(joinpath(_MISS_SPATIAL_FIXTURE, "r_estimates_scalar.csv"))
    Rc = _miss_spatial_read_estimates(joinpath(_MISS_SPATIAL_FIXTURE, "r_estimates_indep_common.csv"))
    @test R["loglik"] == Rc["loglik"]
    @test R["kappa"] == Rc["kappa"]
    @test R["tau_1"] == Rc["tau_1"]

    nodes = readdlm(joinpath(_MISS_SPATIAL_FIXTURE, "nodes.csv"), ',', Float64)
    tris = readdlm(joinpath(_MISS_SPATIAL_FIXTURE, "tris.csv"), ',', Int)
    locs = readdlm(joinpath(_MISS_SPATIAL_FIXTURE, "locs.csv"), ',', Float64)
    Y = readdlm(joinpath(_MISS_SPATIAL_FIXTURE, "Y.csv"), ',', Float64)

    scalar = spatial_scalar(:(spatial_scalar(0 + trait | coords)), Y, nodes, tris, locs)
    common = spatial_indep(:(spatial_indep(0 + trait | coords, common = true)),
                           Y, nodes, tris, locs)
    @test scalar isa SPDEIndepFit
    @test scalar.common && common.common
    @test scalar.converged && common.converged
    @test all(==(scalar.τ[1]), scalar.τ)

    # The two Julia spellings are the same fit.
    _miss_spatial_check("scalar-common", "loglik", scalar.loglik, common.loglik)
    _miss_spatial_check("scalar-common", "kappa", scalar.κ, common.κ)
    _miss_spatial_check("scalar-common", "sigma2", scalar.σ2, common.σ2)
    _miss_spatial_check("scalar-common", "tau", scalar.τ[1], common.τ[1])

    # κ and τ are not asserted against R. With one tied scale the fitted range
    # sits below the mesh spacing, so (κ, τ) trade off against each other.
    # loglik still agrees (Julia is within 1e-8 of R) and σ² and β are pinned.
    pairs = [
        ("loglik", scalar.loglik, R["loglik"]),
        ("sigma2", scalar.σ2, R["sigma2"]),
        ("sigma_eps", sqrt(scalar.σ2), R["sigma_eps"]),
        ("beta_1", scalar.β[1], R["beta_1"]),
        ("beta_2", scalar.β[2], R["beta_2"]),
        ("beta_3", scalar.β[3], R["beta_3"]),
    ]
    for (name, julia, r) in pairs
        _miss_spatial_check("scalar", name, julia, r)
    end
    for (name, julia, r) in (
            ("loglik", common.loglik, R["loglik"]),
            ("sigma2", common.σ2, R["sigma2"]),
            ("beta_1", common.β[1], R["beta_1"]),
            ("beta_2", common.β[2], R["beta_2"]),
            ("beta_3", common.β[3], R["beta_3"]),
        )
        _miss_spatial_check("indep-common", name, julia, r)
    end
end

@testset "miss_spatial Gaussian spatial_dep vs gllvmTMB" begin
    R = _miss_spatial_read_estimates(joinpath(_MISS_SPATIAL_FIXTURE, "r_estimates_dep.csv"))
    nodes = readdlm(joinpath(_MISS_SPATIAL_FIXTURE, "nodes.csv"), ',', Float64)
    tris = readdlm(joinpath(_MISS_SPATIAL_FIXTURE, "tris.csv"), ',', Int)
    locs = readdlm(joinpath(_MISS_SPATIAL_FIXTURE, "locs.csv"), ',', Float64)
    Y = readdlm(joinpath(_MISS_SPATIAL_FIXTURE, "Y.csv"), ',', Float64)

    fit = spatial_dep(:(spatial_dep(0 + trait | coords)), Y, nodes, tris, locs; family = Normal())
    @test fit isa SPDELatentFit
    @test size(fit.Λ) == (size(Y, 1), size(Y, 1))
    @test fit.converged

    pairs = [
        ("loglik", fit.loglik, R["loglik"]),
        ("kappa", fit.κ, R["kappa"]),
        ("sigma2", fit.dispersion, R["sigma2"]),
        ("sigma_eps", sqrt(fit.dispersion), R["sigma_eps"]),
        ("beta_1", fit.β[1], R["beta_1"]),
        ("beta_2", fit.β[2], R["beta_2"]),
        ("beta_3", fit.β[3], R["beta_3"]),
    ]
    for (name, julia, r) in pairs
        _miss_spatial_check("dep", name, julia, r)
    end

    # R fixes the field scale at 1. Julia's identified factor is Λ/τ.
    # Each column sign follows the diagonal, matching the K = 1 spatial_latent pin.
    lam = fit.Λ ./ fit.τ
    for k in 1:size(lam, 2)
        if lam[k, k] * R["lambda_$(k)_$(k)"] < 0
            lam[:, k] .*= -1
        end
    end
    # lambda_3_3 is a near-null Cholesky diagonal (both sides about 1e-5) and
    # misses the comparator. The Gram matrix, which is the unstructured
    # covariance spatial_dep names, does meet it, including entry (3, 3).
    for j in 1:3, i in 1:3
        (i == 3 && j == 3) && continue
        _miss_spatial_check("dep", "lambda_$(i)_$(j)", lam[i, j], R["lambda_$(i)_$(j)"])
    end
    Lr = [R["lambda_$(i)_$(j)"] for i in 1:3, j in 1:3]
    Sj = lam * lam'
    Sr = Lr * Lr'
    for j in 1:3, i in j:3
        _miss_spatial_check("dep", "gram_$(i)_$(j)", Sj[i, j], Sr[i, j])
    end
end

@testset "miss_spatial wide traits spatial_indep vs gllvmTMB" begin
    # traits(t1, t2, t3) ~ 1 + spatial_indep(1 | coords) on one row per
    # site, mesh built on the stacked rows. R's estimates match the long
    # spatial_indep fixture on every stored quantity. tau_3 stays
    # unasserted for the same flat direction as the long pin.
    R = _miss_spatial_read_estimates(joinpath(_MISS_SPATIAL_FIXTURE, "r_estimates_indep_wide.csv"))
    Rlong = _miss_spatial_read_estimates(joinpath(_MISS_SPATIAL_FIXTURE, "r_estimates_indep.csv"))
    for key in ("loglik", "kappa", "sigma2", "sigma_eps", "beta_1", "beta_2", "beta_3",
                "tau_1", "tau_2", "tau_3")
        @test R[key] == Rlong[key]
    end
    nodes = readdlm(joinpath(_MISS_SPATIAL_FIXTURE, "nodes.csv"), ',', Float64)
    tris = readdlm(joinpath(_MISS_SPATIAL_FIXTURE, "tris.csv"), ',', Int)
    locs = readdlm(joinpath(_MISS_SPATIAL_FIXTURE, "locs.csv"), ',', Float64)
    Y = readdlm(joinpath(_MISS_SPATIAL_FIXTURE, "Y.csv"), ',', Float64)

    fit = spatial_indep(:(spatial_indep(0 + trait | coords)), Y, nodes, tris, locs)
    @test fit.converged
    pairs = [
        ("loglik", fit.loglik, R["loglik"]),
        ("kappa", fit.κ, R["kappa"]),
        ("sigma2", fit.σ2, R["sigma2"]),
        ("sigma_eps", sqrt(fit.σ2), R["sigma_eps"]),
        ("beta_1", fit.β[1], R["beta_1"]),
        ("beta_2", fit.β[2], R["beta_2"]),
        ("beta_3", fit.β[3], R["beta_3"]),
        ("tau_1", fit.τ[1], R["tau_1"]),
        ("tau_2", fit.τ[2], R["tau_2"]),
    ]
    for (name, julia, r) in pairs
        _miss_spatial_check("indep_wide", name, julia, r)
    end
end

@testset "miss_spatial Poisson spatial_dep vs gllvmTMB" begin
    # 4×4 lattice, p = 2, seed 7. nlminb convergence 0. Poisson has no
    # residual variance; R's report stores sigma_eps = 1 and Julia's
    # dispersion is NaN, so that slot is not compared.
    R = _miss_spatial_read_estimates(joinpath(_MISS_SPATIAL_FIXTURE, "r_estimates_dep_pois.csv"))
    @test R["convergence"] == 0
    nodes = readdlm(joinpath(_MISS_SPATIAL_FIXTURE, "nodes_pois.csv"), ',', Float64)
    tris = readdlm(joinpath(_MISS_SPATIAL_FIXTURE, "tris_pois.csv"), ',', Int)
    locs = readdlm(joinpath(_MISS_SPATIAL_FIXTURE, "locs_pois.csv"), ',', Float64)
    Y = readdlm(joinpath(_MISS_SPATIAL_FIXTURE, "Y_pois.csv"), ',', Float64)

    fit = spatial_dep(:(spatial_dep(0 + trait | coords)), Y, nodes, tris, locs;
                      family = Poisson())
    @test fit isa SPDELatentFit
    @test fit.family isa Poisson
    @test size(fit.Λ) == (2, 2)
    @test fit.converged
    @test isnan(fit.dispersion)

    pairs = [
        ("loglik", fit.loglik, R["loglik"]),
        ("kappa", fit.κ, R["kappa"]),
        ("beta_1", fit.β[1], R["beta_1"]),
        ("beta_2", fit.β[2], R["beta_2"]),
    ]
    for (name, julia, r) in pairs
        _miss_spatial_check("dep_pois", name, julia, r)
    end

    lam = fit.Λ ./ fit.τ
    for k in 1:size(lam, 2)
        if lam[k, k] * R["lambda_$(k)_$(k)"] < 0
            lam[:, k] .*= -1
        end
    end
    for j in 1:2, i in 1:2
        _miss_spatial_check("dep_pois", "lambda_$(i)_$(j)", lam[i, j], R["lambda_$(i)_$(j)"])
    end
    Lr = [R["lambda_$(i)_$(j)"] for i in 1:2, j in 1:2]
    Sj = lam * lam'
    Sr = Lr * Lr'
    for j in 1:2, i in j:2
        _miss_spatial_check("dep_pois", "gram_$(i)_$(j)", Sj[i, j], Sr[i, j])
    end
end

# Identified draw (generate_miss_spatial_ident.R): 6×6 lattice, p = 3, three
# smooth fields mixed by a full-rank lower-triangular loading, seed 20261207.
# The quantities left unasserted on the seed-1205 draw (indep τ₃, scalar κ
# and τ, dep λ₃₃) are interior here and are pinned.
function _miss_spatial_ident_data()
    rd(f, T) = readdlm(joinpath(_MISS_SPATIAL_FIXTURE, f), ',', T)
    return (Y = rd("Y_ident.csv", Float64), nodes = rd("nodes_ident.csv", Float64),
            tris = rd("tris_ident.csv", Int), locs = rd("locs_ident.csv", Float64))
end

@testset "miss_spatial identified spatial_indep vs gllvmTMB" begin
    R = _miss_spatial_read_estimates(joinpath(_MISS_SPATIAL_FIXTURE, "r_estimates_indep_ident.csv"))
    @test R["convergence"] == 0
    d = _miss_spatial_ident_data()
    fit = spatial_indep(:(spatial_indep(0 + trait | coords)), d.Y, d.nodes, d.tris, d.locs)
    @test fit.converged
    pairs = [
        ("loglik", fit.loglik, R["loglik"]),
        ("kappa", fit.κ, R["kappa"]),
        ("sigma2", fit.σ2, R["sigma2"]),
        ("sigma_eps", sqrt(fit.σ2), R["sigma_eps"]),
        ("beta_1", fit.β[1], R["beta_1"]),
        ("beta_2", fit.β[2], R["beta_2"]),
        ("beta_3", fit.β[3], R["beta_3"]),
        ("tau_1", fit.τ[1], R["tau_1"]),
        ("tau_2", fit.τ[2], R["tau_2"]),
        ("tau_3", fit.τ[3], R["tau_3"]),
    ]
    for (name, julia, r) in pairs
        _miss_spatial_check("indep_ident", name, julia, r)
    end
end

@testset "miss_spatial identified spatial_scalar vs gllvmTMB" begin
    R = _miss_spatial_read_estimates(joinpath(_MISS_SPATIAL_FIXTURE, "r_estimates_scalar_ident.csv"))
    @test R["convergence"] == 0
    d = _miss_spatial_ident_data()
    fit = spatial_scalar(:(spatial_scalar(0 + trait | coords)), d.Y, d.nodes, d.tris, d.locs)
    @test fit.converged
    @test all(==(fit.τ[1]), fit.τ)
    pairs = [
        ("loglik", fit.loglik, R["loglik"]),
        ("kappa", fit.κ, R["kappa"]),
        ("tau", fit.τ[1], R["tau_1"]),
        ("sigma2", fit.σ2, R["sigma2"]),
        ("sigma_eps", sqrt(fit.σ2), R["sigma_eps"]),
        ("beta_1", fit.β[1], R["beta_1"]),
        ("beta_2", fit.β[2], R["beta_2"]),
        ("beta_3", fit.β[3], R["beta_3"]),
    ]
    for (name, julia, r) in pairs
        _miss_spatial_check("scalar_ident", name, julia, r)
    end
end

@testset "miss_spatial identified spatial_dep vs gllvmTMB" begin
    R = _miss_spatial_read_estimates(joinpath(_MISS_SPATIAL_FIXTURE, "r_estimates_dep_ident.csv"))
    @test R["convergence"] == 0
    d = _miss_spatial_ident_data()
    fit = spatial_dep(:(spatial_dep(0 + trait | coords)), d.Y, d.nodes, d.tris, d.locs;
                      family = Normal())
    @test fit.converged
    pairs = [
        ("loglik", fit.loglik, R["loglik"]),
        ("kappa", fit.κ, R["kappa"]),
        ("sigma2", fit.dispersion, R["sigma2"]),
        ("sigma_eps", sqrt(fit.dispersion), R["sigma_eps"]),
        ("beta_1", fit.β[1], R["beta_1"]),
        ("beta_2", fit.β[2], R["beta_2"]),
        ("beta_3", fit.β[3], R["beta_3"]),
    ]
    for (name, julia, r) in pairs
        _miss_spatial_check("dep_ident", name, julia, r)
    end
    lam = fit.Λ ./ fit.τ
    for k in 1:size(lam, 2)
        if lam[k, k] * R["lambda_$(k)_$(k)"] < 0
            lam[:, k] .*= -1
        end
    end
    for j in 1:3, i in 1:3
        _miss_spatial_check("dep_ident", "lambda_$(i)_$(j)", lam[i, j], R["lambda_$(i)_$(j)"])
    end
    Lr = [R["lambda_$(i)_$(j)"] for i in 1:3, j in 1:3]
    Sj = lam * lam'
    Sr = Lr * Lr'
    for j in 1:3, i in j:3
        _miss_spatial_check("dep_ident", "gram_$(i)_$(j)", Sj[i, j], Sr[i, j])
    end
end
