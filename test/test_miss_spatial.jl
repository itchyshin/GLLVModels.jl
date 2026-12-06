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
