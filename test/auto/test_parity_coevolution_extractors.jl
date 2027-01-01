using GLLVModels, Test, LinearAlgebra, Random

# Numeric twins for the 16 Dec scorecard rows that were NOT_RUN because they
# need a coevolution / two-kernel fit (refs #1649):
#   ext_extract_Gamma, ext_extract_coevolution_modules, ext_predict_cross_covariance.
#
# gllvmTMB P1 orientation (extract_Sigma part = "shared", then slice):
#   Γ = Λ[row_traits, :] * Λ[col_traits, :]' = Sigma[row_traits, col_traits],
#   R = Sigma_row^{-1/2} Γ Sigma_col^{-1/2},
#   pair covariance = K[row_level, col_level] * Γ[row_trait, col_trait],
#   which stacks, species outer and traits inner, as kron(K_sub, Γ).
# The GaussianSourcesFit methods are that trait-level estimand. The GllvmFit
# methods are the species-level phylo-loading block of the Hadamard cross-kernel
# fit; both are exercised below. Singular-vector signs are unidentified, so
# checks use singular values, orthonormality, and reconstruction.

const _TOL = sqrt(eps(Float64))

function _ridge(K::AbstractMatrix)
    return Symmetric(Matrix{Float64}(K) + 1e-8I)
end

function _cross_K(; n_H::Int, n_P::Int, rho::Float64 = 0.45)
    A_H = [exp(-0.35 * abs(i - j)) for i in 1:n_H, j in 1:n_H]
    A_P = [exp(-0.30 * abs(i - j)) for i in 1:n_P, j in 1:n_P]
    W = [exp(-abs(i - j) / 2) for i in 1:n_H, j in 1:n_P]
    return _ridge(make_cross_kernel(A_H, A_P, W; rho = rho))
end

function _sources_from_loadings(Λ::AbstractMatrix, K::AbstractMatrix; name::Symbol = :cross)
    p, d = size(Λ)
    n = size(K, 1)
    Sigma = Matrix{Float64}(Λ * transpose(Λ))
    src = d == p ? SourceCovariance(K; groups = 1:n, name = name, mode = :dep) :
                   SourceCovariance(K; groups = 1:n, name = name, mode = :latent, rank = d)
    return GaussianSourcesFit(
        zeros(p), 1.0, Matrix{Float64}[Sigma], [src], Float64[],
        -1.0, true, 0.0, 1.0, true,
        1, :oracle, p * n, false,
        zeros(p * n, p), (p, n),
        Union{String,Symbol}[Symbol("t$i") for i in 1:p])
end

function _rel_pow(A::AbstractMatrix, power::Int; tol::Real = _TOL)
    As = Symmetric((A .+ transpose(A)) ./ 2)
    eg = eigen(As)
    sc = max(maximum(abs, eg.values), 1.0)
    vals = similar(eg.values)
    for (i, v) in pairs(eg.values)
        vals[i] = v > tol * sc ? (power == -1 ? inv(sqrt(max(v, 0.0))) : sqrt(max(v, 0.0))) : 0.0
    end
    return eg.vectors * Diagonal(vals) * transpose(eg.vectors)
end

function _pair_matrix(out, row_levels, col_levels, row_ids, col_ids)
    nrl, ncl = length(row_levels), length(col_levels)
    nrt, nct = length(row_ids), length(col_ids)
    M = fill(NaN, nrl * nrt, ncl * nct)
    seen = falses(size(M))
    rpos = Dict(row_levels[i] => i for i in eachindex(row_levels))
    cpos = Dict(col_levels[i] => i for i in eachindex(col_levels))
    apos = Dict(row_ids[i] => i for i in eachindex(row_ids))
    bpos = Dict(col_ids[i] => i for i in eachindex(col_ids))
    for i in eachindex(out.covariance)
        ii = (rpos[out.row_level[i]] - 1) * nrt + apos[out.row_trait[i]]
        jj = (cpos[out.col_level[i]] - 1) * nct + bpos[out.col_trait[i]]
        seen[ii, jj] && error("duplicate pair in predict_cross_covariance")
        seen[ii, jj] = true
        M[ii, jj] = out.covariance[i]
    end
    all(seen) || error("predict_cross_covariance omitted a pair")
    return M
end

function _sorted_pairs(row_levels, col_levels, row_ids, col_ids, K, Γ)
    rows = NTuple{7,Float64}[]
    # R expand.grid varies the first argument fastest. The numeric pairs, not
    # the Julia nesting, are what that order must contain.
    for ct_i in eachindex(col_ids), rt_i in eachindex(row_ids),
        cl in col_levels, rl in row_levels
        kv = Float64(K[rl, cl])
        gs = Float64(Γ[rt_i, ct_i])
        push!(rows, (Float64(rl), Float64(cl), Float64(row_ids[rt_i]),
                     Float64(col_ids[ct_i]), kv, gs, kv * gs))
    end
    return sort!(rows)
end

function _sorted_out(out)
    rows = NTuple{7,Float64}[]
    for i in eachindex(out.covariance)
        push!(rows, (Float64(out.row_level[i]), Float64(out.col_level[i]),
                     Float64(out.row_trait[i]), Float64(out.col_trait[i]),
                     out.kernel_value[i], out.gamma_shape[i], out.covariance[i]))
    end
    return sort!(rows)
end

function _check_sources_modules(fit, Sigma, row_traits, col_traits; level = :cross)
    mo = extract_coevolution_modules(fit; level = level, row_traits = row_traits,
                                     col_traits = col_traits)
    ri = collect(Int, row_traits)
    ci = collect(Int, col_traits)
    Γ = extract_Gamma(fit; level = level, row_traits = ri, col_traits = ci)
    Srr, Scc = Sigma[ri, ri], Sigma[ci, ci]
    R_oracle = _rel_pow(Srr, -1) * Γ * _rel_pow(Scc, -1)
    @test mo.R ≈ R_oracle atol = 1e-10
    sv = mo.modules.singular_value
    @test sv ≈ svdvals(mo.R) atol = 1e-10
    @test issorted(sv; rev = true)
    @test all(sv .>= -1e-12)
    @test mo.modules.squared_share ≈ sv .^ 2 ./ sum(abs2, sv) atol = 1e-10
    @test sum(mo.modules.squared_share) ≈ 1 atol = 1e-10
    nr, nc, k = length(ri), length(ci), length(sv)
    U = reshape(mo.row_axes.loading, nr, k)
    V = reshape(mo.col_axes.loading, nc, k)
    @test U' * U ≈ Matrix(I, k, k) atol = 1e-8
    @test V' * V ≈ Matrix(I, k, k) atol = 1e-8
    @test U * Diagonal(sv) * transpose(V) ≈ mo.R atol = 1e-8
    @test _rel_pow(Srr, 1) * mo.R * _rel_pow(Scc, 1) ≈ Γ atol = 1e-8
    @test mo.modules.module == ["module_$i" for i in 1:k]
    @test mo.modules.component == fill(string(level), k)
    @test mo.row_axes.side == fill("row", nr * k)
    @test mo.col_axes.side == fill("column", nc * k)
    @test mo.row_axes.trait == repeat(ri, k)
    @test mo.col_axes.trait == repeat(ci, k)
    mo1 = extract_coevolution_modules(fit; level = level, row_traits = ri,
                                      col_traits = ci, n_modules = 1)
    @test mo1.R ≈ mo.R atol = 1e-12
    @test mo1.modules.singular_value ≈ sv[1:1] atol = 1e-12
    @test mo1.modules.squared_share ≈ (sv[1:1] .^ 2) ./ sum(abs2, sv) atol = 1e-10
    @test length(mo1.row_axes.loading) == nr
    return mo
end

function _ambiguous_methods(f)
    ms = collect(methods(f))
    return [(ms[i], ms[j]) for i in eachindex(ms) for j in (i + 1):lastindex(ms)
            if Base.isambiguous(ms[i], ms[j])]
end

@testset "parity coevolution extractors (refs #1649)" begin
    @testset "method ambiguities" begin
        for f in (extract_Gamma, extract_coevolution_modules, predict_cross_covariance)
            @test isempty(_ambiguous_methods(f))
        end
        touched = (:extract_Gamma, :extract_coevolution_modules, :predict_cross_covariance)
        ambs = redirect_stdout(devnull) do
            detect_ambiguities(GLLVModels)
        end
        relevant = filter(ambs) do (m1, m2)
            m1.name in touched || m2.name in touched
        end
        @test isempty(relevant)
    end

    @testset "ext_extract_Gamma trait orientation" begin
        # 3 host traits × 2 partner traits, so a transposed block changes shape.
        Λ = [1.00 0.15;
             0.20 0.90;
             -0.35 0.55;
             0.70 -0.25;
             0.10 0.80]
        host, partner = 1:3, 4:5
        ΛA, ΛB = Λ[host, :], Λ[partner, :]
        Γ_true = ΛA * transpose(ΛB)
        @test size(Γ_true) == (3, 2)
        @test maximum(abs, Γ_true) > 0.2
        Sigma = Λ * transpose(Λ)
        K = _cross_K(n_H = 3, n_P = 2)
        @test isposdef(K)
        names = ["h1", "h2", "h3", "p1", "p2"]
        fit = _sources_from_loadings(Λ, K)

        Γ = extract_Gamma(fit; level = :cross, row_traits = host, col_traits = partner)
        @test size(Γ) == (3, 2)
        @test Γ ≈ Γ_true atol = 1e-12
        @test Γ ≈ Sigma[collect(host), collect(partner)] atol = 1e-12
        @test all(isfinite, Γ)
        # full shared covariance stays symmetric and agrees with both off-diagonal blocks
        @test Sigma ≈ transpose(Sigma) atol = 1e-12
        @test extract_Gamma(fit; level = :cross, row_traits = partner, col_traits = host) ≈
              transpose(Γ) atol = 1e-12
        # a square asymmetric block is not its own transpose
        Γ22 = extract_Gamma(fit; level = :cross, row_traits = [1, 2], col_traits = [3, 4])
        @test size(Γ22) == (2, 2)
        @test maximum(abs, Γ22 - transpose(Γ22)) > 0.1

        perm_r, perm_c = [3, 1, 2], [2, 1]
        Γp = extract_Gamma(fit; level = :cross, row_traits = host[perm_r],
                           col_traits = partner[perm_c])
        @test Γp ≈ Γ_true[perm_r, perm_c] atol = 1e-12
        # lineage-mixing order is the order asked for, not host-then-partner
        mixed = extract_Gamma(fit; level = :cross, row_traits = [4, 1], col_traits = [5, 2, 3])
        @test mixed ≈ Sigma[[4, 1], [5, 2, 3]] atol = 1e-12
        @test extract_Gamma(fit; level = :cross, row_traits = ["p1", "h1"],
                            col_traits = ["p2", "h2", "h3"], trait_names = names) ≈ mixed atol = 1e-12
        @test extract_Gamma(fit; level = "cross", row_traits = [1, 2, 3],
                            col_traits = [4, 5]) ≈ Γ atol = 1e-12

        @test_throws ArgumentError extract_Gamma(fit; level = :cross, row_traits = host,
                                                 col_traits = partner, scale = :effect)
        @test_throws ArgumentError extract_Gamma(fit; level = :other, row_traits = [1],
                                                 col_traits = [4])
        @test_throws ArgumentError extract_Gamma(fit; level = :cross, row_traits = [1, 1],
                                                 col_traits = partner)
        @test_throws ArgumentError extract_Gamma(fit; level = :cross, row_traits = [0],
                                                 col_traits = partner)
        @test_throws ArgumentError extract_Gamma(fit; level = :cross, row_traits = names[1:2],
                                                 col_traits = names[4:5])
    end

    @testset "ext_extract_coevolution_modules rank cases" begin
        K4 = _cross_K(n_H = 2, n_P = 2)
        # rank 2 with two traits a side: each block of ΛΛᵀ has full rank 2, so the whitened
        # cross block is orthogonal and both singular values are exactly 1 (shares 1/2 each)
        Λ2 = [1.0 0.15; 0.2 0.9; 0.7 -0.25; 0.1 0.8]
        fit2 = _sources_from_loadings(Λ2, K4)
        Sigma2 = Λ2 * transpose(Λ2)
        mo2 = _check_sources_modules(fit2, Sigma2, 1:2, 3:4)
        @test mo2.modules.singular_value ≈ [1, 1] atol = 1e-8
        @test mo2.modules.squared_share ≈ [0.5, 0.5] atol = 1e-8

        # rank 1: one structural singular value, a numerical zero beside it
        Λ1 = reshape([1.0, 0.5, -0.4, 0.8], 4, 1)
        fit1 = _sources_from_loadings(Λ1, K4)
        Sigma1 = Λ1 * transpose(Λ1)
        mo1 = _check_sources_modules(fit1, Sigma1, 1:2, 3:4)
        @test mo1.modules.singular_value[1] ≈ 1 atol = 1e-8
        @test mo1.modules.singular_value[2] ≈ 0 atol = 1e-8
        @test mo1.modules.squared_share[1] ≈ 1 atol = 1e-8

        # full rank (mode :dep): within-lineage blocks are positive definite
        Λf = [1.2 0.1 0.0 0.2;
              0.2 1.0 0.3 -0.1;
              0.5 -0.4 0.9 0.2;
              -0.2 0.3 0.1 1.1]
        fitf = _sources_from_loadings(Λf, K4)
        @test only(fitf.sources).mode === :dep
        mof = _check_sources_modules(fitf, Λf * transpose(Λf), 1:2, 3:4)
        @test mof.modules.squared_share[1] > mof.modules.squared_share[2] > 1e-2   # two unequal modules

        # small-p: one trait on each side, a single module
        Λs = reshape([0.8, -0.5], :, 1)
        K2 = _cross_K(n_H = 2, n_P = 2)
        fits = _sources_from_loadings(Λs, K2)
        mos = _check_sources_modules(fits, Λs * transpose(Λs), 1:1, 2:2)
        @test size(mos.R) == (1, 1)
        @test length(mos.modules.singular_value) == 1
        @test abs(only(mos.row_axes.loading)) ≈ 1 atol = 1e-8
        @test abs(only(mos.col_axes.loading)) ≈ 1 atol = 1e-8
        @test only(mos.modules.singular_value) ≈ 1 atol = 1e-8

        # rank 3 with two traits per side: the two trait planes share one line in the
        # three-axis latent space, so the first singular value is 1 and the second is the
        # cosine of the angle between the planes. The shares are then clearly ordered.
        Λ3 = [1.0 0.15 0.0; 0.2 0.9 0.0; 0.7 -0.25 0.6; 0.1 0.8 0.3]
        fit3 = _sources_from_loadings(Λ3, K4)
        mo3 = _check_sources_modules(fit3, Λ3 * transpose(Λ3), 1:2, 3:4)
        normal_r = cross(Λ3[1, :], Λ3[2, :])
        normal_c = cross(Λ3[3, :], Λ3[4, :])
        cosine = abs(dot(normal_r, normal_c)) / (norm(normal_r) * norm(normal_c))
        @test 0.6 < cosine < 0.8
        @test mo3.modules.singular_value ≈ [1, cosine] atol = 1e-8
        @test mo3.modules.squared_share ≈ [1, cosine^2] ./ (1 + cosine^2) atol = 1e-8
        @test mo3.modules.squared_share[1] > mo3.modules.squared_share[2]

        # indefinite within-lineage block
        bad = Matrix{Float64}(I, 4, 4)
        bad[1, 2] = bad[2, 1] = 2.0
        fit_bad = _sources_from_loadings([1.0 0.0; 0.0 1.0; 0.2 0.3; -0.1 0.4], K4)
        fit_bad.trait_covariances[1] .= bad
        @test_throws ArgumentError extract_coevolution_modules(fit_bad; level = :cross,
                                                              row_traits = 1:2, col_traits = 3:4)
        @test_throws ArgumentError extract_coevolution_modules(fit2; level = :cross,
                                                              row_traits = 1:2, col_traits = 3:4,
                                                              n_modules = 0)
        @test_throws ArgumentError extract_coevolution_modules(fit2; level = :cross,
                                                              row_traits = 1:2, col_traits = 3:4,
                                                              tol = 0.0)

        # positional covariance method, same algebra, absolute eigenvalue floor
        Σm = Λ2 * transpose(Λ2)
        outm = extract_coevolution_modules(Σm; row_traits = [1, 2], col_traits = [3, 4])
        Γm = Σm[1:2, 3:4]
        @test outm.R ≈ _rel_pow(Σm[1:2, 1:2], -1) * Γm * _rel_pow(Σm[3:4, 3:4], -1) atol = 1e-8
        @test outm.modules.singular_value ≈ svdvals(outm.R) atol = 1e-8
        Um = reshape(outm.row_axes.loading, 2, length(outm.modules.singular_value))
        Vm = reshape(outm.col_axes.loading, 2, length(outm.modules.singular_value))
        @test Um' * Um ≈ I atol = 1e-8
        @test Vm' * Vm ≈ I atol = 1e-8
        @test Um * Diagonal(outm.modules.singular_value) * Vm' ≈ outm.R atol = 1e-8
        @test issorted(outm.modules.singular_value; rev = true)
    end

    @testset "ext_predict_cross_covariance kron and errors" begin
        Λ = [1.00 0.15;
             0.20 0.90;
             -0.35 0.55;
             0.70 -0.25;
             0.10 0.80]
        host, partner = [1, 2, 3], [4, 5]
        Ksym = _cross_K(n_H = 3, n_P = 2)
        fit = _sources_from_loadings(Λ, Ksym)
        Γ = extract_Gamma(fit; level = :cross, row_traits = host, col_traits = partner)
        # non-symmetric kernel: K[i, j] and K[j, i] disagree, so a transpose fails
        K = [1.0 0.20 0.00 0.15 -0.10;
             0.55 1.0 0.25 0.40 0.05;
             0.10 -0.30 1.0 0.20 0.35;
             0.70 0.15 -0.25 1.0 0.45;
             -0.20 0.60 0.10 0.30 1.0]
        row_levels, col_levels = [1, 3, 2], [5, 4]
        out = predict_cross_covariance(fit, K; level = :cross, row_levels = row_levels,
                                       col_levels = col_levels, row_traits = host,
                                       col_traits = partner)
        @test length(out.covariance) == length(row_levels) * length(col_levels) *
                                        length(host) * length(partner)
        @test size(_pair_matrix(out, row_levels, col_levels, host, partner)) ==
              (length(row_levels) * length(host), length(col_levels) * length(partner))
        @test _pair_matrix(out, row_levels, col_levels, host, partner) ≈
              kron(K[row_levels, col_levels], Γ) atol = 1e-12
        @test _sorted_out(out) == _sorted_pairs(row_levels, col_levels, host, partner, K, Γ)
        # documented nesting: col_traits fastest, row_levels slowest
        idx = 0
        for rl in row_levels, cl in col_levels, (ti, rt) in enumerate(host), (tj, ct) in enumerate(partner)
            idx += 1
            @test out.row_level[idx] == rl
            @test out.col_level[idx] == cl
            @test out.row_trait[idx] == rt
            @test out.col_trait[idx] == ct
            @test out.kernel_value[idx] == K[rl, cl]
            @test out.gamma_shape[idx] == Γ[ti, tj]
            @test out.covariance[idx] == K[rl, cl] * Γ[ti, tj]
        end
        # trait permutation reorders Γ and the kron product together
        pr, pc = [3, 1, 2], [2, 1]
        outp = predict_cross_covariance(fit, K; level = :cross, row_levels = row_levels,
                                        col_levels = col_levels, row_traits = host[pr],
                                        col_traits = partner[pc])
        Γp = Γ[pr, pc]
        @test _pair_matrix(outp, row_levels, col_levels, host[pr], partner[pc]) ≈
              kron(K[row_levels, col_levels], Γp) atol = 1e-12
        # linearity in the kernel, shape block held fixed
        out2 = predict_cross_covariance(fit, 2.5 .* K; level = :cross, row_levels = row_levels,
                                        col_levels = col_levels, row_traits = host,
                                        col_traits = partner)
        @test out2.gamma_shape == out.gamma_shape
        @test out2.kernel_value ≈ 2.5 .* out.kernel_value atol = 1e-12
        @test out2.covariance ≈ 2.5 .* out.covariance atol = 1e-12
        # names resolve to the same positional pairs
        names = ["h1", "h2", "h3", "p1", "p2"]
        outn = predict_cross_covariance(fit, K; level = :cross, row_levels = row_levels,
                                        col_levels = col_levels,
                                        row_traits = names[host], col_traits = names[partner],
                                        trait_names = names)
        @test outn.covariance == out.covariance
        @test outn.row_trait == out.row_trait

        @test_throws ArgumentError predict_cross_covariance(fit, K; row_levels = row_levels,
                                                           col_levels = col_levels,
                                                           row_traits = host, col_traits = partner)
        @test_throws ArgumentError predict_cross_covariance(fit, K; level = :missing,
                                                           row_levels = row_levels,
                                                           col_levels = col_levels,
                                                           row_traits = host, col_traits = partner)
        @test_throws ArgumentError predict_cross_covariance(fit, K; level = :cross,
                                                           row_levels = Int[],
                                                           col_levels = col_levels,
                                                           row_traits = host, col_traits = partner)
        @test_throws ArgumentError predict_cross_covariance(fit, K; level = :cross,
                                                           row_levels = [0],
                                                           col_levels = col_levels,
                                                           row_traits = host, col_traits = partner)
        @test_throws ArgumentError predict_cross_covariance(fit, K; level = :cross,
                                                           row_levels = [size(K, 1) + 1],
                                                           col_levels = col_levels,
                                                           row_traits = host, col_traits = partner)
        @test_throws ArgumentError predict_cross_covariance(fit, K; level = :cross,
                                                           row_levels = [true],
                                                           col_levels = col_levels,
                                                           row_traits = host, col_traits = partner)
        @test_throws ArgumentError predict_cross_covariance(fit, K; level = :cross,
                                                           row_levels = row_levels,
                                                           col_levels = col_levels,
                                                           row_traits = [1, 1], col_traits = partner)
    end

    @testset "GllvmFit phylo-loading block" begin
        n_H, n_P = 3, 2
        p = n_H + n_P
        Λ_phy = [1.00 0.20;
                 0.40 0.90;
                 -0.30 0.50;
                 0.70 -0.25;
                 0.15 0.80]
        model = GllvmModel(p, 1, 0, false, 2, false)
        pars = (σ_eps = 1.0, Λ = zeros(p, 1), β = nothing, Λ_W = nothing,
                σ²_B = nothing, σ²_W = nothing, Λ_phy = Λ_phy, σ_phy = nothing,
                θ_packed = Float64[])
        fit = GllvmFit(model, pars, -1.0, 1, true, nothing, 0.0)
        host, partner = 1:n_H, (n_H + 1):p
        Γ = extract_Gamma(fit; row_traits = host, col_traits = partner)
        @test size(Γ) == (n_H, n_P)
        @test Γ ≈ Λ_phy[host, :] * transpose(Λ_phy[partner, :]) atol = 1e-12
        @test Γ ≈ (Λ_phy * transpose(Λ_phy))[collect(host), collect(partner)] atol = 1e-12
        @test extract_Gamma(fit; row_traits = partner, col_traits = host) ≈ transpose(Γ) atol = 1e-12
        Q = [0.6 -0.8; 0.8 0.6]   # orthogonal
        fit_q = GllvmFit(model, merge(pars, (Λ_phy = Λ_phy * Q,)), -1.0, 1, true, nothing, 0.0)
        @test extract_Gamma(fit_q; row_traits = host, col_traits = partner) ≈ Γ atol = 1e-12

        K = [1.0 0.2 0.0 0.4 -0.1;
             0.3 1.0 0.2 0.1 0.5;
             -0.2 0.4 1.0 0.3 0.2;
             0.6 -0.3 0.1 1.0 0.4;
             0.2 0.5 -0.4 0.3 1.0]
        row_levels, col_levels = [1, 3], [5, 4]
        out = predict_cross_covariance(fit, K; row_levels = row_levels, col_levels = col_levels,
                                       row_traits = collect(host), col_traits = collect(partner))
        @test _pair_matrix(out, row_levels, col_levels, collect(host), collect(partner)) ≈
              kron(K[row_levels, col_levels], Γ) atol = 1e-12
        out_s = predict_cross_covariance(fit, -1.5 .* K; row_levels = row_levels,
                                         col_levels = col_levels,
                                         row_traits = collect(host), col_traits = collect(partner))
        @test out_s.gamma_shape == out.gamma_shape
        @test out_s.covariance ≈ -1.5 .* out.covariance atol = 1e-12
        @test_throws ArgumentError predict_cross_covariance(fit, K; row_levels = [0],
                                                           col_levels = col_levels,
                                                           row_traits = collect(host),
                                                           col_traits = collect(partner))
        @test_throws ArgumentError extract_Gamma(fit; row_traits = 0:n_H, col_traits = partner)
    end

    @testset "fitted kernel-tier and Kronecker routes" begin
        Random.seed!(20261216)
        # complete kernel_latent route (GaussianSourcesFit)
        Λ = [0.9 0.1; 0.2 0.8; -0.4 0.5; 0.6 -0.3]
        K = _cross_K(n_H = 4, n_P = 4, rho = 0.55)
        p, n = size(Λ, 1), size(K, 1)
        σ = 0.35
        Σy = kron(Matrix(K), Λ * transpose(Λ)) + σ^2 * I
        Y = reshape(cholesky(Symmetric(Σy)).L * randn(p * n), p, n)
        fit = fit_kernel_latent_gllvm(Y, K, 1:n, 2; name = :cross, g_tol = 1e-6, iterations = 400)
        @test fit.converged
        S = fit.trait_covariances[1]
        host, partner = 1:2, 3:4
        Γ = extract_Gamma(fit; level = :cross, row_traits = host, col_traits = partner)
        @test size(Γ) == (2, 2)
        @test all(isfinite, Γ)
        @test Γ ≈ S[collect(host), collect(partner)] atol = 1e-12
        eg = eigen(Symmetric(S))
        keep = eg.values .> 1e-8
        Λf = eg.vectors[:, keep] * Diagonal(sqrt.(eg.values[keep]))
        @test Λf * transpose(Λf) ≈ S atol = 1e-7
        @test Γ ≈ Λf[collect(host), :] * transpose(Λf[collect(partner), :]) atol = 1e-7
        @test extract_Gamma(fit; level = :cross, row_traits = partner, col_traits = host) ≈
              transpose(Γ) atol = 1e-12
        _check_sources_modules(fit, S, host, partner)
        row_levels, col_levels = [1, 4, 2], [8, 5, 6]
        out = predict_cross_covariance(fit, Matrix(K); level = :cross,
                                       row_levels = row_levels, col_levels = col_levels,
                                       row_traits = host, col_traits = partner)
        @test _pair_matrix(out, row_levels, col_levels, collect(host), collect(partner)) ≈
              kron(Matrix(K)[row_levels, col_levels], Γ) atol = 1e-10
        @test all(isfinite, out.covariance)

        # rank-1, full-rank, and small-p fits
        function _fit_rank(d, p, n_H, n_P, seed)
            Random.seed!(seed)
            Ks = _cross_K(n_H = n_H, n_P = n_P)
            Λs = 0.7 .* randn(p, d)
            Σs = kron(Matrix(Ks), Λs * transpose(Λs)) + 0.25^2 * I
            Ys = reshape(cholesky(Symmetric(Σs)).L * randn(p * size(Ks, 1)), p, size(Ks, 1))
            fs = fit_kernel_latent_gllvm(Ys, Ks, 1:size(Ks, 1), d; name = :cross,
                                         g_tol = 1e-5, iterations = 300)
            return fs, Ks
        end
        fit_r1, _ = _fit_rank(1, 4, 3, 3, 11)
        @test fit_r1.converged
        Sr1 = fit_r1.trait_covariances[1]
        @test rank(Sr1; atol = 1e-6) == 1
        _check_sources_modules(fit_r1, Sr1, 1:2, 3:4)

        # Planted full-rank loadings and more sites, so the :dep trait variances
        # stay away from the relative eigen floor (a 4-site draw can zero a row).
        Random.seed!(12)
        Kfull = _cross_K(n_H = 8, n_P = 8)
        Λfull0 = [1.1 0.15 -0.2; 0.2 0.95 0.1; -0.15 0.25 1.05]
        pfull = size(Λfull0, 1)
        Σfull_y = kron(Matrix(Kfull), Λfull0 * transpose(Λfull0)) + 0.2^2 * I
        Yfull = reshape(cholesky(Symmetric(Σfull_y)).L * randn(pfull * size(Kfull, 1)),
                        pfull, size(Kfull, 1))
        fit_full = fit_kernel_latent_gllvm(Yfull, Kfull, 1:size(Kfull, 1), pfull;
                                           name = :cross, g_tol = 1e-5, iterations = 500)
        @test fit_full.converged
        @test only(fit_full.sources).mode === :dep
        Sfull = fit_full.trait_covariances[1]
        @test rank(Sfull; atol = 1e-8) == pfull
        @test all(diag(Sfull) .> 1e-3)
        Γfull = extract_Gamma(fit_full; level = :cross, row_traits = [1], col_traits = [2, 3])
        @test size(Γfull) == (1, 2)
        @test Γfull ≈ Sfull[[1], [2, 3]] atol = 1e-12
        _check_sources_modules(fit_full, Sfull, [1], [2, 3])

        # One host trait and one partner trait, with a planted loading large
        # enough that the fitted 1×1 blocks stay above the relative eigen floor.
        Random.seed!(13)
        Ksmall = _cross_K(n_H = 6, n_P = 6)
        Λsmall0 = reshape([1.2, -0.8], 2, 1)
        Σsmall_y = kron(Matrix(Ksmall), Λsmall0 * transpose(Λsmall0)) + 0.2^2 * I
        Ysmall = reshape(cholesky(Symmetric(Σsmall_y)).L * randn(2 * size(Ksmall, 1)),
                         2, size(Ksmall, 1))
        fit_small = fit_kernel_latent_gllvm(Ysmall, Ksmall, 1:size(Ksmall, 1), 1;
                                            name = :cross, g_tol = 1e-5, iterations = 400)
        @test fit_small.converged
        Ssmall = fit_small.trait_covariances[1]
        @test all(diag(Ssmall) .> 1e-3)
        Γsmall = extract_Gamma(fit_small; level = :cross, row_traits = [1], col_traits = [2])
        @test size(Γsmall) == (1, 1)
        mo_small = _check_sources_modules(fit_small, Ssmall, [1], [2])
        @test size(mo_small.R) == (1, 1)
        out_small = predict_cross_covariance(fit_small, Matrix(Ksmall); level = :cross,
                                             row_levels = [1, 2], col_levels = [3, 4],
                                             row_traits = [1], col_traits = [2])
        @test length(out_small.covariance) == 4
        @test _pair_matrix(out_small, [1, 2], [3, 4], [1], [2]) ≈
              kron(Matrix(Ksmall)[[1, 2], [3, 4]], Γsmall) atol = 1e-10

        # complete Kronecker fit: Γ = Λ_H Λ_P' on the returned loadings
        Random.seed!(21)
        T_H, T_P, d = 2, 2, 2
        KK = _cross_K(n_H = 6, n_P = 6, rho = 0.6)
        Λk = [1.0 0.0; 0.45 0.85; 0.7 0.25; -0.3 0.9]
        σk = 0.3
        Σ_T = Λk * transpose(Λk) + σk^2 * I
        Yk = cholesky(Symmetric(Σ_T)).L * randn(T_H + T_P, size(KK, 1)) * cholesky(KK).U
        res = fit_coevolution_gaussian(Yk, KK; d = d, g_tol = 1e-6, iterations = 400)
        @test res.converged
        @test all(isfinite, res.Λ)
        Γk = res.Λ[1:T_H, :] * transpose(res.Λ[(T_H + 1):end, :])
        @test Γk ≈ (res.Λ * transpose(res.Λ))[1:T_H, (T_H + 1):end] atol = 1e-12
        # residual variance sits on the trait diagonal, so it does not enter Γ
        @test (res.Λ * transpose(res.Λ) + res.σ^2 * I)[1:T_H, (T_H + 1):end] ≈ Γk atol = 1e-12
        wrapped = _sources_from_loadings(res.Λ, KK)
        @test extract_Gamma(wrapped; level = :cross, row_traits = 1:T_H,
                            col_traits = (T_H + 1):(T_H + T_P)) ≈ Γk atol = 1e-12
        _check_sources_modules(wrapped, res.Λ * transpose(res.Λ), 1:T_H, (T_H + 1):(T_H + T_P))
        outk = predict_cross_covariance(wrapped, Matrix(KK); level = :cross,
                                        row_levels = 1:2, col_levels = 7:8,
                                        row_traits = 1:T_H,
                                        col_traits = (T_H + 1):(T_H + T_P))
        @test _pair_matrix(outk, 1:2, 7:8, collect(1:T_H), collect((T_H + 1):(T_H + T_P))) ≈
              kron(Matrix(KK)[1:2, 7:8], Γk) atol = 1e-10

        # block-NA route: same identity on the fitted Λ, then the public extractors
        Random.seed!(22)
        n_H, n_P = 6, 6
        KB = _cross_K(n_H = n_H, n_P = n_P, rho = 0.7)
        Yb = cholesky(Symmetric(Σ_T)).L * randn(T_H + T_P, n_H + n_P) * cholesky(KB).U
        resb = fit_coevolution_blockna(Yb[1:T_H, 1:n_H], Yb[(T_H + 1):end, (n_H + 1):end],
                                       KB[1:n_H, 1:n_H], KB[(n_H + 1):end, (n_H + 1):end],
                                       KB[1:n_H, (n_H + 1):end]; d = d, g_tol = 1e-6,
                                       iterations = 400)
        @test resb.converged
        @test all(isfinite, resb.Λ)
        Γb = resb.Λ[1:T_H, :] * transpose(resb.Λ[(T_H + 1):end, :])
        @test Γb ≈ (resb.Λ * transpose(resb.Λ))[1:T_H, (T_H + 1):end] atol = 1e-12
        outb = extract_coevolution_modules(resb.Λ * transpose(resb.Λ);
                                          row_traits = [1, 2], col_traits = [3, 4])
        @test outb.modules.singular_value ≈ svdvals(outb.R) atol = 1e-8
        @test issorted(outb.modules.singular_value; rev = true)
        Ub = reshape(outb.row_axes.loading, 2, length(outb.modules.singular_value))
        Vb = reshape(outb.col_axes.loading, 2, length(outb.modules.singular_value))
        @test Ub * Diagonal(outb.modules.singular_value) * Vb' ≈ outb.R atol = 1e-8
        @test _rel_pow(resb.Λ[1:2, :] * transpose(resb.Λ[1:2, :]), 1) * outb.R *
              _rel_pow(resb.Λ[3:4, :] * transpose(resb.Λ[3:4, :]), 1) ≈ Γb atol = 1e-7

        # Hadamard cross-kernel fit: extract_Gamma reads Λ_phy, predict reads that block
        Random.seed!(23)
        p_H, p_P, n_site = 3, 2, 24
        pp = p_H + p_P
        Kphy = _cross_K(n_H = p_H, n_P = p_P, rho = 0.5)
        Λ_phy = 0.6 .* randn(pp, 1)
        Λ_unit = 0.4 .* randn(pp, 1)
        shift = Λ_phy[:, 1] .* (cholesky(Kphy).L * randn(pp))
        Yh = Λ_unit * randn(1, n_site) .+ shift .+ 0.25 .* randn(pp, n_site)
        fith = fit_gaussian_gllvm(Yh; K = 1, K_phy = 1, has_phy_unique = false,
                                  Σ_phy = Kphy, g_tol = 1e-5, iterations = 250)
        @test fith.pars.Λ_phy !== nothing && all(isfinite, fith.pars.Λ_phy)
        Γh = extract_Gamma(fith; row_traits = 1:p_H, col_traits = (p_H + 1):pp)
        @test size(Γh) == (p_H, p_P)
        @test Γh ≈ fith.pars.Λ_phy[1:p_H, :] * transpose(fith.pars.Λ_phy[(p_H + 1):pp, :]) atol = 1e-10
        Kh = Matrix(Kphy)
        outh = predict_cross_covariance(fith, Kh; row_levels = [1, 2], col_levels = [4, 5],
                                        row_traits = collect(1:p_H),
                                        col_traits = collect((p_H + 1):pp))
        @test _pair_matrix(outh, [1, 2], [4, 5], collect(1:p_H), collect((p_H + 1):pp)) ≈
              kron(Kh[[1, 2], [4, 5]], Γh) atol = 1e-10
        @test all(isfinite, outh.covariance)
    end
end
