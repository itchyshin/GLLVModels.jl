# Arc G7: Deep R–Julia API & numeric parity audit for `pedigree_to_A`,
# `pedigree_to_Ainv_sparse`, and `ridge_path` (scorecard rows `miss_pedigree`
# and `miss_ridge_path`).

using Test
using GLLVModels
using LinearAlgebra
using SparseArrays
using Random
using ForwardDiff

const _G7_INV_TOL = 1e-12

@testset "Arc G7 pedigree parity: Meuwissen-Luo / Henderson identities" begin
    @testset "multi-generation selfing chain" begin
        # p -> s1 -> s2 -> s3: F = 0, 1/2, 3/4, 7/8
        ped = (id = ["p", "s1", "s2", "s3"],
               sire = [missing, "p", "s1", "s2"],
               dam  = [missing, "p", "s1", "s2"])
        A = pedigree_to_A(ped)
        Ainv = pedigree_to_Ainv_sparse(ped)
        @test diag(A) ≈ [1.0, 1.5, 1.75, 1.875] atol = _G7_INV_TOL
        @test maximum(abs.(A * Matrix(Ainv) - I)) < _G7_INV_TOL
        @test maximum(abs.(Matrix(Ainv) * A - I)) < _G7_INV_TOL
    end

    @testset "complex inbred loop (full-sib, half-sib, backcross, double cousins)" begin
        ids  = ["f1", "f2", "f3", "f4", "a", "b", "c", "d", "e", "g", "h", "k"]
        sire = [missing, missing, missing, missing, "f1", "f1", "f1", "f3", "a", "e", "e", "e"]
        dam  = [missing, missing, missing, missing, "f2", "f2", "f4", "f2", "b", "c", "f1", "a"]
        ped = (id = ids, sire = sire, dam = dam)
        A = pedigree_to_A(ped)
        Ainv = pedigree_to_Ainv_sparse(ped)
        @test A ≈ A' atol = _G7_INV_TOL
        @test Matrix(Ainv) ≈ Matrix(Ainv)' atol = _G7_INV_TOL
        @test maximum(abs.(A * Matrix(Ainv) - I)) < _G7_INV_TOL
        @test maximum(abs.(Matrix(Ainv) * A - I)) < _G7_INV_TOL
        @test A[5, 6] == 0.5       # full-sibs a, b
        @test A[5, 7] == 0.25      # half-sibs a, c
        @test A[9, 9] == 1.25      # full-sib mating e (F = 0.25)
        @test A[11, 11] == 1.25    # backcross h = e x f1 (A[e,f1] = 0.5 => F = 0.25)
        @test A[12, 12] == 1.375   # parent-offspring backcross k = e x a (A[e,a] = 0.75 => F = 0.375)
    end

    @testset "out-of-order rows: pedigree_to_A refuses, Ainv reorders cleanly" begin
        ids  = ["f1", "f2", "c1", "c2", "g1"]
        sire = [missing, missing, "f1", "f1", "c1"]
        dam  = [missing, missing, "f2", "f2", "c2"]
        A_ref = pedigree_to_A((id = ids, sire = sire, dam = dam))

        perm = [5, 3, 1, 4, 2]
        ped_shuf = (id = ids[perm], sire = sire[perm], dam = dam[perm])
        @test_throws ArgumentError pedigree_to_A(ped_shuf)

        Ainv_shuf = pedigree_to_Ainv_sparse(ped_shuf)
        # Generation-first order preserves input order among contemporaries:
        # gen 1: f1 (idx 3), f2 (idx 5); gen 2: c1 (idx 2), c2 (idx 4); gen 3: g1 (idx 1)
        @test maximum(abs.(A_ref * Matrix(Ainv_shuf) - I)) < _G7_INV_TOL
    end

    @testset "founder-only and single-individual pedigrees" begin
        ped_founders = (id = ["a", "b", "c", "d"],
                        sire = [missing, missing, missing, missing],
                        dam  = [missing, missing, missing, missing])
        A_f = pedigree_to_A(ped_founders)
        Ainv_f = pedigree_to_Ainv_sparse(ped_founders)
        @test A_f == Matrix{Float64}(I, 4, 4)
        @test Matrix(Ainv_f) == Matrix{Float64}(I, 4, 4)

        ped_one = (id = ["solo"], sire = [missing], dam = [missing])
        @test pedigree_to_A(ped_one) == ones(1, 1)
        @test_throws ArgumentError pedigree_to_Ainv_sparse(ped_one)
    end

    @testset "missing parent encodings including nothing" begin
        ids = ["a", "b", "c", "d"]
        A_ref = pedigree_to_A((id = ids, sire = [missing, missing, "a", "c"],
                               dam = [missing, missing, "b", "a"]))
        Ainv_ref = pedigree_to_Ainv_sparse((id = ids, sire = [missing, missing, "a", "c"],
                                            dam = [missing, missing, "b", "a"]))

        for (label, s, d) in (
            ("nothing", [nothing, nothing, "a", "c"], [nothing, nothing, "b", "a"]),
            ("empty string", ["", "", "a", "c"], ["", "", "b", "a"]),
            ("zero string", ["0", "0", "a", "c"], ["0", "0", "b", "a"]),
            ("integer 0", [0, 0, "a", "c"], [0, 0, "b", "a"]),
            ("float 0.0", [0.0, 0.0, "a", "c"], [0.0, 0.0, "b", "a"]),
        )
            ped = (id = ids, sire = s, dam = d)
            A = @test_logs min_level = Base.CoreLogging.Warn pedigree_to_A(ped)
            @test A == A_ref
            Ainv = pedigree_to_Ainv_sparse(ped)
            @test Ainv == Ainv_ref
            @test maximum(abs.(A * Matrix(Ainv) - I)) < _G7_INV_TOL
        end
    end

    @testset "non-string IDs, column synonyms, extra/reordered cols, row tables" begin
        # Symbol IDs
        ped_sym = (id = [:p1, :p2, :o1, :o2],
                   sire = [nothing, nothing, :p1, :o1],
                   dam  = [nothing, nothing, :p2, :p1])
        A_sym = pedigree_to_A(ped_sym)
        Ainv_sym = pedigree_to_Ainv_sparse(ped_sym)
        @test maximum(abs.(A_sym * Matrix(Ainv_sym) - I)) < _G7_INV_TOL

        # Case-insensitive synonyms + reordered columns + extra column
        ped_extra = (sex = ["M", "F", "M", "F"],
                     Mother = [missing, missing, "p2", "p1"],
                     Animal = ["p1", "p2", "o1", "o2"],
                     Father = [missing, missing, "p1", "o1"])
        @test pedigree_to_A(ped_extra) == A_sym
        @test pedigree_to_Ainv_sparse(ped_extra) == Ainv_sym

        # Row-oriented Tables.jl input (Vector{NamedTuple})
        ped_rows = [
            (id = 1, sire = 0, dam = 0),
            (id = 2, sire = 0, dam = 0),
            (id = 3, sire = 1, dam = 2),
            (id = 4, sire = 3, dam = 1),
        ]
        @test pedigree_to_A(ped_rows) == A_sym
        @test pedigree_to_Ainv_sparse(ped_rows) == Ainv_sym
    end

    @testset "validation refusals: missing/empty IDs, duplicates, cycles" begin
        # Missing, nothing, or empty string IDs must be refused by both functions
        for bad_ids in ([missing, "b"], [nothing, "b"], ["", "b"])
            ped_bad = (id = bad_ids, sire = [missing, missing], dam = [missing, missing])
            @test_throws ArgumentError pedigree_to_A(ped_bad)
            @test_throws ArgumentError pedigree_to_Ainv_sparse(ped_bad)
        end

        # Duplicate IDs
        ped_dup = (id = ["x", "y", "x"], sire = [missing, missing, "y"], dam = [missing, missing, missing])
        @test_throws ArgumentError pedigree_to_A(ped_dup)
        @test_throws ArgumentError pedigree_to_Ainv_sparse(ped_dup)

        # 3-individual cycle
        ped_cyc3 = (id = ["a", "b", "c"], sire = ["c", "a", "b"], dam = [missing, missing, missing])
        @test_throws ArgumentError pedigree_to_A(ped_cyc3)
        @test_throws ArgumentError pedigree_to_Ainv_sparse(ped_cyc3)
    end
end

@testset "Arc G7 ridge_path parity: shrinkage, penalty convention, overrides" begin
    rng = MersenneTwister(20261227)
    p, n, K = 5, 60, 1
    Λ_true = reshape([1.1, 0.9, -0.8, 0.6, -0.5], p, K)
    Y = Λ_true * randn(rng, K, n) .+ 0.4 .* randn(rng, p, n)
    fit_kw = (iterations = 400, g_tol = 1e-6, x_tol = 1e-8)

    @testset "monotonic shrinkage toward 0 and unpenalized logLik bounded by ML" begin
        taus = [0.05, 0.25, 0.5, 1.0, 2.0, 8.0, Inf]
        path = ridge_path(Y; K = K, tau = taus, fit_kw...)
        @test unique(path.tau) == taus
        @test all(ismissing, path.fit_error)
        @test all(==(0), path.convergence)

        norms = Float64[]
        lls = Float64[]
        for τ in taus
            fit = fit_gaussian_gllvm(Y; K = K, loading_ridge = τ, fit_kw...)
            push!(norms, norm(fit.pars.Λ))
            rows = findall(t -> t == τ || (isinf(τ) && isinf(t)), path.tau)
            push!(lls, Float64(path.logLik_at_map[rows[1]]))
        end
        # Smaller tau (stronger λ = 1/tau²) shrinks ‖Λ‖_F monotonically toward 0
        @test issorted(norms)
        @test norms[1] < 0.25 * norms[end]
        # Unpenalized data log-likelihood is bounded above by the τ = Inf (λ = 0) ML fit
        @test all(ll -> ll <= lls[end] + 1e-8, lls)
        @test issorted(lls)
    end

    @testset "caller loading_ridge in fit_kw is overridden at every grid point" begin
        taus = [0.5, 4.0, Inf]
        path_clean = ridge_path(Y; K = K, tau = taus, fit_kw...)
        path_over  = ridge_path(Y; K = K, tau = taus, loading_ridge = 2.0, fit_kw...)
        @test path_over.tau == path_clean.tau
        @test Float64.(path_over.max_loading) ≈ Float64.(path_clean.max_loading) atol = 1e-12
        @test Float64.(path_over.logLik_at_map) ≈ Float64.(path_clean.logLik_at_map) atol = 1e-12
        # Confirm it did NOT freeze all grid points at loading_ridge = 2.0
        @test path_over.logLik_at_map[1] < path_over.logLik_at_map[end] - 1e-4
    end

    @testset "exact MAP penalty convention: +0.5/tau^2 * ||Lambda||_F^2" begin
        τ = 0.75
        fit = fit_gaussian_gllvm(Y; K = K, loading_ridge = τ, fit_kw...)
        θ = fit.pars.θ_packed
        pen_nll = params -> begin
            Λ = GLLVModels.unpack_lambda(@view(params[2:end]), p, K)
            GLLVModels.gaussian_nll_packed(params, Y, p, K) + 0.5 * sum(abs2, Λ) / τ^2
        end
        @test maximum(abs, ForwardDiff.gradient(pen_nll, θ)) < 1e-4
        # Compare against 1/tau^2 (without 0.5 factor) to confirm the exact 1/2 factor
        wrong_nll = params -> begin
            Λ = GLLVModels.unpack_lambda(@view(params[2:end]), p, K)
            GLLVModels.gaussian_nll_packed(params, Y, p, K) + sum(abs2, Λ) / τ^2
        end
        @test maximum(abs, ForwardDiff.gradient(wrong_nll, θ)) > 1e-2
    end

    @testset "grid ordering, cold refits, and error handling" begin
        path_rev = ridge_path(Y; K = K, tau = [Inf, 4.0, 0.5], fit_kw...)
        path_asc = ridge_path(Y; K = K, tau = [0.5, 4.0, Inf], fit_kw...)
        @test path_rev.tau == path_asc.tau
        @test Float64.(path_rev.max_loading) ≈ Float64.(path_asc.max_loading) atol = 1e-12
        @test Float64.(path_rev.logLik_at_map) ≈ Float64.(path_asc.logLik_at_map) atol = 1e-12

        @test_throws ArgumentError ridge_path(Y; K = K, tau = Float64[])
        @test_throws ArgumentError ridge_path(Y; K = K, tau = [0.0])
        @test_throws ArgumentError ridge_path(Y; K = K, tau = [-0.5, 1.0])
        @test_throws ArgumentError ridge_path(Y; K = K, tau = [-Inf])
        @test_throws ArgumentError ridge_path(Y; K = K, tau = [NaN, 1.0])
        @test_throws ArgumentError ridge_path(Y; K = K, tau = [1.0], trait_names = ["a", "b"])
    end
end
