# gllvm-parity-tag: miss_pedigree
#
# Numeric twin of gllvmTMB `pedigree_to_A` and `pedigree_to_Ainv_sparse`.
# Conventions (gllvmTMB R/animal-keyword.R + R/pedigree-precision.R):
#   * unknown parents: missing, "", or "0"
#   * `pedigree_to_A` requires parents strictly before offspring
#   * `pedigree_to_Ainv_sparse` standardises, reorders ancestors-first, then
#     returns A⁻¹ in that generation order (same as `.gllvm_pedigree_precision`)
#   * Henderson tabular A; Meuwissen–Luo F; Quaas sparse inverse
#
# Mixed numeric label coercion (integer ids with Float64 parents) is owned by
# open PR #2047 and is not exercised here.
#
# Comparator for frozen R oracle cells:
#   |a-b| <= 1e-6 + 1e-4*max(|a|,|b|)
# Inverse identity uses machine-precision atol 1e-11.

using Test
using GLLVModels
using LinearAlgebra
using SparseArrays
using Random
using TOML

const _PED_ORACLE = joinpath(@__DIR__, "..", "fixtures", "parity_miss_pedigree", "oracle.toml")
const _INV_ATOL = 1e-11

_scorecard_close(a::Real, b::Real) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))

function _parent_index(ids, parents)
    loc = Dict{String,Int}(string(ids[i]) => i for i in eachindex(ids))
    idx = zeros(Int, length(parents))
    for i in eachindex(parents)
        p = parents[i]
        if p === missing || p === nothing || string(p) == "0" || string(p) == ""
            idx[i] = 0
        else
            idx[i] = loc[string(p)]
        end
    end
    return idx
end

# Independent Henderson (1976) tabular A. Does not call pedigree_to_A.
function _henderson_A(ids, sire, dam)
    n = length(ids)
    s = _parent_index(ids, sire)
    d = _parent_index(ids, dam)
    A = zeros(Float64, n, n)
    for i in 1:n
        F_i = (s[i] > 0 && d[i] > 0) ? A[s[i], d[i]] / 2 : 0.0
        A[i, i] = 1 + F_i
        if i > 1
            for j in 1:(i - 1)
                a_js = s[i] == 0 ? 0.0 : A[j, s[i]]
                a_jd = d[i] == 0 ? 0.0 : A[j, d[i]]
                A[j, i] = A[i, j] = 0.5 * (a_js + a_jd)
            end
        end
    end
    return A, s, d
end

# Independent Henderson T D T' factorisation. A = T * D * T';
# A⁻¹ = T⁻ᵀ D⁻¹ T⁻¹.
function _henderson_TD(sire_i, dam_i, F)
    n = length(sire_i)
    T = zeros(Float64, n, n)
    D = zeros(Float64, n)
    for i in 1:n
        T[i, i] = 1.0
        s = sire_i[i]
        d = dam_i[i]
        if i > 1
            if s > 0
                T[i, 1:(i - 1)] .+= 0.5 .* T[s, 1:(i - 1)]
            end
            if d > 0
                T[i, 1:(i - 1)] .+= 0.5 .* T[d, 1:(i - 1)]
            end
        end
        D[i] = if s > 0 && d > 0
            0.5 - 0.25 * (F[s] + F[d])
        elseif s > 0
            0.75 - 0.25 * F[s]
        elseif d > 0
            0.75 - 0.25 * F[d]
        else
            1.0
        end
    end
    return T, D
end

function _ainv_from_TD(T, D)
    Tinv = inv(T)
    return transpose(Tinv) * Diagonal(1 ./ D) * Tinv
end

# Same ready-set walk as gllvmTMB `.gllvm_pedigree_topological_order` and
# Julia `_pedigree_topological_order`: contemporaries keep input order.
function _topo_order(ids, sire, dam)
    n = length(ids)
    s = _parent_index(ids, sire)
    d = _parent_index(ids, dam)
    unresolved = collect(1:n)
    resolved = Set{Int}()
    out = Int[]
    while !isempty(unresolved)
        ready = Int[]
        for i in unresolved
            s_ok = s[i] == 0 || s[i] in resolved
            d_ok = d[i] == 0 || d[i] in resolved
            (s_ok && d_ok) && push!(ready, i)
        end
        isempty(ready) && error("cycle in test pedigree")
        append!(out, ready)
        union!(resolved, ready)
        filter!(x -> x ∉ ready, unresolved)
    end
    return out
end

function _label_perm(from_ids, to_ids)
    loc = Dict(string(from_ids[i]) => i for i in eachindex(from_ids))
    return [loc[string(to_ids[i])] for i in eachindex(to_ids)]
end

function _permute_matrix(M, perm)
    return M[perm, perm]
end

function _assert_A_identities(A, ids, sire, dam; atol = _INV_ATOL)
    n = length(ids)
    A_ref, s_i, d_i = _henderson_A(ids, sire, dam)
    @test size(A) == (n, n)
    @test maximum(abs.(A - A_ref)) <= atol
    @test maximum(abs.(A - A')) <= atol
    F = diag(A) .- 1
    @test maximum(abs.(F - (diag(A_ref) .- 1))) <= atol
    @test all(F .>= -atol)
    T, D = _henderson_TD(s_i, d_i, F)
    A_tdt = T * Diagonal(D) * transpose(T)
    @test maximum(abs.(A - A_tdt)) <= atol
    @test isposdef(Symmetric(A))
    return A_ref, s_i, d_i, F, T, D
end

function _assert_ainv_identities(Q, A, T, D; atol = _INV_ATOL)
    Qd = Matrix(Q)
    n = size(A, 1)
    @test size(Q) == (n, n)
    @test maximum(abs.(Qd - Qd')) <= atol
    @test maximum(abs.(Qd * A - I)) <= atol
    @test maximum(abs.(A * Qd - I)) <= atol
    Q_td = _ainv_from_TD(T, D)
    @test maximum(abs.(Qd - Q_td)) <= 10 * atol
    @test isposdef(Symmetric(Qd))
    # Sparse: Quaas assembly writes at most 9 triplets per individual.
    @test nnz(Q) <= 9 * n
    @test nnz(Q) < n * n || n <= 3
end

function _named_ped(ids, sire, dam)
    return (id = collect(ids), sire = collect(sire), dam = collect(dam))
end

@testset "parity miss_pedigree: frozen gllvmTMB oracle" begin
    oracle = TOML.parsefile(_PED_ORACLE)
    @test oracle["schema_version"] == "parity-miss-pedigree-oracle-1"
    ped_raw = oracle["pedigree"]
    sire = Vector{Union{Missing,String}}(undef, length(ped_raw["sire"]))
    dam = Vector{Union{Missing,String}}(undef, length(ped_raw["dam"]))
    for i in eachindex(sire)
        s = ped_raw["sire"][i]
        d = ped_raw["dam"][i]
        sire[i] = (s === nothing || s == "NA") ? missing : String(s)
        dam[i] = (d === nothing || d == "NA") ? missing : String(d)
    end
    ped = (id = String.(ped_raw["id"]), sire = sire, dam = dam)
    n = Int(oracle["n"])
    A_r = reshape(Float64.(oracle["A_rowmajor"]), n, n)'
    A_j = pedigree_to_A(ped)
    @test size(A_j) == (n, n)
    for i in 1:n, j in 1:n
        @test _scorecard_close(A_j[i, j], A_r[i, j])
    end
    Q_j = pedigree_to_Ainv_sparse(ped)
    @test maximum(abs.(Matrix(Q_j) * A_j - I)) <= _INV_ATOL
end

@testset "parity miss_pedigree: founders, full-sibs, half-sibs" begin
    # Four unrelated founders; two full-sib pairs; one half-sib pair sharing sire.
    ids = ["s1", "d1", "s2", "d2", "fs1", "fs2", "hs1", "hs2"]
    sire = ["0", "0", "0", "0", "s1", "s1", "s1", "s1"]
    dam  = ["0", "0", "0", "0", "d1", "d1", "d2", "d2"]
    ped = _named_ped(ids, sire, dam)
    A = pedigree_to_A(ped)
    _assert_A_identities(A, ids, sire, dam)
    @test A[1, 2] == 0.0
    @test A[5, 6] == 0.5          # full sibs
    @test A[7, 8] == 0.5          # full sibs of s1 × d2
    @test A[5, 7] == 0.25         # paternal half-sibs
    @test A[5, 1] == 0.5
    @test all(diag(A) .== 1.0)    # no inbreeding
    Q = pedigree_to_Ainv_sparse(ped)
    _, _, _, F, T, D = _assert_A_identities(A, ids, sire, dam)
    _assert_ainv_identities(Q, A, T, D)
    @test all(F .== 0.0)
end

@testset "parity miss_pedigree: selfing loop" begin
    ids = ["p", "s"]
    sire = ["0", "p"]
    dam  = ["0", "p"]
    ped = _named_ped(ids, sire, dam)
    A = pedigree_to_A(ped)
    _, _, _, F, T, D = _assert_A_identities(A, ids, sire, dam)
    @test F[1] == 0.0
    @test F[2] == 0.5             # F_s = A_pp / 2
    @test A[1, 2] == 1.0          # relatedness of parent and selfed offspring
    Q = pedigree_to_Ainv_sparse(ped)
    _assert_ainv_identities(Q, A, T, D)
end

@testset "parity miss_pedigree: parent-offspring mating" begin
    ids = ["m", "f", "c", "g"]
    sire = ["0", "0", "m", "c"]
    dam  = ["0", "0", "f", "m"]
    ped = _named_ped(ids, sire, dam)
    A = pedigree_to_A(ped)
    _, _, _, F, T, D = _assert_A_identities(A, ids, sire, dam)
    @test F[3] == 0.0
    @test F[4] == 0.25            # c × m: F_g = A_cm / 2 = 0.25
    @test A[4, 1] == 0.75
    @test A[4, 3] == 0.75
    Q = pedigree_to_Ainv_sparse(ped)
    _assert_ainv_identities(Q, A, T, D)
end

@testset "parity miss_pedigree: cousin mating" begin
    # 1×2 → 5,6 (full sibs); 5×3 → 7; 6×4 → 8; 7×8 → 9 (first cousins).
    ids = string.(1:9)
    sire = ["0", "0", "0", "0", "1", "1", "5", "6", "7"]
    dam  = ["0", "0", "0", "0", "2", "2", "3", "4", "8"]
    ped = _named_ped(ids, sire, dam)
    A = pedigree_to_A(ped)
    _, _, _, F, T, D = _assert_A_identities(A, ids, sire, dam)
    @test A[5, 6] == 0.5
    @test A[7, 8] == 0.125        # first cousins
    @test F[9] == 0.0625          # offspring of first cousins
    Q = pedigree_to_Ainv_sparse(ped)
    _assert_ainv_identities(Q, A, T, D)
end

@testset "parity miss_pedigree: multi-generation inbred oracle pedigree" begin
    ids = ["i$k" for k in 1:12]
    sire = ["0", "0", "0", "0", "i1", "i1", "i2", "i2", "i5", "i7", "i9", "i9"]
    dam  = ["0", "0", "0", "0", "i3", "i3", "i4", "i4", "i6", "i8", "i10", "i6"]
    ped = _named_ped(ids, sire, dam)
    A = pedigree_to_A(ped)
    _, _, _, F, T, D = _assert_A_identities(A, ids, sire, dam)
    @test F[9] == 0.25
    @test F[10] == 0.25
    @test F[12] > 0
    Q = pedigree_to_Ainv_sparse(ped)
    _assert_ainv_identities(Q, A, T, D)
    # Meuwissen–Luo F used by Ainv matches tabular F = diag(A) - 1.
    @test maximum(abs.(diag(A) .- 1 .- F)) <= _INV_ATOL
end

@testset "parity miss_pedigree: unsorted / out-of-order rows" begin
    ids = ["s1", "d1", "s2", "d2", "fs1", "fs2", "hs1", "hs2"]
    sire = ["0", "0", "0", "0", "s1", "s1", "s1", "s1"]
    dam  = ["0", "0", "0", "0", "d1", "d1", "d2", "d2"]
    A_ord = pedigree_to_A(_named_ped(ids, sire, dam))

    # Reverse generation order: offspring first. gllvmTMB pedigree_to_A refuses.
    rev = reverse(eachindex(ids))
    ped_rev = _named_ped(ids[rev], sire[rev], dam[rev])
    @test_throws ArgumentError pedigree_to_A(ped_rev)

    # Ainv reorders internally and returns generation order (gllvmTMB convention).
    # Contemporaries keep the unsorted input order, so Q_rev is a permutation of Q_ord.
    Q_rev = pedigree_to_Ainv_sparse(ped_rev)
    ord_rev = _topo_order(ids[rev], sire[rev], dam[rev])
    ids_gen = ids[rev][ord_rev]
    perm_to_orig = _label_perm(ids, ids_gen)
    A_gen = A_ord[perm_to_orig, perm_to_orig]
    @test maximum(abs.(Matrix(Q_rev) * A_gen - I)) <= _INV_ATOL
    Q_back = Matrix(Q_rev)[_label_perm(ids_gen, ids), _label_perm(ids_gen, ids)]
    @test maximum(abs.(Q_back * A_ord - I)) <= _INV_ATOL

    # Independent reorder of the unsorted table recovers the same labelled A.
    ids_s = ids[rev][ord_rev]
    A_from_unsorted = pedigree_to_A(_named_ped(ids_s, sire[rev][ord_rev], dam[rev][ord_rev]))
    A_labelled = A_from_unsorted[_label_perm(ids_s, ids), _label_perm(ids_s, ids)]
    @test maximum(abs.(A_labelled - A_ord)) <= _INV_ATOL
    _, _, _, F_u, T_u, D_u = _assert_A_identities(A_from_unsorted, ids_s, sire[rev][ord_rev], dam[rev][ord_rev])
    _assert_ainv_identities(Q_rev, A_from_unsorted, T_u, D_u)
    @test all(F_u .== 0.0)

    # Inbred unsorted pedigree: inverse identity after aligning generation order.
    ids_i = ["i$k" for k in 1:12]
    sire_i = ["0", "0", "0", "0", "i1", "i1", "i2", "i2", "i5", "i7", "i9", "i9"]
    dam_i  = ["0", "0", "0", "0", "i3", "i3", "i4", "i4", "i6", "i8", "i10", "i6"]
    shuffle = [12, 1, 11, 2, 10, 3, 9, 4, 8, 5, 7, 6]
    ped_shuf = _named_ped(ids_i[shuffle], sire_i[shuffle], dam_i[shuffle])
    @test_throws ArgumentError pedigree_to_A(ped_shuf)
    A_inb = pedigree_to_A(_named_ped(ids_i, sire_i, dam_i))
    Q_shuf = pedigree_to_Ainv_sparse(ped_shuf)
    ord_shuf = _topo_order(ids_i[shuffle], sire_i[shuffle], dam_i[shuffle])
    ids_inb_gen = ids_i[shuffle][ord_shuf]
    perm_inb = _label_perm(ids_i, ids_inb_gen)
    A_inb_gen = A_inb[perm_inb, perm_inb]
    @test maximum(abs.(Matrix(Q_shuf) * A_inb_gen - I)) <= _INV_ATOL
    _, _, _, _, T_inb, D_inb = _assert_A_identities(A_inb_gen, ids_inb_gen, sire_i[shuffle][ord_shuf], dam_i[shuffle][ord_shuf])
    _assert_ainv_identities(Q_shuf, A_inb_gen, T_inb, D_inb)
end

@testset "parity miss_pedigree: unknown-parent encodings and column synonyms" begin
    ids = ["a", "b", "c"]
    A_miss = pedigree_to_A((id = ids, sire = [missing, missing, "a"], dam = [missing, missing, "b"]))
    A_zero = pedigree_to_A((id = ids, sire = ["0", "0", "a"], dam = ["0", "0", "b"]))
    A_empty = pedigree_to_A((id = ids, sire = ["", "", "a"], dam = ["", "", "b"]))
    A_int0 = pedigree_to_A((id = ids, sire = [0, 0, "a"], dam = [0, 0, "b"]))
    @test A_miss == A_zero == A_empty == A_int0
    A_syn = pedigree_to_A((animal = ids, father = ["0", "0", "a"], mother = ["0", "0", "b"]))
    @test A_syn == A_miss
    Q_syn = pedigree_to_Ainv_sparse((animal = ids, father = ["0", "0", "a"], mother = ["0", "0", "b"]))
    @test maximum(abs.(Matrix(Q_syn) * A_syn - I)) <= _INV_ATOL
end

@testset "parity miss_pedigree: one unknown parent keeps F = 0" begin
    ids = ["s", "d", "c", "g"]
    sire = ["0", "0", "s", "c"]
    dam  = ["0", "0", "d", "0"]   # g has unknown dam
    A = pedigree_to_A(_named_ped(ids, sire, dam))
    @test A[4, 4] == 1.0
    @test A[4, 3] == 0.5
    Q = pedigree_to_Ainv_sparse(_named_ped(ids, sire, dam))
    @test maximum(abs.(Matrix(Q) * A - I)) <= _INV_ATOL
end

@testset "parity miss_pedigree: validation and error paths" begin
    @test_throws ArgumentError pedigree_to_A([1, 2, 3])
    @test_throws ArgumentError pedigree_to_Ainv_sparse([1, 2, 3])
    @test_throws ArgumentError pedigree_to_A((id = ["a", "b"], sire = ["0", "0"]))
    @test_throws ArgumentError pedigree_to_Ainv_sparse((id = ["a", "b"], sire = ["0", "0"]))

    @test_throws ArgumentError pedigree_to_A((id = ["a", "a"], sire = [missing, missing], dam = [missing, missing]))
    @test_throws ArgumentError pedigree_to_Ainv_sparse((id = ["a", "a"], sire = [missing, missing], dam = [missing, missing]))

    @test_throws ArgumentError pedigree_to_A((id = ["a", "b"], sire = [missing], dam = [missing, missing]))
    @test_throws ArgumentError pedigree_to_Ainv_sparse((id = ["a", "b"], sire = [missing], dam = [missing, missing]))

    # Self-parent cycles.
    ped_self_sire = (id = ["a", "b"], sire = ["a", "a"], dam = [missing, missing])
    ped_self_dam  = (id = ["a", "b"], sire = [missing, missing], dam = ["a", "a"])
    @test_throws ArgumentError pedigree_to_A(ped_self_sire)
    @test_throws ArgumentError pedigree_to_A(ped_self_dam)
    @test_throws ArgumentError pedigree_to_Ainv_sparse(ped_self_sire)
    @test_throws ArgumentError pedigree_to_Ainv_sparse(ped_self_dam)

    # Two-individual parent-offspring cycle.
    ped_cycle = (id = ["a", "b"], sire = ["b", "a"], dam = [missing, missing])
    @test_throws ArgumentError pedigree_to_A(ped_cycle)
    @test_throws ArgumentError pedigree_to_Ainv_sparse(ped_cycle)

    # Ainv requires every referenced parent to appear in id; A warns and treats
    # the absent parent as an unrelated founder (gllvmTMB convention).
    ped_ghost = (id = ["c1", "c2"], sire = ["ghost", "ghost"], dam = [missing, missing])
    A_ghost = @test_logs (:warn, r"absent from the id column") pedigree_to_A(ped_ghost)
    @test A_ghost == Matrix{Float64}(I, 2, 2)
    @test_throws ArgumentError pedigree_to_Ainv_sparse(ped_ghost)

    @test_throws ArgumentError pedigree_to_Ainv_sparse((id = ["a"], sire = [missing], dam = [missing]))
end

@testset "parity miss_pedigree: Gaussian relatedness integration" begin
    ids = ["i$k" for k in 1:12]
    sire = ["0", "0", "0", "0", "i1", "i1", "i2", "i2", "i5", "i7", "i9", "i9"]
    dam  = ["0", "0", "0", "0", "i3", "i3", "i4", "i4", "i6", "i8", "i10", "i6"]
    ped = _named_ped(ids, sire, dam)
    A = pedigree_to_A(ped)
    Q = pedigree_to_Ainv_sparse(ped)
    A_from_Q = Matrix(inv(Matrix(Q)))
    @test maximum(abs.(A_from_Q - A)) <= 1e-10

    rng = MersenneTwister(20261216)
    p, n_units = 3, 12
    Y = randn(rng, p, n_units)
    groups = collect(1:n_units)
    fit_A = fit_kernel_latent_gllvm(Y, A, groups, 1; g_tol = 1e-6)
    fit_Q = fit_kernel_latent_gllvm(Y, A_from_Q, groups, 1; g_tol = 1e-6)
    @test isfinite(fit_A.loglik)
    @test fit_A.loglik ≈ fit_Q.loglik atol = 1e-8

    # Row-relatedness animal fitter: A from the pedigree is accepted as Σ_phy.
    # Closed-form Gaussian needs n_sites ≥ p.
    Y_rows = randn(rng, n_units, n_units)
    fit_animal = fit_animal_latent_gllvm(Y_rows, A, 1; jitter = 1e-8, g_tol = 1e-6)
    @test isfinite(fit_animal.logLik)
end

@testset "parity miss_pedigree: detect_ambiguities on pedigree methods" begin
    amb = detect_ambiguities(GLLVModels; recursive = true)
    ped_amb = filter(amb) do pair
        any(m -> occursin("pedigree", string(m.file)) || occursin("pedigree", string(m.name)), pair)
    end
    @test isempty(ped_amb)
end

println("auto-parity-miss-pedigree-tests-ok")
