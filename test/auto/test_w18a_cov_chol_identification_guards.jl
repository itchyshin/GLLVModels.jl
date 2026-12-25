module TestW18ACovCholIdentificationGuards

using Test, GLLVModels, LinearAlgebra, SparseArrays, Random
import ForwardDiff

const G = GLLVModels

# The low-rank implementation can also be used as a standalone source file.
if !isdefined(G, :low_rank_chol) && !isdefined(@__MODULE__, :low_rank_chol)
    include(joinpath(@__DIR__, "..", "..", "src", "lowrank_cholesky.jl"))
end
const lowrank = isdefined(G, :low_rank_chol) ? G.low_rank_chol : low_rank_chol
const source_loglik = G._gaussian_source_loglik
const identify = G._joint_covariance_identification

function identity_phy(n)
    Q = spdiagm(0 => ones(n))
    return G.PrecisionPhy(findnz(Q)..., n, n,
        ["tip_$i" for i in 1:n], 0.0, 1.0, collect(1:n))
end

@testset "W18A covariance, Cholesky and identification guards" begin
    @testset "finite Woodbury factors and scaling" begin
        rng = Random.Xoshiro(1801)
        L = randn(rng, 4, 2)
        d = 0.5 .+ rand(rng, 4)
        b = randn(rng, 4)
        M = L * L' + Diagonal(d)
        F = lowrank(L, d)
        @test F \ b ≈ M \ b
        @test F * b ≈ M * b
        @test logdet(F) ≈ logdet(Symmetric(M))
        @test size(F) == (4, 4)
        @test eltype(F) === Float64
        @test_throws DimensionMismatch lowrank(L, d[1:3])
        @test_throws DimensionMismatch ldiv!(zeros(4), F, b, zeros(1))
        @test_throws DimensionMismatch F \ zeros(3)
        @test_throws DimensionMismatch F * zeros(3)

        for bad in (NaN, Inf, -Inf)
            invalid = copy(L)
            invalid[2, 1] = bad
            @test_throws ArgumentError lowrank(invalid, d)
            diagonal = copy(d)
            diagonal[1] = bad
            @test_throws ArgumentError lowrank(L, diagonal)
        end
        for bad in (0.0, -1.0)
            @test_throws ArgumentError lowrank(ones(1, 1), [bad])
        end
        # Finite inputs alone do not ensure finite scaled factors or products.
        @test_throws ArgumentError lowrank(ones(1, 1), [nextfloat(0.0)])
        @test_throws ArgumentError lowrank(fill(1e200, 1, 1), [1.0])
        huge = lowrank(fill(1e154, 1, 1), [1.0])
        @test isfinite(logdet(huge))
        @test logdet(huge) ≈ log1p(1e308)

        integer_factor = lowrank(reshape([1, 2], 2, 1), [2, 3])
        @test eltype(integer_factor) === Float64
        @test integer_factor \ [1.0, 2.0] ≈ [3.0 2.0; 2.0 7.0] \ [1.0, 2.0]
        single = lowrank(fill(0.5f0, 1, 1), Float32[2])
        @test eltype(single) === Float32
        @test logdet(single) ≈ log(2.25f0)

        # Rank zero is a useful diagonal-only case, not a malformed factor.
        diagonal_factor = lowrank(zeros(3, 0), [1.0, 2.0, 4.0])
        @test diagonal_factor * ones(3) ≈ [1.0, 2.0, 4.0]
        @test logdet(diagonal_factor) ≈ log(8.0)

        # Seed one direction explicitly so logdet and solve exercise the same
        # Dual specialization without compiling a full gradient configuration.
        x = ForwardDiff.Dual{Nothing}(0.5, 1.0)
        dual_factor = lowrank(fill(x, 1, 1), [2.0])
        dual_logdet = logdet(dual_factor)
        dual_solution = (dual_factor \ [1.0])[1]
        @test ForwardDiff.value(dual_logdet) ≈ log(2.25)
        @test ForwardDiff.partials(dual_logdet)[1] ≈ 1 / 2.25
        @test ForwardDiff.value(dual_solution) ≈ 1 / 2.25
        @test ForwardDiff.partials(dual_solution)[1] ≈ -1 / 2.25^2
        dual_diagonal = lowrank(fill(0.5, 1, 1), [x])
        @test ForwardDiff.partials(logdet(dual_diagonal))[1] ≈ 1 / 0.75
    end

    @testset "dense and sparse symmetry admission" begin
        dense = G._symmetric_admit
        sparse_admit = G._symmetric_sparse_admit
        for admit in (dense, sparse_admit)
            @test_throws DimensionMismatch admit(ones(2, 3), "rectangular")
            @test_throws ArgumentError admit(zeros(0, 0), "empty")
            @test_throws ArgumentError admit([1.0 0.4; 0.1 1.0], "asymmetric")
            @test_throws ArgumentError admit([1.0 floatmax(Float64); -floatmax(Float64) 1.0], "overflow")
            # A signed machine-integer subtraction can wrap to a difference of one.
            wrapped = [0 typemax(Int); typemin(Int) 0]
            @test_throws ArgumentError admit(wrapped, "integer")
            for bad in (NaN, Inf, -Inf)
                @test_throws ArgumentError admit([1.0 bad; bad 1.0], "nonfinite")
            end
        end
        @test_throws DimensionMismatch sparse_admit(spzeros(3, 2), "sparse rectangular")
        @test_throws ArgumentError sparse_admit(spzeros(0, 0), "sparse empty")
        for bad in (NaN, Inf, -Inf)
            @test_throws ArgumentError sparse_admit(sparse([1.0 0.0; 0.0 bad]), "sparse nonfinite")
        end
        huge_sparse = sparse(fill(floatmax(Float64), 2, 2))
        @test sparse_admit(huge_sparse, "huge symmetric sparse") === huge_sparse
        @test_throws ArgumentError sparse_admit(sparse([1.0 floatmax(Float64); -floatmax(Float64) 1.0]), "huge asymmetric sparse")
        @test_throws ArgumentError sparse_admit(sparse([1.0 0.2; 0.4 1.0]), "sparse asymmetric")

        exact = [2.0 0.5; 0.5 1.0]
        @test dense(exact, "exact") === exact
        integers = [2 1; 1 2]
        @test dense(integers, "integers") === integers
        rounded = [2.0 0.5 + 1e-12; 0.5 1.0]
        original = copy(rounded)
        admitted = dense(rounded, "rounded")
        @test issymmetric(admitted)
        @test admitted == (rounded + rounded') ./ 2
        @test rounded == original
        Q = sparse(rounded)
        @test sparse_admit(Q, "rounded sparse") === Q
        @test Matrix(Q) == rounded
        huge = [1e308 0.5; 0.5 + 1e-12 1e308]
        averaged = dense(huge, "large finite matrix")
        @test all(isfinite, averaged)
        @test issymmetric(averaged)
        @test diag(averaged) == [1e308, 1e308]
    end

    @testset "source likelihood: promoted arithmetic and admission" begin
        f = source_loglik
        Y = reshape([0.25, -0.5], 1, 2)
        beta = [0.1]
        L = fill(0.75, 1, 1)
        C = [1.0 0.25; 0.25 1.5]
        groups = reshape([1, 2], 2, 1)
        sigma = 0.8
        residual = vec(Y .- beta)
        V = 0.75^2 .* C + sigma^2 * I
        reference = -(2log(2pi) + logdet(V) + dot(residual, V \ residual)) / 2
        @test f(Y, beta, L, [C], groups, sigma) ≈ reference
        @test isfinite(f(Y, beta, L, [C], ones(Int, 2, 1), sigma))
        @test_throws ArgumentError f(Y, beta, L, [C], trues(2, 1), sigma)
        @test_throws ArgumentError f(Y, beta, L, [C], falses(2, 1), sigma)
        @test_throws ArgumentError f(Y, beta, L, [C], fill(3, 2, 1), sigma)
        @test_throws DimensionMismatch f(Y, beta, L, [C], ones(Int, 1, 1), sigma)
        @test_throws DimensionMismatch f(Y, beta, L, [zeros(0, 0)], groups, sigma)
        @test_throws PosDefException f(Y, beta, L, [[1.0 2.0; 2.0 1.0]], groups, sigma)
        for bad in (0.0, -1.0, NaN, Inf, 1e200, 1e-200)
            @test_throws ArgumentError f(Y, beta, L, [C], groups, bad)
        end
        @test_throws ArgumentError f(Y, beta, fill(1e200, 1, 1), [C], groups, sigma)
        @test_throws ArgumentError f(fill(floatmax(Float64), 1, 2), [-floatmax(Float64)], L, [C], groups, sigma)

        # The same admitted covariance must drive validation and projection.
        rounded = [1.0 0.25 + 8e-11; 0.25 1.5]
        midpoint = (rounded + rounded') ./ 2
        rounded_value = f(Y, beta, L, [rounded], groups, sigma)
        @test rounded_value ≈ f(Y, beta, L, [midpoint], groups, sigma) atol=1e-14 rtol=0
        @test rounded_value ≈ f(Y[:, [2, 1]], beta, L, [rounded], groups[[2, 1], :], sigma) atol=1e-14 rtol=0

        # Use fixed-width integers so the regression is independent of word size.
        wide = Int64(1) << 32
        y0 = zeros(1, 1)
        onegroup = ones(Int, 1, 1)
        Cs = [ones(1, 1)]
        @test f(y0, [0.0], zeros(1, 1), Cs, onegroup, wide) ≈
            -(log(2pi) + 2log(Float64(wide))) / 2
        @test f(y0, [0.0], fill(wide, 1, 1), Cs, onegroup, 1.0) ≈
            -(log(2pi) + log1p(Float64(wide)^2)) / 2
        int_y = fill(typemax(Int64), 1, 1)
        int_beta = [typemin(Int64)]
        @test f(int_y, int_beta, zeros(1, 1), Cs, onegroup, 1.0) ≈
            f(Float64.(int_y), Float64.(int_beta), zeros(1, 1), Cs, onegroup, 1.0)

        dual_sigma = ForwardDiff.Dual{Nothing}(0.8, 1.0)
        dual_value = f(fill(0.3, 1, 1), [0.1], L, Cs, onegroup, dual_sigma)
        variance = 0.75^2 + 0.8^2
        @test ForwardDiff.value(dual_value) ≈ -(log(2pi) + log(variance) + 0.2^2 / variance) / 2
        @test ForwardDiff.partials(dual_value)[1] ≈ 0.8 * (0.2^2 / variance^2 - 1 / variance)
    end

    @testset "identification selectors, diagnostics and scale invariance" begin
        phy = identity_phy(2)
        terms = G.GroupingTerm[]
        incidences = SparseMatrixCSC{Float64,Int}[]
        L = fill(0.5, 1, 1)
        validate = G._jci_validate_inputs
        @test_throws ArgumentError validate(phy, nothing, terms, incidences, L, nothing)
        @test_throws ArgumentError validate(phy, Bool[true, false], terms, incidences, L, nothing)
        @test_throws ArgumentError validate(phy, trues(2), terms, incidences, L, nothing)
        @test_throws ArgumentError validate(phy, Integer[1, true], terms, incidences, L, nothing)
        @test_throws ArgumentError validate(phy, Int[], terms, incidences, L, nothing)
        @test_throws BoundsError validate(phy, [0], terms, incidences, L, nothing)
        @test_throws BoundsError validate(phy, [3], terms, incidences, L, nothing)
        @test_throws DimensionMismatch validate(phy, [1], terms, incidences, L, [0.1, 0.2])
        @test_throws ArgumentError validate(phy, [1], terms, incidences, zeros(1, 2), nothing)
        @test validate(phy, [2, 1, 2], terms, incidences, L, nothing)[4] == [2, 1, 2]

        # Corrupted augmented mappings must fail before any sparse solve.
        broken = identity_phy(2)
        for bad in (0, broken.n_aug + 1)
            broken.species_aug_id[1] = bad
            @test_throws BoundsError validate(broken, [1], terms, incidences, L, nothing)
        end

        base = identify(phy, [1, 2], terms, incidences, L)
        @test base.reason === :nonidentifiable
        @test base.rank == 1
        @test any(a -> a.kind === :phylo_vs_residual, base.aliases)
        @test base.normalized_gram ≈ ones(2, 2)
        # Squared tangent norms are representable for both scales; their
        # pairwise products are not. The correlations should still be one.
        for amplitude in (1e100, 1e-100)
            result = identify(phy, [1, 2], terms, incidences, fill(amplitude, 1, 1))
            @test result.reason === base.reason
            @test result.rank == base.rank
            @test all(isfinite, result.normalized_gram)
            @test result.normalized_gram ≈ base.normalized_gram
            @test result.eigenvalues ≈ base.eigenvalues atol=1e-12
            @test size(result.null_directions) == (2, 1)
        end
        # Repeated tips are meaningful, not duplicate-selector errors.
        repeated = identify(phy, [1, 2, 1], terms, incidences, L)
        @test repeated.reason === :identified
        @test repeated.valid
        @test repeated.rank == 2
        @test isfinite(repeated.condition_number)

        for bad in (NaN, Inf, 1e200)
            result = identify(phy, [1, 2], terms, incidences, fill(bad, 1, 1))
            @test result.reason === :invalid
            @test !result.valid
            @test "phylo.loading[1]" in result.nonfinite_tangent_labels
        end
        zero_result = identify(phy, [1, 2], terms, incidences, zeros(1, 1))
        @test zero_result.reason === :invalid
        @test "phylo.loading[1]" in zero_result.zero_tangent_labels
        bad_unique = identify(phy, [1, 2], terms, incidences, L; phylo_unique_variance=[Inf])
        @test bad_unique.reason === :invalid
        @test "phylo.unique_variance[1]" in bad_unique.nonfinite_tangent_labels

        ordinary = [G.GroupingTerm(:unit; mode=:indep, common=false)]
        Z = spdiagm(0 => ones(2))
        aliases = identify(phy, [1, 2], ordinary, [Z], L)
        @test aliases.reason === :nonidentifiable
        @test any(a -> a.kind === :ordinary_vs_residual, aliases.aliases)
        Z.nzval[1] = NaN
        @test_throws ArgumentError validate(phy, [1, 2], ordinary, [Z], L, nothing)
    end
end

end # module TestW18ACovCholIdentificationGuards
