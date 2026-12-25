module TestW17ARowMixedBbResidualsGuards

using Test
using Random
using LinearAlgebra
using GLLVModels

const G = GLLVModels

# Synthetic fitted parameters only: no optimizer, fixture files or global RNG state.
function rowfit(family, d, link; random = false)
    β = [0.1, -0.2]
    Λ = reshape([0.25, -0.15], 2, 1)
    if random
        return G.RowRandomFit(family, β, Λ, 0.4, d, link, NaN, true, 0)
    end
    return G.RowEffectFit(family, β, [0.0, 0.1, -0.1], Λ, d, link, NaN, true, 0)
end

@testset "W17A row, mixed and beta-binomial residual guards" begin
    @testset "row public API rejects invalid data before prediction" begin
        Y = [0.0 1.0 2.0; 1.0 0.0 1.0]
        N = fill(3.0, size(Y))
        for random in (false, true)
            fp = rowfit(G.Poisson(), NaN, G.LogLink(); random = random)
            fb = rowfit(G.Binomial(), NaN, G.LogitLink(); random = random)
            @test_throws ArgumentError G.residuals(fp, Y; type = :unknown)
            @test_throws ArgumentError G.residuals(fb, Y; N = ones(2, 2))
            @test_throws ArgumentError G.residuals(fb, Y; N = ones(3, 3))
            @test_throws ArgumentError G.residuals(fb, Y; N = ones(2, 3))
            for bad in (NaN, Inf, -Inf)
                invalid = copy(Y)
                invalid[2, 3] = bad
                @test_throws ArgumentError G.residuals(fp, invalid)
                @test_throws ArgumentError G.residuals(fb, invalid; N = N)
            end
            for bad in (0.0, -1.0, 1.5, NaN, Inf, -Inf, 1.0e30)
                trials = copy(N)
                trials[1, 1] = bad
                @test_throws ArgumentError G.residuals(fb, Y; N = trials)
            end
            trials = Matrix{Any}(N)
            trials[1, 1] = missing
            @test_throws ArgumentError G.residuals(fb, Y; N = trials)
            for d in (0.0, -1.0, NaN, Inf)
                fg = rowfit(G.Gamma(), d, G.LogLink(); random = random)
                @test_throws ArgumentError G.residuals(fg, Y .+ 0.5)
            end
        end
    end

    @testset "shared conditional residual formulas and RNG contract" begin
        cases = (
            (G.Poisson(), 3, 2.0, 1, NaN, 1 / sqrt(2.0), true),
            (G.Binomial(), 2, 0.25, 4, NaN, 1 / sqrt(0.75), true),
            (G.NegativeBinomial(), 3, 2.0, 1, 4.0, 1 / sqrt(3.0), true),
            (G.Gamma(), 3.0, 2.0, 1, 4.0, 1.0, false),
            (G.Beta(), 0.6, 0.5, 1, 3.0, 0.4, false),
        )
        for (family, y, μ, N, d, expected, discrete) in cases
            for kernel in (G._row_residual_cell, G._mixed_residual_cell)
                rng = Random.Xoshiro(1701)
                control = Random.Xoshiro(1701)
                z = kernel(family, y, μ, N, d, :pearson, rng)
                @test z ≈ expected atol = 1e-14
                @test rand(rng) == rand(control)
                z = kernel(family, y, μ, N, d, :dunnsmyth, rng)
                @test isfinite(z)
                discrete && rand(control)
                @test rand(rng) == rand(control)
            end
            a = G._row_residual_cell(family, y, μ, N, d, :dunnsmyth, Random.Xoshiro(10))
            b = G._mixed_residual_cell(family, y, μ, N, d, :dunnsmyth, Random.Xoshiro(10))
            @test a == b
        end
        for type in (:pearson, :dunnsmyth)
            rng = Random.Xoshiro(51)
            @test G._mixed_residual_cell(G.Normal(), -1.0, -3.0, 1, 0.5, type, rng) == 4.0
            @test rand(rng) == rand(Random.Xoshiro(51))
        end
    end

    @testset "invalid fitted parameters and undefined Pearson variance" begin
        rng = Random.Xoshiro(1702)
        for kernel in (G._row_residual_cell, G._mixed_residual_cell)
            for type in (:pearson, :dunnsmyth)
                for d in (0.0, -1.0, NaN, Inf, -Inf)
                    @test_throws ArgumentError kernel(G.NegativeBinomial(), 1, 2.0, 1, d, type, rng)
                    @test_throws ArgumentError kernel(G.Gamma(), 1.0, 2.0, 1, d, type, rng)
                    @test_throws ArgumentError kernel(G.Beta(), 0.4, 0.5, 1, d, type, rng)
                end
                for μ in (NaN, Inf, -Inf, -0.1)
                    @test_throws ArgumentError kernel(G.Poisson(), 1, μ, 1, NaN, type, rng)
                    @test_throws ArgumentError kernel(G.NegativeBinomial(), 1, μ, 1, 2.0, type, rng)
                    @test_throws ArgumentError kernel(G.Gamma(), 1.0, μ, 1, 2.0, type, rng)
                    @test_throws ArgumentError kernel(G.Binomial(), 1, μ, 2, NaN, type, rng)
                end
                for μ in (0.0, 1.0, 1.1, NaN, Inf)
                    @test_throws ArgumentError kernel(G.Beta(), 0.4, μ, 1, 2.0, type, rng)
                end
                @test_throws ArgumentError kernel(G.Gamma(), 1.0, 0.0, 1, 2.0, type, rng)
                @test_throws ArgumentError kernel(G.Binomial(), 1, 1.1, 2, NaN, type, rng)
                for N in (0, -1, 1.5, NaN, Inf, missing)
                    @test_throws ArgumentError kernel(G.Binomial(), 0, 0.5, N, NaN, type, rng)
                end
            end
            for μ in (0.0, 1.0)
                @test_throws ArgumentError kernel(G.Binomial(), 0, μ, 2, NaN, :pearson, rng)
            end
            @test_throws ArgumentError kernel(G.Poisson(), 0, 0.0, 1, NaN, :pearson, rng)
            @test_throws ArgumentError kernel(G.NegativeBinomial(), 0, 0.0, 1, 2.0, :pearson, rng)
            @test_throws ArgumentError kernel(G.Gamma(), 1.0, 1e-300, 1, 1e300, :dunnsmyth, rng)
            @test_throws ArgumentError kernel(G.Beta(), 0.5, 1e-300, 1, 1e-300, :dunnsmyth, rng)
        end
        for bad in (NaN, Inf, -Inf)
            @test_throws ArgumentError G._mixed_residual_cell(G.Normal(), 1.0, bad, 1, 2.0, :pearson, rng)
        end
        for d in (0.0, -1.0, NaN, Inf, -Inf)
            @test_throws ArgumentError G._mixed_residual_cell(G.Normal(), 1.0, 0.0, 1, d, :dunnsmyth, rng)
        end
        @test rand(rng) == rand(Random.Xoshiro(1702))
    end

    @testset "extreme but representable Pearson scales" begin
        rng = Random.Xoshiro(17)
        for kernel in (G._row_residual_cell, G._mixed_residual_cell)
            for μ in (1e-200, 1e200)
                @test kernel(G.Gamma(), 1.5 * μ, μ, 1, 4.0, :pearson, rng) ≈ 1.0
            end
            @test kernel(G.NegativeBinomial(), 0, 1e200, 1, 4.0, :pearson, rng) ≈ -2.0
            z = kernel(G.Beta(), 2e-200, 1e-200, 1, 1e200, :pearson, rng)
            @test isfinite(z)
            @test z ≈ 1.0
        end
    end

    @testset "mixed validation respects family and missing-cell semantics" begin
        families = (G.Normal(), G.Binomial(), G.Poisson(), G.Gamma(), G.Beta(), G.NegativeBinomial())
        d = [1.5, NaN, NaN, 2.0, 5.0, 3.0]
        Y = Union{Missing, Float64}[-1.0 0.0; 1.0 missing; 2.0 0.0; 1.0 2.0; 0.4 0.6; 0.0 3.0]
        N = fill(NaN, size(Y))
        N[2, 1] = 3.0
        check = G._mixed_check_residual_inputs
        @test isnothing(check(families, d, Y, N))
        @test_throws ArgumentError check(families[1:5], d, Y, N)
        @test_throws ArgumentError check(families, d[1:5], Y, N)
        @test_throws ArgumentError check(families, d, Y, ones(6, 1))
        for i in (1, 4, 5, 6), bad in (0.0, -1.0, NaN, Inf)
            invalid = copy(d)
            invalid[i] = bad
            @test_throws ArgumentError check(families, invalid, Y, N)
        end
        for bad in (NaN, Inf, -Inf, "not a response")
            invalid = Matrix{Any}(Y)
            invalid[1, 2] = bad
            @test_throws ArgumentError check(families, d, invalid, N)
        end
        for bad in (0.0, -1.0, 0.5, NaN, Inf)
            invalid = copy(N)
            invalid[2, 1] = bad
            @test_throws ArgumentError check(families, d, Y, invalid)
        end
        # No trial count is required at a missing Binomial cell or for a Normal trait.
        @test isnothing(check((G.Normal(), G.Binomial()), [1.0, NaN],
                              reshape(Union{Missing, Float64}[2.0, missing], 2, 1),
                              fill(missing, 2, 1)))
    end

    @testset "beta-binomial count and parameter domains" begin
        link = G.LogitLink()
        rng = Random.Xoshiro(1703)
        cell = G._bb_residual_cell
        for type in (:pearson, :dunnsmyth)
            for (y, N) in ((-1, 2), (3, 2), (0, 0), (0, -1))
                @test_throws ArgumentError cell(y, 0.0, N, 2.0, link, type, rng)
            end
            for η in (NaN, Inf, -Inf)
                @test_throws ArgumentError cell(1, η, 2, 2.0, link, type, rng)
            end
            for φ in (0.0, -1.0, NaN, Inf, -Inf)
                @test_throws ArgumentError cell(1, 0.0, 2, φ, link, type, rng)
            end
        end
        @test_throws ArgumentError cell(1, 0.0, 2, 2.0, link, :invalid, rng)
        @test rand(rng) == rand(Random.Xoshiro(1703))
        for bad in (-1.0, 0.5, 3.0, NaN, Inf, -Inf)
            @test_throws ArgumentError G._bb_check_residual_input(fill(bad, 1, 1), fill(2, 1, 1), nothing)
        end
        for bad in (0.0, -1.0, 1.5, NaN, Inf, -Inf, 1e30)
            @test_throws ArgumentError G._bb_check_residual_input(zeros(1, 1), fill(bad, 1, 1), nothing)
        end
        @test_throws ArgumentError G._bb_check_residual_input(zeros(2, 2), ones(2, 1), nothing)
        @test_throws ArgumentError G._bb_check_residual_input(fill(2, 1, 1), nothing, nothing)
    end

    @testset "beta-binomial Pearson formula and randomized intervals" begin
        link = G.LogitLink()
        cell = G._bb_residual_cell
        rng = Random.Xoshiro(1704)
        for N in (1, 2, 5), y in 0:N, φ in (0.5, 2.0, 10.0)
            variance = N * 0.25 * (1 + (N - 1) / (1 + φ))
            @test cell(y, 0.0, N, φ, link, :pearson, rng) ≈ (y - N / 2) / sqrt(variance)
        end
        @test rand(rng) == rand(Random.Xoshiro(1704))
        # At η=0 and φ=2 the beta mixing distribution is uniform, hence each
        # beta-binomial count has mass 1/(N+1), including both endpoints.
        for N in (1, 2, 5), y in 0:N
            rng = Random.Xoshiro(1705 + y)
            control = Random.Xoshiro(1705 + y)
            v = rand(control)
            z = cell(y, 0.0, N, 2.0, link, :dunnsmyth, rng)
            @test isfinite(z)
            @test G.cdf(G.Normal(), z) ≈ (y + v) / (N + 1) atol = 1e-12
            @test rand(rng) == rand(control)
            @test cell(UInt(y), 0.0, UInt(N), 2.0, link, :dunnsmyth,
                       Random.Xoshiro(1705 + y)) == z
        end
    end

    @testset "beta-binomial matrix dimensions, masking and RNG ordering" begin
        link = G.LogitLink()
        Y = [0.0 1.0 2.0; 1.0 0.0 1.0]
        N = fill(2.0, size(Y))
        η = zeros(size(Y))
        φ = [2.0, 4.0]
        kernel = G._bb_residuals
        rng = Random.Xoshiro(1706)
        @test_throws ArgumentError kernel(Y, N, zeros(2, 2), φ, link, :pearson, rng, nothing)
        @test_throws ArgumentError kernel(Y, N, η, [2.0], link, :pearson, rng, nothing)
        @test_throws ArgumentError kernel(Y, N, η, [2.0, 4.0, 6.0], link, :pearson, rng, nothing)
        @test_throws ArgumentError kernel(Y, ones(2, 2), η, φ, link, :pearson, rng, nothing)
        @test_throws ArgumentError kernel(Y, N, η, φ, link, :invalid, rng, nothing)
        @test_throws DimensionMismatch kernel(Y, N, η, φ, link, :pearson, rng, trues(1, 3))
        for bad in (NaN, Inf, -Inf)
            invalid = copy(η)
            invalid[end] = bad
            @test_throws ArgumentError kernel(Y, N, invalid, φ, link, :dunnsmyth, rng, nothing)
        end
        for bad in (0.0, -1.0, 1.5, NaN, Inf)
            invalid = copy(N)
            invalid[end] = bad
            @test_throws ArgumentError kernel(Y, invalid, η, φ, link, :dunnsmyth, rng, nothing)
        end
        for bad in (0.5, -1.0, 3.0, NaN, Inf)
            invalid = copy(Y)
            invalid[end] = bad
            @test_throws ArgumentError kernel(invalid, N, η, φ, link, :dunnsmyth, rng, nothing)
        end
        @test_throws ArgumentError kernel(Y, N, η, [2.0, NaN], link, :dunnsmyth, rng, nothing)
        @test rand(rng) == rand(Random.Xoshiro(1706))

        mask = Bool[true false true; false true true]
        Ym, Nm, ηm = copy(Y), copy(N), copy(η)
        Ym[.!mask] .= NaN
        Nm[.!mask] .= Inf
        ηm[.!mask] .= NaN
        rng = Random.Xoshiro(1707)
        control = Random.Xoshiro(1707)
        R = kernel(Ym, Nm, ηm, φ, link, :dunnsmyth, rng, mask)
        @test R isa Matrix{Float64}
        @test size(R) == size(Y)
        @test all(isnan, R[.!mask])
        @test all(isfinite, R[mask])
        for s in axes(Y, 2), t in axes(Y, 1)
            mask[t, s] || continue
            expected = G._bb_residual_cell(Int(Y[t, s]), 0.0, 2, φ[t], link, :dunnsmyth, control)
            @test R[t, s] == expected
        end
        @test rand(rng) == rand(control)
        @test isequal(R, kernel(Ym, Nm, ηm, φ, link, :dunnsmyth, Random.Xoshiro(1707), mask))

        # Entirely unobserved traits and sites are valid for post-fit diagnostics.
        sparsemask = falses(size(Y))
        sparsemask[1, 1] = true
        R = kernel(Y, N, η, [2.0, NaN], link, :pearson, rng, sparsemask)
        @test isfinite(R[1, 1])
        @test all(isnan, R[.!sparsemask])
        emptyrng = Random.Xoshiro(1708)
        R = kernel(fill(NaN, 2, 3), fill(NaN, 2, 3), fill(NaN, 2, 3),
                   fill(NaN, 2), link, :dunnsmyth, emptyrng, falses(2, 3))
        @test all(isnan, R)
        @test rand(emptyrng) == rand(Random.Xoshiro(1708))

        binary = [0 1; 1 0]
        R = kernel(binary, nothing, zeros(2, 2), φ, link, :pearson, rng, nothing)
        @test R ≈ 2 .* binary .- 1
        @test norm(R) ≈ 2.0
    end
end

end # module TestW17ARowMixedBbResidualsGuards
