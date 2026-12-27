# simulate_unit_trait(; r_compat): the default output is unchanged, and r_compat = true follows
# gllvmTMB's simulate_unit_trait (refs #1649).
using GLLVModels, Test, Random, LinearAlgebra, StableRNGs, TOML

# Hands out a fixed list of standard normals, so that R's own draws can be replayed.
mutable struct ReplayRNG <: Random.AbstractRNG
    z::Vector{Float64}
    i::Int
end
Random.randn(r::ReplayRNG, ::Type{Float64}) = r.z[r.i += 1]

# The body of simulate_unit_trait on main at 7fe716a60, kept as the reference for the default output.
function _unit_trait_main_7fe716a60(rng; n_units, n_obs_per_unit, n_traits, K_B, K_W)
    ΛB = 0.7 .* randn(rng, n_traits, K_B)
    ΛW = 0.5 .* randn(rng, n_traits, K_W)
    LB = GLLVModels._psd_sqrt_factor(ΛB * ΛB' + Diagonal(fill(0.5, n_traits)))
    LW = GLLVModels._psd_sqrt_factor(ΛW * ΛW' + Diagonal(fill(0.5, n_traits) .+ 0.5))
    Y = Matrix{Float64}(undef, n_traits, n_units * n_obs_per_unit)
    col = 0
    for u in 1:n_units
        b_u = LB * randn(rng, n_traits)
        for _ in 1:n_obs_per_unit
            col += 1
            Y[:, col] = zeros(n_traits) .+ b_u .+ LW * randn(rng, n_traits)
        end
    end
    return Y
end

@testset "simulate_unit_trait r_compat (#1649)" begin
    @testset "default output is unchanged" begin
        # Numbers recorded from main at 7fe716a60 with StableRNG(11). One trait, so that they do not
        # depend on the signs LAPACK gives to eigenvectors.
        rng = StableRNG(11)
        s = simulate_unit_trait(rng; n_units = 2, n_obs_per_unit = 2, n_traits = 1, K_B = 2, K_W = 2)
        @test s.Y ≈ [-3.042918876904222 -0.13526056044640386 -0.004973415134120668 1.4569571299602313] rtol = 1e-13
        @test s.truth.Lambda_B ≈ [0.5724829223237681 0.7662006166340151] rtol = 1e-13
        @test s.truth.Lambda_W ≈ [0.8267104994862791 -0.8262611907918532] rtol = 1e-13
        @test rand(rng, UInt64) == 0x80f3c3fbafb7e4de      # same number of draws taken
        @test s.truth.alpha == [0.0] && s.truth.psi_B == [0.5] && s.truth.psi_W == [1.0]
        @test keys(s) == (:Y, :individual, :truth)
        @test keys(s.truth) == (:alpha, :Lambda_B, :Lambda_W, :psi_B, :psi_W, :sigma2_eps, :Sigma_B, :Sigma_W)

        # Bit for bit against main's code, for several shapes.
        for (U, O, T, KB, KW) in ((50, 3, 5, 1, 1), (4, 3, 4, 2, 2), (10, 1, 3, 1, 2))
            kw = (; n_units = U, n_obs_per_unit = O, n_traits = T, K_B = KB, K_W = KW)
            @test simulate_unit_trait(StableRNG(5); kw...).Y == _unit_trait_main_7fe716a60(StableRNG(5); kw...)
            @test simulate_unit_trait(StableRNG(5); kw..., r_compat = false).Y ==
                  simulate_unit_trait(StableRNG(5); kw...).Y
        end
        @test_throws ArgumentError simulate_unit_trait(; psi_B = 0.3)      # one number: r_compat only
    end

    @testset "r_compat = true gives R's output when it is fed R's normal draws" begin
        fx = TOML.parsefile(joinpath(@__DIR__, "..", "fixtures", "simulate_unit_trait_r_compat_1649.toml"))
        for case in ("all_null", "lambda_b_psi_w_scalar", "everything")
            f = fx[case]
            T = f["n_traits"]
            mat(x) = reshape(Float64.(x), T, :)
            kw = Dict{Symbol, Any}(:n_units => f["n_units"], :n_obs_per_unit => f["n_obs_per_unit"],
                                   :n_traits => T, :sigma2_eps => f["sigma2_eps"])
            haskey(f, "alpha") && (kw[:alpha] = Float64.(f["alpha"]))
            for k in ("Lambda_B", "Lambda_W")
                haskey(f, k) && (kw[Symbol(k)] = mat(f[k]))
            end
            for k in ("psi_B", "psi_W")
                haskey(f, k) && (kw[Symbol(k)] = length(f[k]) == 1 ? f[k][1] : Float64.(f[k]))
            end
            rng = ReplayRNG(Float64.(f["z"]), 0)
            s = simulate_unit_trait(rng; kw..., r_compat = true)
            @test rng.i == length(rng.z)                                   # every R draw used, none extra
            @test collect(string.(keys(s.data))) == f["columns"]
            @test s.data.value ≈ Float64.(f["value"]) atol = 1e-12
            for k in ("unit", "observation", "trait", "unit_observation")
                @test getproperty(s.data, Symbol(k)) == f[k]
            end
            @test keys(s.truth) == (:alpha, :Lambda_B, :Lambda_W, :psi_B, :psi_W, :sigma2_eps)
            @test s.truth.sigma2_eps == f["sigma2_eps"]
            for k in ("alpha", "Lambda_B", "Lambda_W", "psi_B", "psi_W")
                got = getproperty(s.truth, Symbol(k))
                if haskey(f, "truth_" * k)
                    @test vec(got) ≈ Float64.(f["truth_" * k]) atol = 1e-15
                else
                    @test got === nothing                                  # NULL in R
                end
            end
        end
    end

    @testset "r_compat = true: ordinary random numbers and argument checks" begin
        a = simulate_unit_trait(MersenneTwister(1); n_units = 6, n_traits = 3, psi_W = 0.3, r_compat = true)
        b = simulate_unit_trait(MersenneTwister(1); n_units = 6, n_traits = 3, psi_W = 0.3, r_compat = true)
        @test a.data.value == b.data.value
        Y = reshape(a.data.value, 3, :)                                    # the documented reshape
        i = findfirst((a.data.unit .== 4) .& (a.data.observation .== 2) .& (a.data.trait .== "trait_3"))
        @test Y[3, (4 - 1) * 3 + 2] == a.data.value[i]
        r(; kw...) = simulate_unit_trait(; n_traits = 3, r_compat = true, kw...)
        @test_throws ArgumentError r(alpha = [1.0, 2.0])
        @test_throws ArgumentError r(Lambda_B = ones(2, 1))
        @test_throws ArgumentError r(K_B = 2)
        @test_throws ArgumentError r(Lambda_W = ones(3, 2), K_W = 3)
        @test_throws ArgumentError r(psi_B = -0.1)
        @test_throws ArgumentError r(psi_W = Float64[])
        @test_throws ArgumentError r(sigma2_eps = -1.0)
        @test_throws ArgumentError r(n_units = 0)
    end
end
