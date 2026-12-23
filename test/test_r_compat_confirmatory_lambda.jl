using Test
using GLLVModels
using StableRNGs

@testset "confirmatory_lambda (R gllvmTMB parity)" begin
    species = ["A1", "A2", "A3", "B1", "B2", "B3", "C1", "C2", "C3", "C4"]
    group   = vcat(fill("A", 3), fill("B", 3), fill("C", 4))

    @testset "export and zeros-only default" begin
        @test isdefined(GLLVModels, :confirmatory_lambda)
        @test confirmatory_lambda === GLLVModels.confirmatory_lambda

        M = confirmatory_lambda(species, group, 2, (A = 1, B = 2))
        @test M isa Matrix{Float64}
        @test size(M) == (10, 2)

        # Group A: free (NaN) on axis 1, pinned 0.0 on axis 2 (no +1 anchor by default).
        @test all(isnan, M[1:3, 1])
        @test all(==(0.0), M[1:3, 2])

        # Group B: pinned 0.0 on axis 1, free (NaN) on axis 2 (no +1 anchor by default).
        @test all(==(0.0), M[4:6, 1])
        @test all(isnan, M[4:6, 2])

        # Group C (absent from loads_on): free on all axes.
        @test all(isnan, M[7:10, 1])
        @test all(isnan, M[7:10, 2])

        # Explicit anchors = missing matches the default.
        M_explicit = confirmatory_lambda(species, group, 2, (A = 1, B = 2); anchors = missing)
        @test isequal(M, M_explicit)
    end

    @testset "multi-axis group loading" begin
        sp4 = ["A1", "A2", "B1", "B2", "C1", "D1"]
        gr4 = ["A", "A", "B", "B", "C", "D"]
        M = confirmatory_lambda(sp4, gr4, 3, (A = [1, 2], B = (2, 3), C = 1))
        @test size(M) == (6, 3)

        # Group A loads on 1 and 2 -> 0 on 3.
        @test all(isnan, M[1:2, 1:2])
        @test all(==(0.0), M[1:2, 3])

        # Group B loads on 2 and 3 -> 0 on 1.
        @test all(==(0.0), M[3:4, 1])
        @test all(isnan, M[3:4, 2:3])

        # Group C loads on 1 -> 0 on 2 and 3.
        @test isnan(M[5, 1])
        @test M[5, 2] == 0.0 && M[5, 3] == 0.0

        # Group D unlisted -> free on all axes.
        @test all(isnan, M[6, :])

        # UnitRange and repeated axis indices normalize cleanly.
        M_range = confirmatory_lambda(sp4, gr4, 3, (A = 1:2, B = [2, 3, 2], C = [1, 1]))
        @test isequal(M, M_range)
    end

    @testset "loads_on container types and Symbol/missing inputs" begin
        M_nt   = confirmatory_lambda(species, group, 2, (A = 1, B = 2))
        M_dict = confirmatory_lambda(species, group, 2, Dict("A" => 1, "B" => 2))
        M_sdict = confirmatory_lambda(species, group, 2, Dict(:A => 1, :B => 2))
        M_vec  = confirmatory_lambda(species, group, 2, ["A" => 1, "B" => 2])
        M_svec = confirmatory_lambda(species, group, 2, [:A => [1], :B => (2,)])

        @test isequal(M_nt, M_dict)
        @test isequal(M_nt, M_sdict)
        @test isequal(M_nt, M_vec)
        @test isequal(M_nt, M_svec)

        # Symbol species and Symbol/Int/missing group codes.
        sp_sym = Symbol.(species)
        gr_sym = Symbol.(group)
        @test isequal(M_nt, confirmatory_lambda(sp_sym, gr_sym, 2, (A = 1, B = 2)))

        M_int_grp = confirmatory_lambda(["s1", "s2", "s3"], [1, 2, 3], 2,
                                        Dict("1" => 1, "2" => 2))
        @test isnan(M_int_grp[1, 1]) && M_int_grp[1, 2] == 0.0
        @test M_int_grp[2, 1] == 0.0 && isnan(M_int_grp[2, 2])
        @test isnan(M_int_grp[3, 1]) && isnan(M_int_grp[3, 2])

        # Missing entry in `group` never matches any group name and stays free.
        M_miss_grp = confirmatory_lambda(["s1", "s2", "s3"], ["A", "B", missing], 2,
                                         (A = 1, B = 2))
        @test isnan(M_miss_grp[1, 1]) && M_miss_grp[1, 2] == 0.0
        @test M_miss_grp[2, 1] == 0.0 && isnan(M_miss_grp[2, 2])
        @test isnan(M_miss_grp[3, 1]) && isnan(M_miss_grp[3, 2])
    end

    @testset "auto-pick anchors (nothing and :auto) and positional methods" begin
        M_null = confirmatory_lambda(species, group, 2, (A = 1, B = 2); anchors = nothing)
        M_auto = confirmatory_lambda(species, group, 2, (A = 1, B = 2); anchors = :auto)
        @test isequal(M_null, M_auto)

        # Group A anchored at A1 (row 1, col 1 = 1.0); zero on axis 2.
        @test M_auto[1, 1] == 1.0
        @test isnan(M_auto[2, 1]) && isnan(M_auto[3, 1])
        @test all(==(0.0), M_auto[1:3, 2])

        # Group B anchored at B1 (row 4, col 2 = 1.0); zero on axis 1.
        @test all(==(0.0), M_auto[4:6, 1])
        @test M_auto[4, 2] == 1.0
        @test isnan(M_auto[5, 2]) && isnan(M_auto[6, 2])

        # Group C remains free.
        @test all(isnan, M_auto[7:10, :])

        # Positional convenience methods (5-arg and 6-arg).
        @test isequal(M_auto, confirmatory_lambda(species, group, 2, (A = 1, B = 2), :auto))
        @test isequal(M_auto, confirmatory_lambda(species, group, 2, (A = 1, B = 2), nothing,
                                                  ["shade", "drought"]))

        # Lower-triangle skip: group A sits at rows 1:2 and loads on axis 2, so row 1 is
        # ineligible (row 1 < axis 2) and auto-pick selects row 2 (A2).
        M_skip = confirmatory_lambda(["A1", "A2", "B1"], ["A", "A", "B"], 2,
                                     (A = 2, B = 1); anchors = :auto)
        @test M_skip[3, 1] == 1.0
        @test isnan(M_skip[1, 2])
        @test M_skip[2, 2] == 1.0
        @test M_skip[1, 1] == 0.0 && M_skip[2, 1] == 0.0 && M_skip[3, 2] == 0.0

        # Auto-pick respects order in NamedTuple / Vector{Pair} when two groups share an axis.
        M_ord1 = confirmatory_lambda(["A1", "B1", "C1"], ["A", "B", "C"], 2,
                                     ["A" => 1, "B" => 1, "C" => 2]; anchors = :auto)
        @test M_ord1[1, 1] == 1.0 && isnan(M_ord1[2, 1]) && M_ord1[3, 2] == 1.0
        M_ord2 = confirmatory_lambda(["A1", "B1", "C1"], ["A", "B", "C"], 2,
                                     ["B" => 1, "A" => 1, "C" => 2]; anchors = :auto)
        @test isnan(M_ord2[1, 1]) && M_ord2[2, 1] == 1.0 && M_ord2[3, 2] == 1.0

        # Axis with no loaded group stays unanchored under auto-pick.
        M_unloaded = confirmatory_lambda(["A1", "A2", "B1"], ["A", "A", "B"], 2,
                                         (A = 1,); anchors = :auto)
        @test M_unloaded[1, 1] == 1.0 && isnan(M_unloaded[2, 1])
        @test M_unloaded[1, 2] == 0.0 && M_unloaded[2, 2] == 0.0
        @test isnan(M_unloaded[3, 1]) && isnan(M_unloaded[3, 2])

        # Auto-pick errors when every member of the first loaded group sits above row j.
        @test_throws ArgumentError confirmatory_lambda(["A1", "B1", "B2"], ["A", "B", "B"], 2,
                                                       (B = 1, A = 2); anchors = :auto)
    end

    @testset "explicit anchors and skips" begin
        sp6 = ["A1", "A2", "A3", "B1", "B2", "B3"]
        gr6 = vcat(fill("A", 3), fill("B", 3))

        M = confirmatory_lambda(sp6, gr6, 2, (A = 1, B = 2); anchors = ["A2", "B3"])
        @test M[2, 1] == 1.0
        @test isnan(M[1, 1]) && isnan(M[3, 1])
        @test M[6, 2] == 1.0
        @test isnan(M[4, 2]) && isnan(M[5, 2])
        @test all(==(0.0), M[1:3, 2])
        @test all(==(0.0), M[4:6, 1])

        # Symbol anchors match String anchors.
        @test isequal(M, confirmatory_lambda(sp6, gr6, 2, (A = 1, B = 2); anchors = [:A2, :B3]))

        # Skip individual axes with missing, nothing, or "".
        M_skip_miss = confirmatory_lambda(sp6, gr6, 2, (A = 1, B = 2); anchors = [missing, "B2"])
        M_skip_noth = confirmatory_lambda(sp6, gr6, 2, (A = 1, B = 2); anchors = [nothing, "B2"])
        M_skip_empt = confirmatory_lambda(sp6, gr6, 2, (A = 1, B = 2); anchors = ["", "B2"])
        @test isequal(M_skip_miss, M_skip_noth)
        @test isequal(M_skip_miss, M_skip_empt)
        @test all(isnan, M_skip_miss[1:3, 1])
        @test M_skip_miss[5, 2] == 1.0
        @test isnan(M_skip_miss[4, 2]) && isnan(M_skip_miss[6, 2])

        # All-missing vector equals zeros-only default.
        M_zero = confirmatory_lambda(sp6, gr6, 2, (A = 1, B = 2))
        @test isequal(M_zero, confirmatory_lambda(sp6, gr6, 2, (A = 1, B = 2);
                                                  anchors = [missing, missing]))

        # Upper-triangle explicit anchor is rejected (row 1 < axis 2).
        @test_throws ArgumentError confirmatory_lambda(sp6, gr6, 2, (A = 1, B = 2);
                                                       anchors = ["A1", "A1"])
    end

    @testset "axis_labels validation" begin
        M_base = confirmatory_lambda(["A1", "B1"], ["A", "B"], 2, (A = 1, B = 2);
                                     anchors = nothing)
        M_lab = confirmatory_lambda(["A1", "B1"], ["A", "B"], 2, (A = 1, B = 2);
                                    anchors = nothing, axis_labels = ["shade", "drought"])
        @test isequal(M_base, M_lab)

        @test_throws ArgumentError confirmatory_lambda(["A1", "B1"], ["A", "B"], 2,
                                                       (A = 1, B = 2); axis_labels = ["only1"])
        @test_throws ArgumentError confirmatory_lambda(["A1", "B1"], ["A", "B"], 2,
                                                       (A = 1, B = 2);
                                                       axis_labels = ["a", "b", "c"])
        @test_throws ArgumentError confirmatory_lambda(["A1", "B1"], ["A", "B"], 2,
                                                       (A = 1, B = 2); axis_labels = [1, 2])
    end

    @testset "unmatched group warning" begin
        M = @test_logs (:warn, r"Ghost") confirmatory_lambda(
            ["A1", "A2", "B1", "B2"], ["A", "A", "B", "B"], 2, (A = 1, Ghost = 2))
        @test all(isnan, M[1:2, 1]) && all(==(0.0), M[1:2, 2])
        @test all(isnan, M[3:4, :])
    end

    @testset "validation errors" begin
        sp2 = ["A1", "B1"]
        gr2 = ["A", "B"]

        # Empty / invalid / duplicate species
        @test_throws ArgumentError confirmatory_lambda(String[], String[], 2, (A = 1,))
        @test_throws ArgumentError confirmatory_lambda([1, 2], gr2, 2, (A = 1, B = 2))
        @test_throws ArgumentError confirmatory_lambda(["A1", "A1"], ["A", "A"], 2, (A = 1,))
        @test_throws ArgumentError confirmatory_lambda(Any[:A1, "A1"], ["A", "A"], 2, (A = 1,))

        # Length mismatch between species and group
        @test_throws ArgumentError confirmatory_lambda(sp2, ["A", "B", "C"], 2, (A = 1, B = 2))

        # Invalid d (d < 1 or Bool)
        @test_throws ArgumentError confirmatory_lambda(sp2, gr2, 0, (A = 1,))
        @test_throws ArgumentError confirmatory_lambda(sp2, gr2, -2, (A = 1,))
        @test_throws ArgumentError confirmatory_lambda(sp2, gr2, true, (A = 1,))
        @test_throws ArgumentError confirmatory_lambda(sp2, gr2, false, (A = 1,))

        # Invalid loads_on structure, empty, unnamed, or duplicate keys
        @test_throws ArgumentError confirmatory_lambda(sp2, gr2, 2, [1, 2])
        @test_throws ArgumentError confirmatory_lambda(sp2, gr2, 2, 1)
        @test_throws ArgumentError confirmatory_lambda(sp2, gr2, 2, (;))
        @test_throws ArgumentError confirmatory_lambda(sp2, gr2, 2, Dict{String, Int}())
        @test_throws ArgumentError confirmatory_lambda(sp2, gr2, 2, Pair{String, Int}[])
        @test_throws ArgumentError confirmatory_lambda(sp2, gr2, 2, Dict("" => 1))
        @test_throws ArgumentError confirmatory_lambda(sp2, gr2, 2, ["A" => 1, "A" => 2])
        @test_throws ArgumentError confirmatory_lambda(sp2, gr2, 2, Dict(1 => 1))

        # Invalid axis indices
        @test_throws ArgumentError confirmatory_lambda(sp2, gr2, 2, (A = 1, B = 99))
        @test_throws ArgumentError confirmatory_lambda(sp2, gr2, 2, (A = 0, B = 2))
        @test_throws ArgumentError confirmatory_lambda(sp2, gr2, 2, (A = -1, B = 2))
        @test_throws ArgumentError confirmatory_lambda(sp2, gr2, 2, (A = [1, 3], B = 2))
        @test_throws ArgumentError confirmatory_lambda(sp2, gr2, 2, (A = Int[], B = 2))
        @test_throws ArgumentError confirmatory_lambda(sp2, gr2, 2, (A = 1.5, B = 2))
        @test_throws ArgumentError confirmatory_lambda(sp2, gr2, 2, (A = true, B = 2))

        # Bad anchors length, type, or unknown species
        @test_throws ArgumentError confirmatory_lambda(sp2, gr2, 2, (A = 1, B = 2);
                                                       anchors = ["A1"])
        @test_throws ArgumentError confirmatory_lambda(sp2, gr2, 2, (A = 1, B = 2);
                                                       anchors = ["A1", "B1", "A1"])
        @test_throws ArgumentError confirmatory_lambda(sp2, gr2, 2, (A = 1, B = 2);
                                                       anchors = "A1")
        @test_throws ArgumentError confirmatory_lambda(sp2, gr2, 2, (A = 1, B = 2);
                                                       anchors = :invalid)
        @test_throws ArgumentError confirmatory_lambda(sp2, gr2, 2, (A = 1, B = 2);
                                                       anchors = [1, "B1"])
        @test_throws ArgumentError confirmatory_lambda(sp2, gr2, 2, (A = 1, B = 2);
                                                       anchors = ["ZZZ", "B1"])
    end

    @testset "end-to-end fit_gllvm(Y; K=2, lambda_constraint=M) smoke test" begin
        rng = StableRNG(20260527)
        p, n, K = length(species), 80, 2
        Λ_true = zeros(Float64, p, K)
        Λ_true[1:3, 1] .= [1.0, 0.9, 0.8]
        Λ_true[4:6, 2] .= [1.0, 0.85, 0.75]
        Λ_true[7:10, 1] .= [0.5, -0.4, 0.6, -0.5]
        Λ_true[7:10, 2] .= [-0.5, 0.6, 0.4, -0.4]
        Z = randn(rng, K, n)
        Y = Λ_true * Z .+ 0.5 .* randn(rng, p, n)

        # Zeros-only confirmatory fit
        M0 = confirmatory_lambda(species, group, K, (A = 1, B = 2))
        fit0 = fit_gllvm(Y; K = K, lambda_constraint = M0)
        @test fit0 isa GllvmFit
        @test fit0.converged
        @test isfinite(fit0.logLik)
        @test all(==(0.0), fit0.pars.Λ[1:3, 2])
        @test all(==(0.0), fit0.pars.Λ[4:6, 1])
        @test fit0.pars.lambda_constraint !== nothing

        # Auto-anchored confirmatory fit
        M1 = confirmatory_lambda(species, group, K, (A = 1, B = 2); anchors = :auto)
        fit1 = fit_gllvm(Y; K = K, lambda_constraint = M1)
        @test fit1 isa GllvmFit
        @test fit1.converged
        @test isfinite(fit1.logLik)
        @test fit1.pars.Λ[1, 1] == 1.0
        @test fit1.pars.Λ[4, 2] == 1.0
        @test all(==(0.0), fit1.pars.Λ[1:3, 2])
        @test all(==(0.0), fit1.pars.Λ[4:6, 1])
        @test fit1.logLik <= fit0.logLik + 1e-6

        # Matches direct fit_gaussian_gllvm with the same constraint matrix
        fit1_direct = fit_gaussian_gllvm(Y; K = K, lambda_constraint = M1)
        @test fit1_direct.logLik == fit1.logLik
        @test fit1_direct.pars.Λ == fit1.pars.Λ
    end
end
