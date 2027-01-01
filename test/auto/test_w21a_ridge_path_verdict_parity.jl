module TestW21ARidgePathVerdictParity

using Test, Random, GLLVModels
using GLLVModels: _ridge_path_verdict, ridge_path_verdict

@testset "W21A ridge path verdict parity" begin
    @testset "signed boundary and stable ordering" begin
        v = _ridge_path_verdict([Inf, 8, 1, Inf], [12, 10, 20, 3])
        @test v == (verdict = "penalty-determined", mode = "boundary",
                    tau1 = 8.0, tau2 = Inf, v1 = 10.0, v2 = 12.0,
                    statistic = 0.2, inf_unconverged = false)
        for y in (0, 5, 10, 11)
            v = _ridge_path_verdict([1, Inf], [10, y])
            @test v.verdict == "interior"
            @test v.statistic == (y - 10) / 10
        end
        @test _ridge_path_verdict([1, Inf], [10, 12]; boundary_rel_thresh = 0.2).verdict == "interior"
        @test _ridge_path_verdict([1, Inf], [0, 1]).statistic == 1 / eps()
        @test _ridge_path_verdict([1, Inf], [0, 0]).statistic == 0
        v = _ridge_path_verdict([1, Inf, Inf], [1, 3, 1]; convergence = [0, 1, 0])
        @test v.inf_unconverged && v.mode == "boundary" && v.v2 == 1
    end

    @testset "elasticity and missing evidence" begin
        for code in (missing, 1, 2)
            v = _ridge_path_verdict([4, Inf, 1, 2], [4, 0, 100, 2];
                                    convergence = [0, code, 0, 0])
            @test v.inf_unconverged
            @test v.mode == "elasticity" && v.verdict == "penalty-determined"
            @test (v.tau1, v.tau2) == (2, 4)
            @test v.statistic ≈ 1
        end
        # R filters nonzero convergence only at Inf.
        v = _ridge_path_verdict([1, 2], [2, 1]; convergence = [0, 1])
        @test v.verdict == "interior" && v.statistic == -1
        @test _ridge_path_verdict([1, 2], [1, 2]; elasticity_thresh = 1).verdict == "interior"
        @test _ridge_path_verdict([1, 2], [0, 1]).statistic ≈ -log(eps()) / log(2)
        for t in (Float64[], [1], [Inf], [1, 2, 2], [NaN, 1], [missing, 1])
            @test _ridge_path_verdict(t, ones(length(t))) ==
                (verdict = "insufficient", mode = "none", inf_unconverged = false)
        end
        for x in (NaN, missing)
            v = _ridge_path_verdict([1, 2, Inf], [1, 1, x]; convergence = [0, 0, missing])
            @test !v.inf_unconverged && v.mode == "elasticity" && v.statistic == 0
        end
        for t in ([1, 2], [1, Inf])
            v = _ridge_path_verdict(t, [1, Inf])
            @test v.verdict == "interior" && isinf(v.statistic)
        end
        @test_throws ArgumentError _ridge_path_verdict([1], [1, 2])
        @test_throws ArgumentError _ridge_path_verdict([1], [1]; convergence = [1, 2])
    end

    @testset "per-trait table and thresholds" begin
        blank = fill(missing, 9)
        path = GllvmRidgePath(repeat([1, 2, Inf]; inner = 3), repeat(["z", "a", "b"], 3),
            [1, 2, missing, 2, 1, 1, 3, 9, 8], blank, blank,
            [0, 0, missing, 0, 0, 0, 0, 1, 1], blank)
        rows = ridge_path_verdict(path)
        @test getproperty.(rows, :trait) == ["z", "a", "b"]
        @test getproperty.(rows, :verdict) == ["penalty-determined", "interior", "insufficient"]
        @test ridge_path_verdict(path; boundary_rel_thresh = 0.5)[1].verdict == "interior"
        @test sprint(show, path) == "GllvmRidgePath(9 rows, 3 traits)"
        out = sprint(show, MIME"text/plain"(), path)
        @test split(split(out, '\n')[2]) == string.(collect(fieldnames(GllvmRidgePath)))
        @test occursin("z: penalty-determined (moves toward boundary) [tau 2 -> Inf: max|loading| 2.000 -> 3.000, relative change to Inf 50.0%]", out)
        @test occursin("log-log elasticity -1.000] The tau = Inf refit did not converge.", out)
        @test occursin("b: insufficient finite-tau evidence to classify. The tau = Inf refit did not converge.", out)
        for x in (0, -1, Inf, -Inf, NaN, true, missing, nothing, [1], "1")
            @test_throws ArgumentError _ridge_path_verdict([], []; elasticity_thresh = x)
            @test_throws ArgumentError _ridge_path_verdict([], []; boundary_rel_thresh = x)
            @test_throws ArgumentError ridge_path_verdict(path; elasticity_thresh = x)
            @test_throws ArgumentError ridge_path_verdict(path; boundary_rel_thresh = x)
        end
    end

    @testset "grid, labels and fit failures" begin
        y = randn(Random.Xoshiro(1226), 3, 16)
        for tau in (Float64[], [false], [-Inf], [NaN], [0], [-1], [big"1e500"], [big"1e-500"])
            @test_throws ArgumentError ridge_path(y; K = 1, tau)
        end
        for trait_names in (["a"], "abc")
            @test_throws ArgumentError ridge_path(y; K = 1, trait_names)
        end
        # Repeated or missing names ran before and stay accepted; only the
        # per-trait classification needs distinct names.
        for trait_names in (["a", "a", "b"], ["a", missing, missing])
            dup = ridge_path(y; K = 1, tau = [1.0], trait_names)
            @test length(dup.trait) == 3
            @test_throws ArgumentError ridge_path_verdict(dup)
            @test occursin("trait names repeat", sprint(show, MIME"text/plain"(), dup))
        end
        # Any collection of p distinct names is accepted, including a generator.
        gen = ridge_path(y; K = 1, tau = [1.0], trait_names = ("s$i" for i in 1:3))
        @test gen.trait == ["s1", "s2", "s3"]
        @test_throws ArgumentError ridge_path(y[1:0, :]; K = 1)
        @test_throws ArgumentError ridge_path(y; K = 1, loading_ridge = Inf)
        path = ridge_path(y; K = 0, tau = [Inf, 1], trait_names = (:c, :b, :a))
        @test path.tau == [1, 1, 1, Inf, Inf, Inf]
        @test path.trait == repeat(["c", "b", "a"], 2)
        @test all(e -> occursin("K must lie", e), path.fit_error)
        for col in (path.max_loading, path.communality, path.logLik_at_map, path.convergence)
            @test all(ismissing, col)
        end
        @test all(v -> v.verdict == "insufficient" && !v.inf_unconverged, ridge_path_verdict(path))
        @test occursin("K must lie", sprint(show, MIME"text/plain"(), path))
    end
end

end
