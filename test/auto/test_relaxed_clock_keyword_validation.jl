using GLLVModels, Test, Random

# fit_relaxed_clock took its variance keywords unchecked. `fix_τ² = 0`, `fix_σ²_eps = 0`,
# `fix_σ²_eps = NaN` and `μ_init = NaN` ran all `max_iter` iterations and returned a fit whose
# every rate, μ and σ²_eps was NaN (no error; only `converged = false`). Negative values surfaced
# as a `DomainError` from `log` (`fix_τ² < 0`, `τ²_floor < 0`) or a `PosDefException` from the
# E-step Cholesky (`fix_σ²_eps < 0`, `σ²_eps_init < 0`). Each is now an ArgumentError.

@testset "fit_relaxed_clock validates its variance keywords" begin
    phy = edge_phy("(((A:0.2,B:0.2):0.2,(C:0.2,D:0.2):0.2):0.2,((E:0.2,F:0.2):0.2,(G:0.2,H:0.2):0.2):0.2);")
    y, _, _ = simulate_relaxed_bm(phy, fill(1.0, phy.n_edges), 0.05, 20; rng = MersenneTwister(1))

    msg(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : rethrow() end

    for bad in (0.0, -1.0, NaN)
        @test occursin("fix_τ² must be positive", msg(() -> fit_relaxed_clock(phy, y; fix_τ² = bad)))
    end
    for bad in (0.0, -0.5, NaN, Inf)
        @test occursin("fix_σ²_eps must be positive and finite",
                       msg(() -> fit_relaxed_clock(phy, y; fix_σ²_eps = bad)))
        @test occursin("σ²_eps_init must be positive and finite",
                       msg(() -> fit_relaxed_clock(phy, y; σ²_eps_init = bad)))
    end
    for bad in (NaN, Inf, -Inf)
        @test occursin("μ_init must be finite", msg(() -> fit_relaxed_clock(phy, y; μ_init = bad)))
    end
    for bad in (0.0, -1.0, NaN, Inf)
        @test occursin("τ²_floor must be positive and finite",
                       msg(() -> fit_relaxed_clock(phy, y; τ²_floor = bad)))
    end
    @test occursin("at least one replicate column",
                   msg(() -> fit_relaxed_clock(phy, zeros(phy.n_leaves, 0))))

    # valid values, including the ones at the edge of the admitted range, still fit
    for kw in ((; fix_τ² = 0.3), (; fix_τ² = Inf), (; fix_σ²_eps = 1e-12), (; σ²_eps_init = 0.2),
               (; μ_init = -1.0), (; τ²_floor = 1e-6), (; fix_τ² = 0.3, fix_σ²_eps = 0.05))
        f = fit_relaxed_clock(phy, y; max_iter = 20, kw...)
        @test all(isfinite, f.σ²_e)
        @test isfinite(f.μ) && isfinite(f.σ²_eps)
    end
    # integer-valued keywords are accepted as before
    f = fit_relaxed_clock(phy, y; max_iter = 20, fix_τ² = 1, μ_init = 0)
    @test all(isfinite, f.σ²_e)
end
