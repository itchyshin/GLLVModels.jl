using Test
using GLLVModels
using LinearAlgebra
using SparseArrays
using StableRNGs

# The public fit_gllvm route hands residual_mode to the joint phylogenetic and grouping fitter.
@testset "fit_gllvm forwards residual_mode to the joint grouping route (#1279)" begin
    Q = sparse(Matrix{Float64}(I, 3, 3))
    phy = PrecisionPhy(findnz(Q)..., 3, 3, ["t1", "t2", "t3"], 0.0, 1.0, collect(1:3))
    Y = [0.4 -0.2 0.9 0.1 -0.6 0.3; -0.5 0.8 0.2 -0.1 0.6 -0.9]
    common = (; phylo = phy, species_id = [1, 2, 3, 1, 2, 3], unit = [1, 1, 2, 2, 3, 3],
        grouping = [GroupingTerm(:unit; mode = :indep, common = false)], iterations = 0)

    default = fit_gllvm(Y; common...)
    trait = fit_gllvm(Y; common..., residual_mode = :trait)
    shared = fit_gllvm(Y; common..., residual_mode = :shared)

    @test default.residual_mode === :trait
    @test default.parameters == trait.parameters
    @test default.loglik === trait.loglik
    @test shared.residual_mode === :shared
    @test length(shared.parameters) == length(default.parameters) - 1
    @test allequal(shared.residual_variance)
    @test_throws ArgumentError fit_gllvm(Y; common..., residual_mode = :pooled)
end

# 48 species in 8 clades, 3 observations each, 24 crossed units: every component is identified.
@testset "intervals and standard errors of a :shared joint fit (#1279)" begin
    rng = StableRNG(1279)
    m, reps, p, units = 48, 3, 2, 24
    A = [i == j ? 1.0 : (cld(i, 6) == cld(j, 6) ? 0.5 : 0.0) for i in 1:m, j in 1:m]
    Q = sparse(round.(inv(A); digits = 12))
    labels = ["t$i" for i in 1:m]
    phy = PrecisionPhy(findnz(Q)..., m, m, labels, logdet(cholesky(Symmetric(Matrix(Q)))), 1.0, collect(1:m))
    species_id = repeat(1:m, reps)
    unit = [mod1(5 * i + 7 * r, units) for r in 1:reps for i in 1:m]
    n = m * reps
    g = cholesky(Symmetric(A)).L * randn(rng, m)
    b = [0.7, 0.6] .* randn(rng, p, units)
    Y = [0.3, -0.2] .+ [1.0, 0.8] .* g[species_id]' .+ b[:, unit] .+ 0.6 .* randn(rng, p, n)
    fit = fit_gllvm(Y; phylo = phy, species_id = species_id, unit = unit,
        grouping = [GroupingTerm(:unit; mode = :indep, common = false)], residual_mode = :shared)
    @test fit.converged

    result = joint_phylo_grouped_intervals(fit)
    @test result.status === :available
    @test all(row -> row.status === :available, result.intervals)
    @test all(row -> isfinite(row.lower) && isfinite(row.upper) &&
        row.lower < row.estimate < row.upper, result.intervals)
    rows = [row for row in result.intervals if startswith(row.name, "residual_var_shared")]
    @test length(rows) == p
    @test all(row -> row.estimate ≈ fit.residual_variance[1], rows)
    @test all(row -> row.lower ≈ rows[1].lower && row.upper ≈ rows[1].upper, rows)

    # stderror rebuilds the objective on its own path; both must give the same fixed-effect errors.
    beta_rows = [row for row in result.intervals if startswith(row.name, "beta[")]
    @test stderror(fit) ≈ [row.se_transformed for row in beta_rows] rtol = 1e-6
end
