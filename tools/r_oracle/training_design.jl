using DelimitedFiles, GLLVModels, Test
using StatsModels: termvars

gaussian_path, diagonal_path, binomial_path, poisson_path, out = ARGS
gaussian = readdlm(gaussian_path, ',', Float64; skipstart = 1)
diag = readdlm(diagonal_path, ',', Float64; skipstart = 1)
bdata = readdlm(binomial_path, ',', Any; skipstart = 1)
pdata = readdlm(poisson_path, ',', Any; skipstart = 1)

@testset "Training design and residual degrees of freedom" begin
    id = Int.(gaussian[:, 1])
    base = (id = id, a = gaussian[:, 2], b = gaussian[:, 3], c = gaussian[:, 4])
    formula = :(responses(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = false))
    complete = gllvm(formula, base; unit = :id)
    a = Union{Missing,Float64}[iszero(mod(i, 6)) ? missing : val for (i, val) in zip(id, base.a)]
    masked = gllvm(formula, merge(base, (; a)); unit = :id)
    unique_formula = :(responses(a, b, c, d) ~ 1 + latent(1 | id, d = 1, unique = true))
    unique_table = (id = Int.(diag[:, 1]), a = diag[:, 2], b = diag[:, 3],
                    c = diag[:, 4], d = diag[:, 5])
    diagonal = gllvm(unique_formula, unique_table; unit = :id)

    @test dof_residual === GLLVModels.StatsAPI.dof_residual
    @test modelmatrix === GLLVModels.StatsAPI.modelmatrix
    for (name, object) in (("complete", complete), ("masked", masked), ("diagonal", diagonal))
        @test object.fit.converged
        reference, headers = readdlm(joinpath(out, "$name-matrix.csv"), ',', Float64; header = true)
        frame, _ = readdlm(joinpath(out, "$name-frame.csv"), ',', Any; header = true)
        metrics, _ = readdlm(joinpath(out, "$name-metrics.csv"), ',', Float64; header = true)
        X = modelmatrix(object)
        @test vec(headers) == "trait" .* object.traits
        @test X == reference
        observed = vec(.!ismissing.(object.responses))
        @test repeat(object.traits, length(object.units))[observed] == frame[:, 2]
        @test Float64.(vec(object.responses)[observed]) ≈ Float64.(frame[:, 1])
        measured = modelframe(object)
        @test measured.value ≈ Float64.(frame[:, 1])
        @test measured.response == frame[:, 2]
        @test termvars(terms(object).rhs) == [:response]
        @test size(X, 1) == nobs(object) == metrics[1, 1]
        @test dof(object) == metrics[1, 2]
        @test dof_residual(object) == metrics[1, 3]
        @test dof_residual(object.fit, object.responses) == metrics[1, 3]
        X[1] = -100
        @test modelmatrix(object) == reference
    end
    @test dof_residual(masked.fit) == dof_residual(masked)

    b = (unit = Int.(bdata[:, 1]), response = String.(bdata[:, 2]), value = Int.(bdata[:, 3]))
    Y = reshape(b.value, 3, :)
    N = reshape(Int.(bdata[:, 5]), size(Y))
    bfit = gllvm(@formula(value ~ 1), b; unit = :unit, response = :response,
                 family = GLLVModels.Binomial(), K = 1, N)
    @test bfit.converged
    @test dof_residual(bfit, Y) == parse(Int, strip(read(joinpath(out, "binomial-df.txt"), String)))
    @test_throws DimensionMismatch dof_residual(bfit, Y; mask = trues(1, 1))
    b_va = GLLVModels.fit_binomial_gllvm_va(Y; N, K = 1, iterations = 5)
    @test typeof(b_va) === typeof(bfit)
    @test_throws r"requires a retained likelihood-fitting record" dof_residual(b_va, Y)

    pY = reshape(Int.(pdata[:, 3]), 4, :)
    weights = [(0.5, 0.85, 1.4, 2.1)[1 + mod(unit, 4)] for unit in axes(pY, 2)]
    unweighted = fit_poisson_gllvm(pY; K = 1)
    @test unweighted.converged
    @test dof_residual(unweighted, pY) == 392
    w = fit_poisson_gllvm(pY; K = 1, weights)
    @test w.converged
    @test_throws r"the log-likelihood is undefined" dof_residual(w)
    @test_throws r"the log-likelihood is undefined" dof_residual(w, pY)
    p_va = GLLVModels.fit_poisson_gllvm_va(pY; K = 1, iterations = 5)
    @test typeof(p_va) === typeof(w)
    @test_throws r"requires a retained likelihood-fitting record" dof_residual(p_va, pY)
end
