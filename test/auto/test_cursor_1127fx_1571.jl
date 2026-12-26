# #1571: weights that are zero at every observed cell left the Poisson fit at its start values
# with loglik 0 and `converged = true`. They are now refused. A call with no observed cell at
# all keeps the older message, which names the trait.
using Test, GLLVModels, Distributions, Random

@testset "all-zero Poisson weights are refused (#1571)" begin
    rng = MersenneTwister(1127)
    p, n = 5, 12
    Y = rand(rng, 1:3, p, n)
    msg(f) = try; f(); ""; catch e; e isa ArgumentError ? e.msg : string(typeof(e)); end
    zero_msg = "observation weights are zero at every observed cell"

    for w in (0, zeros(n), zeros(p, n), zeros(1, n), zeros(p, 1))
        @test occursin(zero_msg, msg(() -> fit_gllvm(Y; family = Poisson(), K = 1, weights = w, iterations = 40)))
    end
    @test occursin("fit_poisson_gllvm: " * zero_msg, msg(() -> fit_poisson_gllvm(Y; K = 1, weights = zeros(n))))
    # the only positive weight sits at a masked cell
    M = trues(p, n); M[2, 3] = false
    W = zeros(p, n); W[2, 3] = 1.0
    @test occursin(zero_msg, msg(() -> fit_gllvm(Y; family = Poisson(), K = 1, weights = W, mask = M)))

    # no observed cell: the message is about the trait, not the weights, with or without weights
    M0 = falses(p, n); Ym = Matrix{Union{Missing,Int}}(missing, p, n)
    for w in (zeros(n), ones(n), nothing)
        m = msg(() -> fit_gllvm(Y; family = Poisson(), K = 1, weights = w, mask = M0))
        @test occursin("has no observed cell", m) && !occursin("weights are zero", m)
    end
    m = msg(() -> fit_gllvm(Ym; family = Poisson(), K = 1, weights = zeros(n)))
    @test occursin("has no observed cell", m) && !occursin("weights are zero", m)

    # one positive weight is enough for the check, and unit weights still fit as before
    @test GLLVModels._normalize_weights([1.0; zeros(n - 1)], p, n)[:, 1] == ones(p)
    f1 = fit_gllvm(Y; family = Poisson(), K = 1, weights = ones(n), iterations = 40)
    @test isfinite(f1.loglik) && f1.loglik < 0
end
