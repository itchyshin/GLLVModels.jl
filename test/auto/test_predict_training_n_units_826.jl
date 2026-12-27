using GLLVModels, Test, Random, Distributions

# Issue #826: fits without a stored offset keep the training unit count so
# predict(...; modes = :training) can refuse the wrong column count.
# Auto-discovered by test/runtests.jl.

const _826_P, _826_N = 4, 30
const _826_RNG = MersenneTwister(826)

function _826_poisson_training_Y(rng, p, n)
    return [rand(rng, Poisson(3)) for _ in 1:p, _ in 1:n]
end

function _826_training_n_units_mismatch_msg(err, p, n)
    return err isa ArgumentError &&
        occursin("training data", err.msg) &&
        occursin("$p×$n", err.msg)
end

@testset "predict modes = :training training n_units (#826)" begin
    Y = _826_poisson_training_Y(_826_RNG, _826_P, _826_N)
    f = fit_gllvm(Y; family = Poisson(), K = 1)
    @test f.offset === nothing
    @test f.n_units == _826_N
    @test_throws ArgumentError predict(f, Y[:, 1:(_826_N ÷ 2)]; type = :link, modes = :training)
    err = try
        predict(f, Y[:, 1:(_826_N ÷ 2)]; type = :link, modes = :training)
    catch e
        e
    end
    @test _826_training_n_units_mismatch_msg(err, _826_P, _826_N)

    fg = fit_nb_gllvm_grouped(Y; K = 1, group = 1:_826_P)
    @test fg.offset === nothing
    @test fg.n_units == _826_N
    @test_throws ArgumentError predict(fg, Y[:, 1:5]; type = :link, modes = :training)
end