using Test, GLLVModels, Random, Distributions

function _roweffect_nb1_refuse_1238_positive_Y()
    rng = MersenneTwister(1)
    return 0.5 .+ rand(rng, Exponential(2.0), 6, 40)
end

function _roweffect_nb1_refuse_1238_assert_throws(f, lab::AbstractString)
    err = try
        f()
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin(lab, err.msg)
    @test occursin("NB1", err.msg) && occursin("NegativeBinomial", err.msg)
end

# NB1() is now supported on both row routes (tested in test_roweffect_nb1_1238.jl);
# unsupported families outside the row-route set are still refused before fitting.
@testset "row routes refuse unsupported families before fitting" begin
    Y = _roweffect_nb1_refuse_1238_positive_Y()
    for (lab, f) in (
        "fit_roweffect_gllvm" => () -> fit_roweffect_gllvm(Y; family = Exponential(), K = 1),
        "fit_row_random_gllvm" => () -> fit_row_random_gllvm(Y; family = Exponential(), K = 1),
    )
        _roweffect_nb1_refuse_1238_assert_throws(f, lab)
    end
end