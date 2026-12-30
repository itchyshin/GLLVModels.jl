using Test, GLLVModels, Random, Distributions

function _roweffect_nb1_refuse_1238_poisson_Y()
    rng = MersenneTwister(1)
    return rand(rng, Poisson(4.0), 6, 40)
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
    @test occursin("NB1", err.msg) || occursin("NegativeBinomial", err.msg)
end

@testset "row routes refuse NB1() before fitting" begin
    Y = _roweffect_nb1_refuse_1238_poisson_Y()
    for (lab, f) in (
        "fit_roweffect_gllvm" => () -> fit_roweffect_gllvm(Y; family = GLLVModels.NB1(), K = 1),
        "fit_row_random_gllvm" => () -> fit_row_random_gllvm(Y; family = GLLVModels.NB1(), K = 1),
    )
        _roweffect_nb1_refuse_1238_assert_throws(f, lab)
    end
end