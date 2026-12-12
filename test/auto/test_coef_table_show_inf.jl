using Test, GLLVModels

# The GllvmCoefTable printout keeps an infinite value (an Inf SE or an unbounded
# Wald interval end) distinct from NaN (an undefined z or p).
@testset "coef_table show: Inf is printed as Inf, not NaN" begin
    ct = GLLVModels.GllvmCoefTable(["a", "b"], [0.5, 1.0], [0.25, Inf],
                                   [2.0, NaN], [0.0455, NaN],
                                   [0.01, -Inf], [0.99, Inf])
    str = sprint(show, MIME("text/plain"), ct)
    row_b = only(filter(l -> startswith(strip(l), "b "), split(str, '\n')))
    cells = split(strip(row_b))
    @test cells == ["b", "1", "Inf", "NaN", "NaN", "-Inf", "Inf"]
    row_a = only(filter(l -> startswith(strip(l), "a "), split(str, '\n')))
    @test split(strip(row_a)) == ["a", "0.5", "0.25", "2", "0.0455", "0.01", "0.99"]
    @test GLLVModels._ct_num(NaN) == "NaN"
    @test GLLVModels._ct_num(Inf) == "Inf"
    @test GLLVModels._ct_num(-Inf) == "-Inf"
    @test GLLVModels._ct_num(1.23456) == "1.235"
end
