# refs #1524: confint(f; y = Y) on Laplace family fits must not MethodError on unsupported keyword y.
using GLLVModels, Test, Random, Distributions

@testset "confint y keyword guard (refs #1524)" begin
    Random.seed!(271127)
    Y = rand(Poisson(2), 3, 12)
    f = fit_gllvm(Y; family = Poisson(), K = 1, iterations = 80)
  err = try
        confint(f; y = Y)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("confint(fit, Y)", err.msg)
    @test occursin("keyword y", err.msg)
    one = try
        confint(f)
        nothing
    catch e
        e
    end
    @test one isa ArgumentError
    @test occursin("confint(fit, Y)", one.msg)
    @test occursin("keyword y", one.msg)
    @test one.msg == err.msg
    @test confint(f, Y) isa NamedTuple
end

# refs #1628: one-arg confint on every Laplace fit in `_CIFit` is the same method
# as PoissonFit, so the ArgumentError above is the guidance for each sibling.
@testset "confint one-arg method shared by Laplace fits (refs #1628)" begin
    leaves = Base.uniontypes(GLLVModels._CIFit)
    @test PoissonFit in leaves
    @test length(leaves) > 1
    trap = which(confint, (PoissonFit,))
    for T in leaves
        @test which(confint, (T,)) === trap
    end
end