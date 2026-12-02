using Test, GLLVModels, Distributions, Random

@testset "fit_gllvm: refuse Bool for K and num_lv (refs #1294)" begin
    rng = MersenneTwister(11)
    Y = Float64.(rand(rng, Poisson(3), 12, 4))
    for K in (true, false)
        err = try
            fit_gllvm(Y; family = Poisson(), K = K)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("Bool", err.msg)
        @test occursin("K", err.msg)
    end
    err = try
        fit_gllvm(Y; family = Poisson(), num_lv = true, K = nothing)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("Bool", err.msg)
    families = fill(Poisson(), size(Y, 1))
    err = try
        fit_gllvm(Y; family = families, K = true)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("Bool", err.msg)
end