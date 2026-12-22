# Issue #1478: R-style select_lv keywords must not forward into fit_gllvm.
using GLLVModels, Distributions, Random, Test

@testset "select_lv issue 1478 — select_lv kwargs are not forwarded" begin
    Random.seed!(1126)
    Y = randn(4, 25)

    @testset "K_max and method raise ArgumentError at select_lv" begin
        err = try
            select_lv(Y; family = Normal(), K_max = 2, method = :aic)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        msg = sprint(showerror, err)
        @test occursin("select_lv", msg)
        @test occursin("K_max", msg)
        @test occursin("Kmax", msg)
        @test occursin("method", msg)
        @test occursin("criterion", msg)
    end

    @testset "documented keywords still work (issue repro control)" begin
        sel = select_lv(Y; family = Normal(), Kmax = 2, criterion = :aic)
        @test sel isa LVSelection
        @test !isempty(sel.K)
        @test maximum(sel.K) <= 2
    end

    @testset "d_max alone names Kmax" begin
        err = try
            select_lv(Y; family = Normal(), d_max = 2)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("d_max", sprint(showerror, err))
        @test occursin("Kmax", sprint(showerror, err))
    end

    @testset "method is accepted only for pervar = true with Normal" begin
        sel = select_lv(Y; family = Normal(), pervar = true, Kmax = 1, method = :lbfgs)
        @test sel isa LVSelection
        @test sel.K == [1]
        sel_em = select_lv(Y; family = Normal(), pervar = true, Kmax = 1, method = :em)
        @test sel_em isa LVSelection

        # invalid value for the pervar fitter is refused up front
        err = try
            select_lv(Y; family = Normal(), pervar = true, Kmax = 1, method = :aic)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("criterion", sprint(showerror, err))

        # still rejected outside the exception
        for kw in (
            (family = Normal(), pervar = false, Kmax = 1, method = :lbfgs),
            (family = Normal(), Kmax = 1, method = :lbfgs),
            (family = Poisson(), pervar = true, Kmax = 1, method = :lbfgs),
        )
            err = try
                select_lv(abs.(round.(Y)); kw...)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test occursin("method", sprint(showerror, err))
            @test occursin("criterion", sprint(showerror, err))
        end

        # K_max / d_max stay rejected even for pervar Normal
        err = try
            select_lv(Y; family = Normal(), pervar = true, K_max = 2, method = :lbfgs)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        msg = sprint(showerror, err)
        @test occursin("K_max", msg) && occursin("Kmax", msg)
        @test !occursin("method", msg)
    end
end
