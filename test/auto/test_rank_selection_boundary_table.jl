using GLLVModels, LinearAlgebra, Test

# Boundary table shared with the R guide. Each block pins one row: the refusal
# a user sees, or a combination the selector accepts.
const G = GLLVModels

function boundary_inputs(family::Symbol)
    n = 20
    groups = collect(1:n)
    mu = [exp(0.4 + 0.3 * sin(i + 2j)) for j in 1:4, i in 1:n]
    Y = family === :poisson ? round.(4 .* mu) : 3 .* mu
    K = [0.5^abs(i - j) for i in 1:n, j in 1:n] + 1e-8I
    sources = [SourceCovariance(K; groups, name=:a, rank=1, unique=true)]
    (; Y, groups, sources, ranks=(a=0:1,))
end

@testset "Rank selection boundary table" begin
    gam = boundary_inputs(:gamma)
    poi = boundary_inputs(:poisson)

    @testset "links other than the family default are refused" begin
        @test_throws ArgumentError select_lv(gam.Y, gam.sources; ranks=gam.ranks, criterion=:aic,
            family=G.Gamma(3.0, 1.0), link=G.InverseLink())
        @test_throws ArgumentError select_lv(poi.Y, poi.sources; ranks=poi.ranks, criterion=:aic,
            family=G.Poisson(), link=G.IdentityLink())
    end

    @testset "COM-Poisson needs blocked CV" begin
        err = try
            select_lv(poi.Y, poi.sources; ranks=poi.ranks, criterion=:aic, family=G.COMPoisson(1.0))
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("requires criterion=:blocked_cv", sprint(showerror, err))
    end

    @testset "Delta and Tweedie need a kernel source and one identity group source" begin
        with_zeros = copy(gam.Y); with_zeros[:, 1:6] .= 0
        for family in (G.DeltaGamma(3.0), G.TweedieED(1.0, 1.5))
            err = try
                select_lv(with_zeros, gam.sources; ranks=gam.ranks, criterion=:aic, family)
                nothing
            catch e
                e
            end
            @test err isa ArgumentError
            @test occursin("requires a kernel source and one identity group source", sprint(showerror, err))
        end
    end

    @testset "Beta mixed with Gamma is outside the mixed-family list" begin
        family = [G.Beta(8.0, 1.0), G.Beta(8.0, 1.0), G.Gamma(3.0, 1.0), G.Gamma(3.0, 1.0)]
        Y = copy(gam.Y); Y[1:2, :] .= 0.4 .+ 0.1 .* sin.(1:20)'
        err = try
            select_lv(Y, gam.sources; ranks=gam.ranks, criterion=:aic, family)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("mixed structured rank selection supports", sprint(showerror, err))
    end

    @testset "a single named Poisson source scores with the information criteria" begin
        res = select_lv(poi.Y, poi.sources; ranks=poi.ranks, criterion=:bic, family=G.Poisson())
        @test res.complete
        @test res.best !== nothing
    end

    @testset "blocked CV needs site_groups" begin
        folds = mod.(gam.groups .- 1, 4) .+ 1
        @test_throws ArgumentError select_lv(gam.Y, gam.sources; ranks=gam.ranks, criterion=:blocked_cv,
            family=G.Gamma(3.0, 1.0), folds)
    end
end
