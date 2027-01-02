module TestW27ALinksParity

using Test
import GLLVModels as G
import Distributions as D
import ForwardDiff

@testset "Wave 27A link parity" begin
    @testset "R names and Julia symbols" begin
        for (key, link) in ((:logit, G.LogitLink()), (:probit, G.ProbitLink()),
                            (:cloglog, G.CLogLogLink()), (:identity, G.IdentityLink()),
                            (:log, G.LogLink()), (:inverse, G.InverseLink()))
            for name in (key, String(key), SubString(String(key), 1))
                @test G.linkfun(name, 0.25) == G.linkfun(link, 0.25)
                @test G.linkinv(name, 0.5) == G.linkinv(link, 0.5)
                @test G.mu_eta(name, 0.5) == G.mu_eta(link, 0.5)
                @test G.linkinv(name, G.linkfun(name, 0.25)) ≈ 0.25
                @test G.mu_eta(name, 0.5) ≈ ForwardDiff.derivative(x -> G.linkinv(name, x), 0.5)
            end
        end
        for f in (G.linkfun, G.linkinv, G.mu_eta)
            for name in ("", Symbol(""))
                @test_throws ArgumentError f(name, 0.5)
                @test_throws "requires one link name" f(name, 0.5)
            end
            for name in (:LOG, " log", "log ", :unknown)
                @test_throws ArgumentError f(name, 0.5)
                @test_throws "does not recognise link $(repr(String(name)))" f(name, 0.5)
            end
        end
    end

    @testset "make.link boundaries and named input errors" begin
        for name in (:logit, "probit", :cloglog)
            @test G.linkfun(name, 0.0) == -Inf
            @test G.linkfun(name, 1.0) == Inf
            for μ in (-Inf, -eps(), nextfloat(1.0), Inf)
                @test_throws ArgumentError G.linkfun(name, μ)
                @test_throws "$name link requires 0 ≤ μ ≤ 1, got $μ" G.linkfun(name, μ)
            end
        end
        @test G.linkfun(:log, 0.0) == -Inf
        @test_throws ArgumentError G.linkfun("log", -1)
        @test_throws "log link requires μ ≥ 0, got -1" G.linkfun(:log, -1)
        @test_throws DomainError G.linkfun(G.LogLink(), -1.0)
        @test G.linkfun(:inverse, 0.0) == Inf
        @test G.linkfun("inverse", -0.0) == -Inf
        @test G.linkfun(:inverse, -2.0) == -0.5
        @test G.linkfun(:identity, -2.0) == -2.0
    end

    @testset "tail values and derivatives" begin
        for name in (:logit, :cloglog)
            for η in (-Inf, -1000.0, 1000.0, Inf)
                @test G.linkinv(name, η) == (η > 0 ? 1.0 : 0.0)
                @test G.mu_eta(name, η) == 0.0
                @test ForwardDiff.derivative(x -> G.linkinv(name, x), η) == 0.0
            end
            @test isnan(G.linkinv(name, NaN))
            @test isnan(G.mu_eta(name, NaN))
            for η in (-90f0, -720.0)
                @test G.linkinv(name, η) === exp(η) > 0
                @test G.mu_eta(name, η) === exp(η)
            end
        end
        for η in (-1000.0, -20.0, 0.0, 20.0, 1000.0)
            @test ForwardDiff.derivative(x -> G.linkinv(:logit, x), η) ≈ G.mu_eta(:logit, η)
        end
        @test ForwardDiff.derivative(x -> G.mu_eta(:cloglog, x), 1000.0) == 0
    end

    @testset "family defaults" begin
        @test G.default_link(D.Exponential()) === G.LogLink()
        @test G.default_link(D.Exponential(2.0)) === G.default_link(D.Gamma(1.0, 2.0))
        @test G.default_link(D.Normal()) === G.IdentityLink()
        @test G.default_link(D.Binomial()) === G.LogitLink()
        @test G.default_link(D.Beta()) === G.LogitLink()
        @test G.default_link(D.Poisson()) === G.LogLink()
        @test G.default_link(D.NegativeBinomial(2, 0.5)) === G.LogLink()
    end
end

end
