using GLLVModels, LinearAlgebra, Test

@testset "Complete structured ordinal information criteria" begin
    G = GLLVModels
    Y = [1 2 3 1 2 3 1 2 3 1 2 3;
         1 2 3 4 2 4 3 1 1 3 4 2]
    p, n = size(Y)
    groups = repeat(1:6; inner=2)
    sources = [SourceCovariance([0.6^abs(i-j) for i in 1:6, j in 1:6]; groups, name=:phy, mode=:indep),
               SourceCovariance(Matrix{Float64}(I, 6, 6); groups, name=:tip, mode=:indep)]
    options = (; ranks=(phy=[0], tip=[0]), criterion=:bic, site_groups=groups, iterations=0)
    for family_link in ((family=Ordinal(), link=ProbitLink()), (family=OrdinalLogit(), link=LogitLink()))
        selected = select_lv(Float64.(Y), sources; options..., family_link...)
        candidate = only(selected.attempts)
        @test candidate.nobs == length(Y)
        @test candidate.npar == 9
        @test candidate.status == :nonconverged && selected.best === nothing
        @test isfinite(candidate.loglik)
        @test first.(candidate.fit.cutpoints) == [0.0, 0.0]
        @test length.(candidate.fit.cutpoints) == [2, 3]
        @test all(cuts -> all(>(0), diff(cuts)), candidate.fit.cutpoints)
        @test length(candidate.fit.trait_covariances) == 2
        @test all(C -> C ≈ Diagonal(diag(C)), candidate.fit.trait_covariances)
        @test candidate.fit.link isa typeof(family_link.link)

        levels = [3, 4]
        kernels = [s.projection * s.covariance * s.projection' for s in sources]
        reduced, lift = G._rank_source_span(sources, kernels, p)
        factors = G._rank_kernel_factors(sources, lift, p)
        θ = copy(candidate.fit.parameters)
        θ[1:p] .+= [0.2, -0.15]
        g = similar(θ)
        fg(t, gradient=nothing) = G._ordinal_rank_fg!(true, gradient, t, Y, levels,
            reduced, sources, p; family_link.link, lift, kernel_factors=factors)
        @test isfinite(fg(θ, g))
        for j in eachindex(θ)
            plus, minus = copy(θ), copy(θ)
            plus[j] += 2e-5
            minus[j] -= 2e-5
            @test g[j] ≈ (fg(plus) - fg(minus)) / 4e-5 atol=4e-6
        end
    end
    logit = select_lv(Y, sources; options..., family=Ordinal())
    @test only(logit.attempts).fit.link isa LogitLink
    @test_throws ArgumentError select_lv(Y, sources; options..., family=OrdinalLogit(), link=ProbitLink())
    @test_throws ArgumentError select_lv(Y, sources; options..., family=G.Normal(), link=ProbitLink())
    @test_throws r"ordinal.*blocked CV" select_lv(Y, sources; ranks=options.ranks, criterion=:blocked_cv, family=Ordinal())
    missing_y = Matrix{Union{Missing,Int}}(Y)
    missing_y[1, 1] = missing
    @test_throws r"ordinal.*complete responses" select_lv(missing_y, sources; options..., family=Ordinal())
    gap = copy(Y)
    gap[1, gap[1, :] .== 2] .= 1
    @test_throws r"contiguous" select_lv(gap, sources; options..., family=Ordinal())
    @test_throws ArgumentError select_lv(Y .+ 0.25, sources; options..., family=Ordinal())
    @test_throws ArgumentError select_lv(Y, sources; options..., family=Ordinal(), X=ones(length(Y), 1))
    bin = copy(Y)
    bin[1, bin[1, :] .== 3] .= 2
    selected = select_lv(bin, sources; options..., family=Ordinal())
    @test only(selected.attempts).npar == 8
    @test only(selected.attempts).fit.cutpoints[1] == [0.0]
    for link in (LogitLink(), ProbitLink())
        point = G._ordinal_rank_cell(-0.65, Inf, link)
        @test point.logmass ≈ G._ordinal_rank_logcdf(0.65, link) atol=1e-14
    end
    unreplicated = [SourceCovariance(Matrix{Float64}(I, n, n); groups=collect(1:n), name=:tip, mode=:indep)]
    declined = select_lv(Y, unreplicated; ranks=(tip=[0],), criterion=:bic, family=Ordinal(), iterations=0)
    @test only(declined.attempts).status == :error
    @test occursin("observation-level variance", only(declined.attempts).message)
end

@testset "Structured ordinal stable log tails" begin
    G = GLLVModels
    Y = permutedims(hcat(repeat(1:3; inner=4), repeat(1:4; inner=3)))
    cuts = [[0.0, 0.9], [0.0, 0.6, 1.7]]
    points = ((ProbitLink(), [0.35, -0.55], -39.41234241870693),
              (ProbitLink(), [12.0, -12.0], -1328.3082679609724),
              (LogitLink(), [0.35, -0.55], -34.034943634914534),
              (LogitLink(), [32.0, -32.0], -552.9892687984593))
    for (link, beta, reference) in points
        point = G._ordinal_rank_mode_value(Y, zeros(length(Y), 1), beta, cuts, link)
        @test point.value ≈ reference atol=2e-9 rtol=0
        @test point.mode_gradient == 0.0
        for η in beta, (l, u) in ((-Inf, 0.0), (0.0, 0.8), (0.8, Inf))
            terms = G._ordinal_rank_cell(l-η, u-η, link)
            h = 2e-5
            plus = G._ordinal_rank_cell(l-η-h, u-η-h, link)
            minus = G._ordinal_rank_cell(l-η+h, u-η+h, link)
            @test terms.score ≈ (plus.logmass - minus.logmass)/(2h) atol=5e-8
            @test terms.weight ≈ -(plus.score - minus.score)/(2h) atol=5e-8
        end
    end
end

@testset "Structured ordinal native underflow rule" begin
    G = GLLVModels
    for (link, extreme) in ((ProbitLink(), 45.0), (LogitLink(), 800.0))
        for (lower, upper) in ((-Inf, -extreme), (-extreme-1, -extreme),
                               (extreme, extreme+1), (extreme, Inf))
            term = G._ordinal_rank_cell(lower, upper, link)
            @test term.logmass == log(1e-300)
            @test all(iszero, Base.tail(values(term)))
        end
        @test G._ordinal_rank_cell(1.0, 1.0, link).logmass == -Inf
        @test G._ordinal_rank_cell(2.0, 1.0, link).logmass == -Inf
    end
end

@testset "Structured ordinal native log-difference ceiling" begin
    G = GLLVModels
    constant = log(-expm1(-1.2e-16))
    logit = G._ordinal_rank_cell(0.0, 1e-17, LogitLink())
    @test logit.logmass ≈ constant - 2log(2) atol=1e-13
    @test logit.density_lower ≈ -0.5 atol=1e-15
    @test logit.density_upper ≈ 0.5 atol=1e-15
    probit = G._ordinal_rank_cell(0.0, 1e-17, ProbitLink())
    @test probit.logmass ≈ constant - log(2) atol=1e-13
    @test probit.density_lower ≈ -sqrt(2 / π) atol=1e-15
    @test iszero(probit.density_upper)
    @test iszero(probit.score_upper)
    @test iszero(probit.weight_upper)
end
