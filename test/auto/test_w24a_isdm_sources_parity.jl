module TestW24AIsdmSourcesParity

using Test
using Distributions: Bernoulli, Binomial, Normal, Poisson
using GLLVModels: isdm_source, isdm_sources, IsdmSource, IsdmSources,
                  LogLink, LogitLink, CLogLogLink, ProbitLink

@testset "iSDM source declarations (R/isdm-sources.R)" begin
    countlaw = Poisson()
    detection = (Binomial(), CLogLogLink())

    @testset "positional and keyword observations" begin
        for (form, rhs) in ((:(~ access), :access),
                            (:(~ 0 + access + effort), :(0 + access + effort)),
                            (:(~ observer & method + effort), :(observer & method + effort)),
                            (:(~ (access + log(effort))), :(access + log(effort))))
            original = deepcopy(form)
            a = isdm_source(countlaw, form)
            b = isdm_source(countlaw; observation = form)
            @test a isa IsdmSource
            @test a.family === b.family === countlaw
            @test a.link isa LogLink && b.link isa LogLink
            @test a.observation == b.observation == Expr(:call, :~, rhs)
            @test form == original
        end
        @test_throws ArgumentError isdm_source(countlaw)
        @test_throws MethodError isdm_source(countlaw, :(~ x); observation = :(~ y))
        for bad in (nothing, missing, :access, "~ access", :(x + y), :(y ~ x + z),
                    :(f(~x)), :(f(~x, y)), Expr(:call), Expr(:call, :~))
            @test_throws ArgumentError isdm_source(countlaw, bad)
            @test_throws r"observation.*one-sided formula" isdm_source(countlaw; observation = bad)
        end
        for bad in (:poisson, Poisson, nothing, (countlaw, :log), countlaw => "log")
            @test_throws r"family.*must be an R" isdm_source(bad, nothing)
        end
    end

    @testset "law admission and aligned observations" begin
        for law in (detection, Binomial() => CLogLogLink(),
                    (Bernoulli(), CLogLogLink()), Bernoulli() => CLogLogLink())
            wrapped = isdm_source(law, :(~ observer))
            @test wrapped.family isa Binomial
            fam = isdm_sources("survey" => wrapped, :gbif => (countlaw, LogLink());
                               other = countlaw => LogLink(), repeat_survey = law)
            @test fam isa IsdmSources
            @test length(fam) == 4
            @test keys(fam) == [:survey, :gbif, :other, :repeat_survey]
            @test fam.fid == [1, 2, 2, 1]
            @test fam.lid == [2, 0, 0, 2]
            @test fam.families[4] isa Binomial
            @test fam.links[1] isa CLogLogLink
            @test fam.observation == Dict(:survey => :(~ observer), :gbif => nothing,
                                          :other => nothing, :repeat_survey => nothing)
            @test sprint(show, fam) == "IsdmSources(survey = binomial(cloglog), " *
                "gbif = poisson(log), other = poisson(log), repeat_survey = binomial(cloglog))"
        end
        for law in (Binomial(), Bernoulli(), Normal(), (Binomial(), ProbitLink()),
                    countlaw => LogitLink(), (Normal(), LogLink()))
            wrapped = isdm_source(law, :(~ observer))
            @test_throws r"Source .*bad.* declares an observation law" isdm_sources(a = countlaw, bad = wrapped)
            @test_throws ArgumentError isdm_sources(a = countlaw, bad = law)
        end
        @test_throws r"Sources .*a.*b.* declare an observation law" isdm_sources(a = nothing, b = :invalid)
        @test_throws r"at least one count arm" isdm_sources(a = detection, b = detection)
    end

    @testset "names and refusal order" begin
        for args in ((), (:a => countlaw,), (countlaw, detection),
                     (1 => countlaw, :b => detection), ("" => countlaw, :b => detection),
                     (Symbol("") => nothing, "" => nothing))
            @test_throws r"at least two named sources" isdm_sources(args...)
        end
        @test_throws ArgumentError isdm_sources(countlaw; b = detection)
        @test_throws ArgumentError isdm_sources(:a => countlaw; Dict(Symbol("") => detection)...)
        @test_throws r"unique.*a.*declared twice" isdm_sources("a" => nothing; a = detection)
        @test_throws r"declared twice" isdm_sources(:a => countlaw, "a" => detection)
        # R checks nzchar(), so even a single space is a distinct source.
        fam = isdm_sources(" " => countlaw, " a " => countlaw; a = countlaw)
        @test length(fam) == 3
        @test isempty(fam.observation)
        @test keys(fam) == [Symbol(" "), Symbol(" a "), :a]
        reverse!(keys(fam))
        @test fam.names == [Symbol(" "), Symbol(" a "), :a]
        @test sprint(show, fam) == "IsdmSources(  = poisson(log),  a  = poisson(log), a = poisson(log))"
    end
end

end
