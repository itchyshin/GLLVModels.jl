module TestW22aScreenApiParity

using GLLVModels, Random, Test

@testset "Screen controls and thresholds" begin
    ctl = screen_control(screening_module = :binomial, separation = :none)
    @test ctl.screening_module == "binomial"
    @test ctl.separation == "none"
    @test screen_control(screening_module = SubString("binomial", 1, 3),
                         separation = :fix).separation == "fixed"
    @test screen_control(rare_warn_n = 5.9).rare_warn_n == 5
    equal = screen_control(rare_warn_n = 0, rare_strong_n = 0,
                           discordant_warn_n = 0, discordant_strong_n = 0,
                           prevalence_warn = [0, 1], prevalence_strong = (0, 1),
                           phi_warn = 1, phi_strong = 1, hamming_rate_warn = 0)
    @test equal.prevalence_warn == equal.prevalence_strong == (0.0, 1.0)
    @test equal.phi_warn == equal.phi_strong == 1.0
    # Thresholds are not ordered against each other (as in gllvmTMB): these stay accepted.
    for kwargs in ((rare_strong_n = 11,), (rare_warn_n = 0,),
                   (discordant_strong_n = 11,), (discordant_warn_n = 4,),
                   (phi_warn = 0.96,), (phi_strong = 0.89,),
                   (prevalence_strong = (0.06, 0.99),),
                   (prevalence_strong = (0.01, 0.94),))
        @test screen_control(; kwargs...) isa typeof(ctl)
    end
    @test screen_control(prevalence_warn = (lower = 0.1, upper = 0.9)).prevalence_warn == (0.1, 0.9)
    for kwargs in ((screening_module = :gaussian,), (separation = :both,),
                   (screening_module = 1,), (separation = missing,))
        @test_throws ArgumentError screen_control(; kwargs...)
    end
    for key in (:rare_warn_n, :rare_strong_n, :discordant_warn_n, :discordant_strong_n,
                :phi_warn, :phi_strong, :hamming_rate_warn, :separation_tolerance)
        for value in (-1, Inf, NaN, false, missing, "1")
            @test_throws ArgumentError screen_control(; key => value)
        end
    end
    @test_throws ArgumentError screen_control(separation_tolerance = 0)
    @test_throws ArgumentError screen_control(rare_warn_n = big(typemax(Int)) + 1)
    for key in (:phi_warn, :phi_strong, :hamming_rate_warn)
        @test_throws ArgumentError screen_control(; key => 1.01)
    end
    for key in (:prevalence_warn, :prevalence_strong)
        for value in (nothing, 0.5, [0], (0, 0.5, 1), (0.5, 0.5), (0.8, 0.2),
                      (-0.1, 1), (0, 1.1), (NaN, 1), (0, Inf), (false, 1), (0, missing))
            @test_throws ArgumentError screen_control(; key => value)
        end
    end
end

@testset "Screen names, aliases and table extraction" begin
    Y = rand(Random.Xoshiro(2201), 0:1, 3, 12)
    for link in (:logit, :probit, :cloglog)
        scr = screen_gllvmTMB(Y; family = :binomial, link)
        ref = screen_gllvmtmb(Y; family = SubString("binomial! ", 1, 8), link = String(link))
        @test scr.settings.family == ["binomial"]
        @test scr.settings.link == [String(link)]
        @test isequal(screen_table(scr), screen_table(ref, :summary))
        for table in (:summary, :traits, :pairs, :response_dependencies, :units,
                      :design, :separation, :recommendations, :settings)
            @test isequal(screen_table(scr; table), screen_table(ref, String(table)))
        end
    end
    trait = repeat([:a, :b, :c], 12)
    long = screen_gllvmTMB(vec(Y), trait; family = :binomial, link = :probit)
    @test long.settings.link == ["probit"]
    @test screen_table(long, :tra) === long.traits
    @test screen_table(long, SubString("settings!", 1, 8)) === long.settings
    @test screen_gllvmtmb(Y; family = :poisson).settings.family == ["poisson"]
    @test screen_gllvmtmb(Y; link = :identity).settings.link == ["identity"]
    for bad in (:s, "re", "", :invalid, nothing, 1)
        @test_throws ArgumentError screen_table(long, bad)
    end
    @test_throws ArgumentError screen_table(Y)
    @test_throws ArgumentError screen_gllvmtmb(Y; control = nothing)
    @test_throws ArgumentError screen_gllvmTMB(vec(Y), trait; control = (;))
    @test_throws ArgumentError screen_gllvmtmb(Y; control = screen_control(separation = :fixed))
end

end
