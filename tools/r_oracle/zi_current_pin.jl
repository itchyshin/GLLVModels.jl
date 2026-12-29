using GLLVModels, DelimitedFiles, SHA, TOML, Test
const GL = GLLVModels

out = only(ARGS)
reference = TOML.parsefile(joinpath(out, "reference.toml"))
fixtures = joinpath(@__DIR__, "..", "..", "test", "fixtures")
p1 = TOML.parsefile(joinpath(fixtures, "zi_p1.toml"))

@testset "Zero-inflated default families on pinned R data" begin
    for (name, constructor, link, bad) in (
        ("zi_poisson", zi_poisson, LogLink(), ProbitLink()),
        ("zi_nbinom2", zi_nbinom2, LogLink(), ProbitLink()),
        ("zi_binomial", zi_binomial, LogitLink(), LogLink()),
    )
        @testset "$name" begin
            r = reference[name]
            spelling = r["link"]
            family = constructor()
            @test constructor(;link) === family
            @test constructor(;link=spelling) === family
            @test constructor(Symbol(spelling)) === family
            @test_throws ArgumentError constructor(;link=bad)
            @test typeof(GL.default_link(family)) === typeof(link)
            for invalid in ("", "LOG", "loglog", missing, true, ["log", "logit"])
                @test_throws ArgumentError constructor(;link=invalid)
            end

            file = joinpath(fixtures, p1[name]["data_file"])
            @test bytes2hex(sha256(read(file))) == p1[name]["data_sha256"]
            raw, _ = readdlm(file, ',', Int; header=true)
            p, n = maximum(raw[:, 2]), maximum(raw[:, 1])
            Y, N = zeros(Int, p, n), zeros(Int, p, n)
            for row in eachrow(raw)
                unit, response, value = row[1:3]
                Y[response, unit] = value
                size(raw, 2) == 4 && (N[response, unit] = row[4])
            end

            trial_options = family isa ZiBinomial ? (; trials=N) : (;)
            fit = gllvm(@formula(value ~ 1), Y, (;); family=constructor(link=spelling),
                        link=Symbol(spelling), K=1, trial_options...)
            @test fit.converged
            @test fit.family === Symbol(name)
            @test spelling == (family isa ZiBinomial ? "logit" : "log")

            wide = (; unit=collect(1:n), a=Y[1, :], b=Y[2, :], c=Y[3, :])
            if family isa ZiBinomial
                failures = N - Y
                wide = merge(wide, (; af=failures[1,:], bf=failures[2,:], cf=failures[3,:]))
                formula = :(responses(a=cbind(a, af), b=cbind(b, bf), c=cbind(c, cf)) ~ 1 +
                            latent(1 | unit, d=1, unique=false))
                missing_cells = merge(wide, (; af=Union{Missing,Int}[missing; wide.af[2:end]]))
                @test_throws ArgumentError gllvm(formula, missing_cells; unit=:unit, family)
                @test_throws ArgumentError gllvm(:(responses(a,b,c) ~ 1 +
                    latent(1 | unit, d=1, unique=false)), wide; unit=:unit, family)
            else
                formula = :(responses(a,b,c) ~ 1 + latent(1 | unit, d=1, unique=false))
                missing_cells = merge(wide, (; a=Union{Missing,Int}[missing; wide.a[2:end]]))
                @test_throws ArgumentError gllvm(formula, missing_cells; unit=:unit, family)
            end
            wide_fit = gllvm(formula, wide; unit=:unit, family=constructor(link=Symbol(spelling)))
            @test wide_fit.converged
            @test wide_fit.family === fit.family
            @test wide_fit.loglik ≈ r["wide_loglik"] atol=1e-6 rtol=0
            @test wide_fit.loglik == fit.loglik
            @test wide_fit.zi == fit.zi
            @test wide_fit.Λ * wide_fit.Λ' == fit.Λ * fit.Λ'

            long = (unit = repeat(wide.unit; inner = p),
                    response = repeat(["a", "b", "c"], n),
                    value = vec(Y))
            long_fit = gllvm(@formula(value ~ 1), long; K = 1, response = :response,
                             unit = :unit, family = constructor(link = spelling), trial_options...)
            @test long_fit.converged
            @test long_fit.loglik == wide_fit.loglik
            @test long_fit.zi == wide_fit.zi
            @test long_fit.Λ * long_fit.Λ' == wide_fit.Λ * wide_fit.Λ'

            # R can construct these family descriptors, but their links are
            # refused before fitting. Native incompatible link objects still error.
            expected_refusal = Regex("only the $spelling link")
            for other in ("logit", "probit", "cauchit", "cloglog", "identity", "log", "sqrt", "1/mu^2", "inverse")
                other == spelling && continue
                descriptor = constructor(Symbol(other))
                @test descriptor.link == other
                @test_throws expected_refusal gllvm(@formula(value ~ 1), Y, (;);
                                                    family=descriptor, K=1, trial_options...)
                @test_throws expected_refusal gllvm(formula, wide; unit=:unit, family=descriptor)
            end
            @test_throws expected_refusal fit_gllvm(Y; family=constructor(link="probit"), K=1, trial_options...)
            @test fit.loglik ≈ r["loglik"] atol=1e-6 rtol=0
            loadings = reshape(r["loadings"], p, 1)
            phi = get(r, "phi", nothing)
            at_r = GL.zi_marginal_loglik_laplace(family, Float64.(Y), loadings, r["beta"], r["logit_zi"];
                                                phi, trials=get(trial_options, :trials, nothing))
            @test at_r ≈ r["loglik"] atol=1e-6 rtol=0
            @test maximum(abs, fit.β - r["beta"]) < 1e-3
            @test maximum(abs, fit.zi - r["zi"]) < 1e-3
            @test maximum(abs, fit.Λ * fit.Λ' - loadings * loadings') < 1e-3
            phi === nothing || @test maximum(abs, log.(fit.phi) - log.(phi)) < 1e-3
        end
    end
end
