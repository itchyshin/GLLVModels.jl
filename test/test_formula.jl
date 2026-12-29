using GLLVModels, Test, Random, Distributions, Statistics, StatsModels

@testset "@formula front-end (v1)" begin
    @testset "Gaussian: formula == hand-built X (exact parity)" begin
        Random.seed!(200)
        p, K, n = 6, 2, 90
        temp = randn(n); depth = randn(n)
        Λ = 0.5 .* randn(p, K); Z = randn(K, n)
        Y = Λ * Z .+ 0.3 .* randn(p, n) .+ 0.8 .* temp'
        data = (temp = temp, depth = depth)

        f1 = gllvm(@formula(y ~ 1 + temp + depth), Y, data; family = Normal(), K = K)
        # Trait intercepts, then shared slopes (2026-09-27-gaussian-formula-covariates.md).
        X = zeros(p, n, p + 2)
        for t in 1:p
            X[t, :, t] .= 1.0
        end
        for s in 1:n, t in 1:p
            X[t, s, p + 1] = temp[s]; X[t, s, p + 2] = depth[s]
        end
        f2 = fit_gaussian_gllvm(Y; X = X, K = K)
        @test f1.logLik ≈ f2.logLik atol = 1e-8
    end

    @testset "intercept-only reduces to the plain fit" begin
        Random.seed!(201)
        p, K, n = 5, 1, 70
        Y = randn(p, n)
        data = (temp = randn(n),)
        f1 = gllvm(@formula(y ~ 1), Y, data; family = Normal(), K = K)
        f2 = fit_gaussian_gllvm(Y; K = K, X = GLLVModels._trait_intercept_design(p, n))
        @test f1.logLik ≈ f2.logLik atol = 1e-8
    end

    @testset "Poisson covariate via formula == fit_gllvm_cov" begin
        Random.seed!(202)
        p, K, n = 6, 1, 150
        temp = randn(n)
        β = 0.3 .* randn(p); γ = 0.7; Λ = 0.4 .* randn(p, K); Z = randn(K, n)
        η = β .+ γ .* temp' .+ Λ * Z
        Y = [rand(Poisson(exp(η[t, s]))) for t in 1:p, s in 1:n]
        data = (temp = temp,)

        f1 = gllvm(@formula(y ~ 1 + temp), Y, data; family = Poisson(), K = K)
        @test f1 isa GllvmCovFit
        @test length(f1.γ) == 1
        X = zeros(p, n, 1); for s in 1:n, t in 1:p; X[t, s, 1] = temp[s]; end
        f2 = fit_gllvm_cov(Y; family = Poisson(), X = X, K = K)
        @test f1.loglik ≈ f2.loglik atol = 1e-6
    end

    @testset "categorical covariates and contrasts" begin
        Random.seed!(204)
        p, K, n = 4, 1, 60
        # 3 habitats
        hab = [s % 3 == 0 ? "forest" : (s % 3 == 1 ? "grassland" : "urban") for s in 1:n]
        temp = randn(n)
        site_data = (temp = temp, habitat = hab)
        Y = randn(p, n)

        # Default DummyCoding: intercept 1 dropped, dummy columns for habitat: grassland, habitat: urban
        f_dummy = gllvm(@formula(y ~ 1 + temp + habitat), Y, site_data;
                        family = Normal(), K = K, contrasts = Dict(:habitat => DummyCoding()))
        @test f_dummy isa GllvmFit
        @test f_dummy.converged
        @test isfinite(f_dummy.logLik)

        # EffectsCoding
        f_eff = gllvm(@formula(y ~ 1 + temp + habitat), Y, site_data;
                      family = Normal(), K = K, contrasts = Dict(:habitat => EffectsCoding()))
        @test f_eff isa GllvmFit
        @test f_eff.converged
        @test isfinite(f_eff.logLik)

        # Interaction terms
        f_inter = gllvm(@formula(y ~ 1 + temp & habitat), Y, site_data;
                        family = Normal(), K = K)
        @test f_inter isa GllvmFit
        @test f_inter.converged
        @test isfinite(f_inter.logLik)

        # Poisson family with categorical contrasts
        f_pois = gllvm(@formula(y ~ 1 + temp + habitat), Y .|> abs .|> round .|> Int, site_data;
                       family = Poisson(), K = K, contrasts = Dict(:habitat => DummyCoding()))
        @test f_pois isa GllvmCovFit
        @test length(f_pois.γ) == 3   # temp, habitat: grassland, habitat: urban
        @test f_pois.converged
        @test isfinite(f_pois.loglik)
    end

    @testset "validation errors" begin
        p, n = 4, 30
        Y = randn(p, n)
        data = (temp = randn(n), depth = randn(n))
        @test_throws ArgumentError gllvm(@formula(y ~ 1 + nope), Y, data; family = Normal(), K = 1)   # missing column
    end

    @testset "long-format front door == wide (exact round-trip)" begin
        Random.seed!(203)
        p, K, n = 5, 1, 40
        temp = randn(n)
        Λ = 0.5 .* randn(p, K); Z = randn(K, n)
        Y = Λ * Z .+ 0.3 .* randn(p, n) .+ 0.6 .* temp'
        site_data = (temp = temp,)
        fwide = gllvm(@formula(y ~ 1 + temp), Y, site_data; family = Normal(), K = K)

        # melt to long (species 1:p, site 1:n) so reconstruction matches wide order
        sp = Int[]; st = Int[]; yv = Float64[]; tv = Float64[]
        for s in 1:n, t in 1:p
            push!(sp, t); push!(st, s); push!(yv, Y[t, s]); push!(tv, temp[s])
        end
        long = (y = yv, species = sp, site = st, temp = tv)
        flong = gllvm(@formula(y ~ 1 + temp), long; family = Normal(), K = K,
                      species = :species, site = :site)
        @test flong.logLik ≈ fwide.logLik atol = 1e-8

        order = reverse(eachindex(yv))
        renamed = (value = yv[order], response = sp[order], unit = st[order], temp = tv[order])
        formula = @formula(value ~ 1 + temp)
        fresponse = gllvm(formula, renamed; K, response = :response, unit = :unit)
        @test fresponse.logLik ≈ flong.logLik atol = 1e-8
        @test coef(fresponse) ≈ coef(flong)
        @test sigma_y_site(fresponse) ≈ sigma_y_site(flong)
        fdefault = gllvm(@formula(y ~ 1 + temp), long; K)
        @test fdefault.logLik ≈ flong.logLik atol = 1e-8

        fmatched = gllvm(formula, renamed; K, response = "response", species = :response,
                         unit = "unit", site = :unit)
        @test fmatched.logLik ≈ fresponse.logLik atol = 1e-8
        measured_response = (response = renamed.value, label = renamed.response,
                             unit = renamed.unit, temp = renamed.temp)
        fmeasured = gllvm(@formula(response ~ 1 + temp), measured_response; K,
                          response = :label, unit = :unit)
        @test fmeasured.logLik ≈ fresponse.logLik atol = 1e-8
        @test_throws ArgumentError gllvm(formula, renamed; K, response = :response,
                                         species = :something_else, unit = :unit)
        @test_throws ArgumentError gllvm(formula, renamed; K, response = :response,
                                         unit = :unit, site = :something_else)
        @test_throws ArgumentError gllvm(formula, renamed; K, response = :not_a_column, unit = :unit)

    end

    @testset "Long column selectors preserve explicit grouping" begin
        rng = MersenneTwister(24)
        p, n = 3, 12
        Y = randn(rng, p, n)
        units = collect(1:n)
        clusters = repeat([2, 1, 3]; inner = 4)
        terms = [GroupingTerm(:unit; mode = :latent, rank = 1, unique = false),
                 GroupingTerm(:cluster; mode = :indep)]
        values = vec(Y)
        responses = repeat(1:p, n)
        locations = repeat(units; inner = p)
        wide = gllvm(@formula(value ~ 1), Y, NamedTuple();
                     grouping = terms, unit = units, cluster = clusters, iterations = 0)
        old = gllvm(@formula(value ~ 1), (value = values, species = responses, site = locations);
                    grouping = terms, unit = units, cluster = clusters, iterations = 0)
        named = gllvm(@formula(value ~ 1), (value = values, response = responses, unit = locations);
                      grouping = terms, response = :response, unit = :unit,
                      cluster = clusters, iterations = 0)
        @test loglikelihood(wide) ≈ loglikelihood(old)
        @test loglikelihood(wide) ≈ loglikelihood(named)
        @test wide.incidences == named.incidences
        @test extract_Sigma(wide; level = :unit).Sigma ≈ extract_Sigma(named; level = :unit).Sigma
        @test extract_Sigma(wide; level = :cluster).Sigma ≈ extract_Sigma(named; level = :cluster).Sigma
        cluster_only = [GroupingTerm(:cluster; mode = :indep)]
        old_cluster = gllvm(@formula(value ~ 1), (value = values, species = responses, site = locations);
                            grouping = cluster_only, cluster = clusters, iterations = 0)
        new_cluster = gllvm(@formula(value ~ 1), (value = values, response = responses, unit = locations);
                            grouping = cluster_only, response = :response, unit = :unit,
                            cluster = clusters, iterations = 0)
        @test old_cluster.incidences == new_cluster.incidences
        @test loglikelihood(old_cluster) ≈ loglikelihood(new_cluster)
        precision = PrecisionPhy(augmented_phy("((u1:1,u2:1):1,u3:2);"); correlation = true)
        phylo_options = (; phylo = precision, phylo_rank = 1,
                          species_id = repeat(1:3, 4), iterations = 0)
        old_phylo = gllvm(@formula(value ~ 1), (value = values, species = responses, site = locations);
                          phylo_options...)
        new_phylo = gllvm(@formula(value ~ 1), (value = values, response = responses, unit = locations);
                          response = :response, unit = :unit, phylo_options...)
        @test loglikelihood(old_phylo) ≈ loglikelihood(new_phylo)


    end

    @testset "long-format validation errors" begin
        # refs #1438: two-arg call must not fall through to Tables.columntable on a wide matrix
        Random.seed!(1438)
        Ywide = [Float64(rand(Poisson(2))) for _ in 1:6, _ in 1:10]
        err = try
            gllvm(@formula(y ~ 1), Ywide; family = Poisson(), K = 1, iterations = 5)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("fit_gllvm(Y;", err.msg)
        @test occursin("unit = collect(1:size(Y, 2))", err.msg)
        # incomplete species×site grid (missing the (2,2) cell)
        long_bad = (y = [1.0, 2.0, 3.0], species = [1, 2, 1], site = [1, 1, 2])
        @test_throws ArgumentError gllvm(@formula(y ~ 1), long_bad; family = Normal(), K = 1)
        # site covariate not constant within site
        long_nc = (y = randn(4), species = [1, 2, 1, 2], site = [1, 1, 2, 2],
                   temp = [0.5, 0.9, 0.1, 0.2])
        @test_throws ArgumentError gllvm(@formula(y ~ 1 + temp), long_nc; family = Normal(), K = 1)
    end

    @testset "ZIB no-X @formula (bridge fenced)" begin
        Random.seed!(160816)
        p, K, n, Ntr = 4, 1, 50, 5
        βz = fill(-1.0, p)
        βc = 0.2 .* randn(p)
        Λc = 0.4 .* randn(p, K)
        π = inv.(1 .+ exp.(-βz))
        Z = randn(K, n)
        ηc = βc .+ Λc * Z
        Y = zeros(Int, p, n)
        for t in 1:p, s in 1:n
            μ = inv(1 + exp(-ηc[t, s]))
            Y[t, s] = rand() < π[t] ? 0 : rand(Binomial(Ntr, μ))
        end
        site = (temp = randn(n),)
        f0 = gllvm(@formula(y ~ 1), Y, site; family = ZIB(Ntr), K = K, iterations = 40)
        @test f0 isa ZIBFit
        @test f0.N == Ntr
        @test isfinite(f0.loglik)
        direct = fit_zib_gllvm(Y; K = K, N = Ntr, iterations = 40)
        @test f0.loglik ≈ direct.loglik atol = 1e-8
        @test_throws ArgumentError gllvm(@formula(y ~ 1 + temp), Y, site;
                                         family = ZIB(Ntr), K = K, iterations = 20)
    end

    @testset "GllvmCovFit predict(fit, Y) requires X (refs #1416)" begin
        msg = "this fit estimated fixed effects β; provide the same X"
        Random.seed!(2001)
        p, K, n = 4, 1, 60
        x = randn(n)
        Yp = reshape([rand(Poisson(2)) for _ in 1:(p * n)], p, n)
        fit_p = gllvm(@formula(y ~ 1 + x), Yp, (x = x,); family = Poisson(), K = K, iterations = 80)
        @test fit_p isa GllvmCovFit
        err = try
            predict(fit_p, Yp)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin(msg, sprint(showerror, err))

        Yg = abs.(randn(p, n)) .+ 0.1
        fit_g = gllvm(@formula(y ~ 1 + x), Yg, (x = x,); family = Gamma(), K = K, iterations = 80)
        err_g = try
            predict(fit_g, Yg)
            nothing
        catch e
            e
        end
        @test err_g isa ArgumentError
        @test occursin(msg, sprint(showerror, err_g))

        @test fit_g isa GammaGroupedCovFit
    end

end

@testset "Temporal Gaussian formula and saved replay" begin
    series = repeat(1:3; inner = 9)
    occasion = repeat(repeat(1:3; inner = 3), 3)
    response = repeat(["a", "b", "c"], 9)
    data = (; series, occasion, response, value = sin.(1:27))
    term = temporal_indep(:(0 + response | series), :occasion)
    formula = @formula(value ~ 0 + response)
    fit = gllvm(formula, data; temporal = term, response = :response, unit = :series, iterations = 0)
    @test fit isa TemporalGaussianFit
    @test fit.trait === :response
    @test fit.y == data.value
    plan = update(fit; evaluate = false)
    @test plan isa Expr && plan.head === :call
    @test loglikelihood(eval(plan)) == loglikelihood(fit)
    @test_throws ArgumentError gllvm(formula, data; temporal = term, K = 1, response = :response)
    @test_throws ArgumentError gllvm(formula, data; temporal = term, formula = @formula(value ~ 1),
                                    response = :response, iterations = 0)
    @test_throws ArgumentError gllvm(formula, data; temporal = term, trait = :other,
                                    response = :response, iterations = 0)
    alternate = gllvm(formula, data; temporal = term, trait = :response, iterations = 0)
    @test alternate.trait === :response
    start = copy(fit.parameters)
    start[1] += 0.4
    fixed = gllvm(formula, data; temporal = term, response = :response, start, iterations = 0)
    @test update(fixed; start).parameters == start
    @test eval(update(fixed; start, evaluate = false)).parameters == start
    @test update(fixed).parameters == fit.parameters

end
