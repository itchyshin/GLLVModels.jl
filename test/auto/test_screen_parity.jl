using GLLVModels, Test, Distributions

@testset "screen_gllvmTMB R-Julia parity and edge cases" begin
    @testset "screen_control defaults and Symbol arguments" begin
        ctl = screen_control()
        @test ctl.screening_module == "binomial"
        @test ctl.rare_warn_n == 10
        @test ctl.rare_strong_n == 5
        @test ctl.prevalence_warn == (0.05, 0.95)
        @test ctl.prevalence_strong == (0.02, 0.98)
        @test ctl.phi_warn == 0.90
        @test ctl.phi_strong == 0.95
        @test ctl.discordant_warn_n == 10
        @test ctl.discordant_strong_n == 5
        @test ctl.hamming_rate_warn == 0.01
        @test ctl.separation == "none"
        @test ctl.separation_tolerance == 1e-4

        ctl_sym = screen_control(
            screening_module = :binomial,
            separation = :none,
            prevalence_warn = [0.1, 0.9],
            prevalence_strong = [0.03, 0.97],
        )
        @test ctl_sym.screening_module == "binomial"
        @test ctl_sym.separation == "none"
        @test ctl_sym.prevalence_warn == (0.1, 0.9)
        @test ctl_sym.prevalence_strong == (0.03, 0.97)
        @test_throws ArgumentError screen_control(screening_module = :poisson)
        @test_throws ArgumentError screen_control(separation = :invalid)
        @test_throws ArgumentError screen_control(separation_tolerance = 0.0)
        @test_throws ArgumentError screen_control(separation_tolerance = -1e-4)
        @test_throws ArgumentError screen_control(prevalence_warn = (0.5, 0.5))
    end

    @testset "wide-matrix default unit=1:n and opt-out unit=nothing" begin
        a = [ones(10); 0.0; 0.0]
        b = copy(a)
        c = repeat([0.0, 1.0], 6)
        Y = permutedims([a b c])

        scr_default = screen_gllvmTMB(Y; trait_names = ["a", "b", "c"], latent_rank = 2)
        scr_explicit = screen_gllvmTMB(Y; trait_names = ["a", "b", "c"], unit = 1:12, latent_rank = 2)
        for tab in (:summary, :traits, :pairs, :response_dependencies, :units,
                    :design, :separation, :recommendations, :settings)
            t_def = screen_table(scr_default, tab)
            t_exp = screen_table(scr_explicit, tab)
            @test keys(t_def) == keys(t_exp)
            for col in keys(t_def)
                @test isequal(getproperty(t_def, col), getproperty(t_exp, col))
            end
        end

        scr_nounit = screen_gllvmTMB(Y; trait_names = ["a", "b", "c"], unit = nothing)
        @test screen_table(scr_nounit, :pairs).status == ["NOT_CHECKED"]
        @test screen_table(scr_nounit, :units).status == ["NOT_CHECKED"]
        @test screen_table(scr_nounit, :response_dependencies).status == ["NOT_CHECKED"]
        @test all(ismissing, screen_table(scr_nounit, :traits).n_units)
    end

    @testset "miss_screen pattern: duplicate, complement, rare, scattered NAs + wide-vs-long parity" begin
        n = 200
        # Deterministic 6 base binary traits + duplicate (y7=y1), complement (y8=1-y2), rare (y9)
        Y0 = Matrix{Float64}(undef, 6, n)
        for i in 1:n
            Y0[1, i] = Float64(mod(i, 2) == 0)
            Y0[2, i] = Float64(mod(i, 3) != 0)
            Y0[3, i] = Float64(mod(i * 5 + 1, 7) < 4)
            Y0[4, i] = Float64(mod(i * 3 + 2, 11) < 5)
            Y0[5, i] = Float64(mod(i * 7 + 3, 13) < 7)
            Y0[6, i] = Float64(mod(i * 11 + 5, 17) < 8)
        end
        Y = Matrix{Union{Missing,Float64}}(vcat(
            Y0,
            Y0[1:1, :],
            1.0 .- Y0[2:2, :],
            reshape(Float64.((1:n) .<= 3), 1, :),
        ))
        p = size(Y, 1)
        for j in 1:p, i in 1:n
            (i * 7 + j * 13) % 23 == 0 && (Y[j, i] = missing)
        end
        tnames = ["y$j" for j in 1:p]

        scr_w = screen_gllvmTMB(Y; family = Binomial(), trait_names = tnames, latent_rank = 1)
        tr = screen_table(scr_w, :traits)
        pr = screen_table(scr_w, :pairs)

        @test tr.trait == tnames
        @test tr.severity[9] == "strong"
        @test tr.status[9] == "WARN"
        # (3*7 + 9*13) % 23 == 0 masks Y[9, 3], leaving 2 observed ones
        @test tr.n_success[9] == 2.0
        @test tr.minority_count[9] == 2.0

        # Exact analytical check for every trait
        for j in 1:p
            obs = [Y[j, i] for i in 1:n if !ismissing(Y[j, i])]
            ns = sum(obs)
            nf = length(obs) - ns
            prev = ns / length(obs)
            @test tr.n_obs[j] == length(obs)
            @test tr.n_valid[j] == length(obs)
            @test tr.n_units[j] == length(obs)
            @test tr.n_success[j] == ns
            @test tr.n_failure[j] == nf
            @test tr.prevalence[j] ≈ prev atol = 1e-14
            @test tr.minority_count[j] == min(ns, nf)
            @test tr.minority_rate[j] ≈ min(prev, 1 - prev) atol = 1e-14
            @test tr.info_fraction[j] ≈ 4 * prev * (1 - prev) atol = 1e-14
        end

        # Duplicate (y1, y7) and complement (y2, y8) pairs
        dup_idx = findfirst(k -> pr.trait_i[k] == "y1" && pr.trait_j[k] == "y7", eachindex(pr.status))
        comp_idx = findfirst(k -> pr.trait_i[k] == "y2" && pr.trait_j[k] == "y8", eachindex(pr.status))
        @test pr.status[dup_idx] == "FAIL" && pr.severity[dup_idx] == "duplicate"
        @test pr.discordant_n[dup_idx] == 0
        @test pr.hamming_rate[dup_idx] == 0.0
        @test pr.phi[dup_idx] ≈ 1.0 atol = 1e-14
        @test pr.status[comp_idx] == "FAIL" && pr.severity[comp_idx] == "complement"
        @test pr.discordant_n[comp_idx] == pr.n_pair[comp_idx]
        @test pr.hamming_rate[comp_idx] == 1.0
        @test pr.phi[comp_idx] ≈ -1.0 atol = 1e-14

        # Wide-vs-long parity on the exact same data
        y_long = Union{Missing,Float64}[]
        t_long = String[]
        u_long = Int[]
        for i in 1:n, j in 1:p
            push!(y_long, Y[j, i])
            push!(t_long, tnames[j])
            push!(u_long, i)
        end
        scr_l = screen_gllvmTMB(y_long, t_long; family = Binomial(), unit = u_long, latent_rank = 1)
        for tab in (:traits, :pairs, :units, :response_dependencies)
            tw = screen_table(scr_w, tab)
            tl = screen_table(scr_l, tab)
            for col in keys(tw)
                @test isequal(getproperty(tw, col), getproperty(tl, col))
            end
        end
        @test screen_table(scr_w, :settings).source_shape == ["wide_traits"]
        @test screen_table(scr_l, :settings).source_shape == ["long"]
    end

    @testset "family and link variants (types, Strings, Symbols)" begin
        Y = Float64[0 1 0 1 0 1 0 1; 0 0 1 1 0 1 1 0]
        for (fam, lnk, exp_lnk) in (
            (Binomial(), LogitLink(), "logit"),
            (Binomial(), ProbitLink(), "probit"),
            (Binomial(), CLogLogLink(), "cloglog"),
            (Bernoulli(), LogitLink(), "logit"),
            ("binomial", "probit", "probit"),
            (:binomial, :cloglog, "cloglog"),
        )
            s = screen_gllvmTMB(Y; family = fam, link = lnk)
            st = screen_table(s, :settings)
            @test st.family == ["binomial"]
            @test st.link == [exp_lnk]
            @test all(==("WARN"), screen_table(s, :traits).status) # n=8 => minority=4 < 5
        end

        for (fam, lnk) in (
            (Binomial(), IdentityLink()),
            (Binomial(), :cauchit),
            (Poisson(), LogitLink()),
            (Normal(), LogitLink()),
            (Gamma(), LogitLink()),
            ("poisson", "log"),
            (:poisson, :log),
        )
            s = screen_gllvmTMB(Y; family = fam, link = lnk)
            @test all(==("NOT_CHECKED"), screen_table(s, :traits).status)
            @test isempty(screen_table(s, :pairs).status)
        end
    end

    @testset "edge cases: constants, all-missing trait, NaN/Inf, Bool, single trait, custom thresholds, weights, X" begin
        # Two all-zero traits and one all-one trait -> constant FAIL + duplicate/complement pairs
        Y_const = Float64[zeros(1, 10); zeros(1, 10); ones(1, 10)]
        sc = screen_gllvmTMB(Y_const; trait_names = ["z1", "z2", "o1"])
        tc = screen_table(sc, :traits)
        @test tc.status == ["FAIL", "FAIL", "FAIL"]
        @test tc.severity == ["constant", "constant", "constant"]
        pc = screen_table(sc, :pairs)
        @test pc.severity == ["duplicate", "complement", "complement"]
        @test all(ismissing, pc.phi)

        # One all-missing trait alongside valid traits
        Y_allna = Matrix{Union{Missing,Float64}}(undef, 3, 24)
        Y_allna[1, :] .= missing
        Y_allna[2, :] .= repeat([0.0, 1.0], 12)
        Y_allna[3, :] .= repeat([0.0, 0.0, 1.0, 1.0], 6)
        sna = screen_gllvmTMB(Y_allna; trait_names = ["allna", "t2", "t3"])
        tna = screen_table(sna, :traits)
        @test tna.n_obs[1] == 0
        @test tna.status[1] == "FAIL" && tna.severity[1] == "invalid"
        @test tna.status[2] == "PASS" && tna.status[3] == "PASS"
        pna = screen_table(sna, :pairs)
        @test pna.severity[1] == "no_overlap" && pna.status[1] == "NOT_CHECKED"
        @test pna.severity[2] == "no_overlap" && pna.status[2] == "NOT_CHECKED"
        @test pna.status[3] == "PASS"

        # NaN treated as missing; Inf flagged as invalid
        Y_nan = Float64[NaN 1 0 1 0 1; 0 1 0 1 0 1]
        snan = screen_gllvmTMB(Y_nan)
        @test screen_table(snan, :traits).n_obs == [5, 6]
        @test screen_table(snan, :traits).invalid_n == [0, 0]

        Y_inf = Float64[Inf 1 0 1 0 1; 0 1 0 1 0 1]
        sinf = screen_gllvmTMB(Y_inf)
        @test screen_table(sinf, :traits).invalid_n == [1, 0]
        @test screen_table(sinf, :traits).status[1] == "FAIL"

        # BitMatrix / Bool input
        Y_bool = BitMatrix([0 1 0 1 0 1; 0 0 1 1 0 1] .== 1)
        s_bool = screen_gllvmTMB(Y_bool)
        s_flt = screen_gllvmTMB(Float64.(Y_bool))
        @test isequal(screen_table(s_bool, :traits), screen_table(s_flt, :traits))
        @test isequal(screen_table(s_bool, :pairs), screen_table(s_flt, :pairs))

        # Single-trait matrix
        s1 = screen_gllvmTMB(reshape(repeat([0.0, 1.0], 12), 1, 24))
        @test length(screen_table(s1, :traits).trait) == 1
        @test isempty(screen_table(s1, :pairs).status)
        @test screen_table(s1, :response_dependencies).status == ["NOT_CHECKED"]

        # Imbalance / extreme_imbalance INFO thresholds with large denominator support
        Y_imb = Matrix{Float64}(undef, 2, 1000)
        Y_imb[1, :] .= vcat(ones(15), zeros(985))   # prev = 0.015 < 0.02, minority = 15 >= 10 -> extreme_imbalance
        Y_imb[2, :] .= vcat(ones(40), zeros(960))   # prev = 0.04 < 0.05, minority = 40 >= 10 -> imbalance
        simb = screen_gllvmTMB(Y_imb)
        timb = screen_table(simb, :traits)
        @test timb.status == ["INFO", "INFO"]
        @test timb.severity == ["extreme_imbalance", "imbalance"]

        # Unit weights (N = 1) still run Bernoulli pairwise & affine screening
        Y2 = Float64[0 1 0 1 0 1 0 1; 0 0 1 1 0 1 1 0]
        sw1 = screen_gllvmTMB(Y2; weights = ones(size(Y2)))
        @test screen_table(sw1, :traits).response_mode == ["weights", "weights"]
        @test screen_table(sw1, :pairs).status == ["WARN"]
        @test screen_table(sw1, :pairs).discordant_n == [4]
        @test screen_table(sw1, :response_dependencies).status == ["PASS"]

        # 1D Vector X covariate + non-finite X
        sx = screen_gllvmTMB(Y2; X = collect(1.0:8.0))
        dx = screen_table(sx, :design)
        @test dx.status[findfirst(==("fixed_effect_rank"), dx.component)] == "PASS"

        x_bad = [1.0, NaN, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        sx_bad = screen_gllvmTMB(Y2; X = x_bad)
        dx_bad = screen_table(sx_bad, :design)
        @test dx_bad.status[findfirst(==("fixed_effect_rank"), dx_bad.component)] == "NOT_CHECKED"

        # Base.show smoke test
        txt = sprint(show, sc)
        @test occursin("gllvmTMB pre-fit response screen", txt)
        @test occursin("FAIL", txt)
    end
end
