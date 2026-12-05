using GLLVModels, Test, DelimitedFiles, LinearAlgebra

# Numeric drivers for scorecard rows ext_slope_sd_ci and ext_profile_phylo_signal.
# R outputs are the committed fixture (generate.R). The scorecard comparator is
# |a-b| <= 1e-6 + 1e-4*max(|a|,|b|). Cross-engine pairs are printed and are not
# asserted: the two rows do not share an estimand (see the PR DECISIONS proposal).

const _FIX = joinpath(@__DIR__, "..", "fixtures", "parity_ext_slope_phylo_1205")

scorecard_close(a::Real, b::Real) =
    abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))

function _read_csv(path)
    lines = readlines(path)
    header = String.(split(lines[1], ","))
    body = [String.(split(line, ",")) for line in lines[2:end] if !isempty(line)]
    return header, body
end

function _col(header, body, name)
    j = findfirst(==(name), header)
    j === nothing && error("column $name missing from $header")
    return [row[j] for row in body]
end

@testset "parity ext_slope_sd_ci, ext_profile_phylo_signal" begin
    @testset "scorecard comparator" begin
        @test scorecard_close(1.0, 1.0)
        @test scorecard_close(1.0, 1.0 + 1e-6 + 1e-4)
        @test !scorecard_close(1.0, 1.02)
        @test !scorecard_close(0.0, 1e-4)
    end

    @testset "ext_slope_sd_ci driver" begin
        sh, sb = _read_csv(joinpath(_FIX, "slope_data.csv"))
        session = _col(sh, sb, "session_id")
        trait = _col(sh, sb, "trait")
        indiv = _col(sh, sb, "individual")
        xval = parse.(Float64, _col(sh, sb, "x"))
        yval = parse.(Float64, _col(sh, sb, "value"))
        sessions = unique(session)
        n = length(sessions)
        Y = zeros(2, n)
        Zx = zeros(n)
        grouping = Vector{String}(undef, n)
        for (j, s) in enumerate(sessions)
            idx = findall(==(s), session)
            @test length(idx) == 2
            grouping[j] = indiv[idx[1]]
            Zx[j] = xval[idx[1]]
            @test all(==(Zx[j]), xval[idx])
            for i in idx
                r = trait[i] == "t1" ? 1 : trait[i] == "t2" ? 2 : error(trait[i])
                Y[r, j] = yval[i]
            end
        end
        Z = [ones(n) Zx]

        ch, cb = _read_csv(joinpath(_FIX, "slope_ci.csv"))
        r_trait = _col(ch, cb, "trait")
        r_est = parse.(Float64, _col(ch, cb, "estimate"))
        r_lo = parse.(Float64, _col(ch, cb, "lower"))
        r_hi = parse.(Float64, _col(ch, cb, "upper"))
        r_method = _col(ch, cb, "method")
        @test r_trait == ["t1", "t2"]
        @test all(==("total"), _col(ch, cb, "component"))
        @test all(==("wald_log_scale_adreport"), r_method)
        @test all(r_lo .> 0) && all(r_lo .<= r_est) && all(r_est .<= r_hi)

        fit = fit_gaussian_random_slope(Y, grouping, Z; K = 1)
        @test fit.converged
        @test fit.q == 2
        @test_throws ArgumentError slope_sd_ci(fit, Y, grouping, Z; level = 1.5)
        ci = slope_sd_ci(fit, Y, grouping, Z)
        @test length(ci) == 2
        @test ci[2].transform === :log
        @test ci[2].method === :transformed_wald
        @test ci[2].pd_hessian
        @test 0 < ci[2].lower <= ci[2].estimate <= ci[2].upper
        # k = 1 is the shared random-intercept SD. R's saved rows are slope SDs
        # (term x), so the cross-engine comparison uses k = 2.
        for t in 1:2
            for (name, a, b) in (("estimate", ci[2].estimate, r_est[t]),
                                 ("lower", ci[2].lower, r_lo[t]),
                                 ("upper", ci[2].upper, r_hi[t]))
                d = abs(a - b)
                rel = d / max(abs(a), abs(b))
                println("ext_slope_sd_ci trait=$(r_trait[t]) $name julia=$a r=$b abs=$d rel=$rel close=$(scorecard_close(a, b))")
            end
        end
    end

    @testset "ext_profile_phylo_signal driver" begin
        ph, pb = _read_csv(joinpath(_FIX, "phylo_data.csv"))
        site = parse.(Int, _col(ph, pb, "site"))
        species = _col(ph, pb, "species")
        ptrait = _col(ph, pb, "trait")
        pvalue = parse.(Float64, _col(ph, pb, "value"))
        C = readdlm(joinpath(_FIX, "phylo_corr.csv"), ',')
        @test size(C) == (8, 8)
        @test isposdef(Symmetric(C))

        # fit_gaussian_gllvm requires n_sites ≥ p. This design has 4 sites, so
        # the Julia call uses tips sp1 and sp2 (the leading 2×2 correlation
        # block) and trait t1. R's rows are per trait, not per tip.
        tips = ["sp1", "sp2"]
        C2 = C[1:2, 1:2]
        Y = zeros(2, 4)
        for i in eachindex(pvalue)
            ptrait[i] == "t1" || continue
            r = findfirst(==(species[i]), tips)
            r === nothing && continue
            Y[r, site[i]] = pvalue[i]
        end
        @test all(!=(0.0), Y)

        ih, ib = _read_csv(joinpath(_FIX, "phylo_profile_ci.csv"))
        r_formula = _col(ih, ib, "formula")
        r_trait = _col(ih, ib, "trait")
        r_H2 = parse.(Float64, _col(ih, ib, "H2"))
        r_lo = parse.(Float64, _col(ih, ib, "lower"))
        r_hi = parse.(Float64, _col(ih, ib, "upper"))
        r_method = _col(ih, ib, "method")
        @test r_formula == ["wald_indep", "wald_indep", "profile_latent_unique", "profile_latent_unique"]
        @test r_trait == ["t1", "t2", "t1", "t2"]
        @test r_method == ["wald(numeric)", "wald(numeric)", "profile", "profile"]
        @test all(0 .<= r_H2) && all(r_H2 .<= 1)
        @test all(r_lo .<= r_H2) && all(r_H2 .<= r_hi)

        status = read(joinpath(_FIX, "phylo_call_status.csv"), String)
        @test occursin("Multi-component", status)
        @test occursin("log_sd_phy_diag", status)
        curve_txt = read(joinpath(_FIX, "phylo_curve.csv"), String)
        @test occursin("phylo_signal:t1", curve_txt)
        @test occursin("profile_latent_unique", curve_txt)

        vh, vb = _read_csv(joinpath(_FIX, "phylo_total_variance.csv"))
        @test _col(vh, vb, "tier") == ["phy", "phy"]
        @test _col(vh, vb, "method") == ["profile", "profile"]
        r_tv = parse.(Float64, _col(vh, vb, "estimate"))
        r_tv_lo = parse.(Float64, _col(vh, vb, "lower"))
        r_tv_hi = parse.(Float64, _col(vh, vb, "upper"))
        @test all(r_tv_lo .>= 0) && all(r_tv_lo .<= r_tv) && all(r_tv .<= r_tv_hi)

        fit = fit_gaussian_gllvm(Y; K = 1, has_phy_unique = true, Σ_phy = C2)
        @test fit.converged
        @test_throws ArgumentError profile_phylo_signal(fit, 0; y = Y, Σ_phy = C2)
        H = phylo_signal(fit; Σ_phy = C2)
        @test length(H) == 2
        @test all(h -> 0 <= h <= 1, H)

        pci = profile_ci_phylo_signal(fit, 1; y = Y, Σ_phy = C2, max_expand = 8, max_bisect = 12)
        @test pci.method === :profile
        @test 0 <= pci.lower <= pci.estimate <= pci.upper <= 1
        @test isapprox(pci.estimate, H[1]; rtol = 1e-8)

        pcurve = profile_phylo_signal(fit, 1; y = Y, Σ_phy = C2,
                                      max_expand = 6, max_bisect = 8, profile_iterations = 80)
        @test pcurve.method === :profile
        @test isfinite(pcurve.estimate) && isfinite(pcurve.lower) && isfinite(pcurve.upper)
        @test isapprox(pcurve.estimate, fit.pars.σ_phy[1]; rtol = 1e-8)
        @test length(pcurve.theta) >= 1

        ptv = profile_ci_total_variance(fit, 1; y = Y, Σ_phy = C2, max_expand = 8, max_bisect = 12)
        @test ptv.method === :profile
        @test isfinite(ptv.estimate) && ptv.lower <= ptv.estimate <= ptv.upper

        println("ext_profile_phylo_signal julia_H2_sp1=$(pci.estimate) lower=$(pci.lower) upper=$(pci.upper) method=$(pci.method)")
        println("ext_profile_phylo_signal julia_sigma_phy_sp1=$(pcurve.estimate) lower=$(pcurve.lower) upper=$(pcurve.upper)")
        println("ext_profile_phylo_signal julia_total_variance_sp1=$(ptv.estimate) lower=$(ptv.lower) upper=$(ptv.upper)")
        for i in 1:4
            d = abs(pci.estimate - r_H2[i])
            rel = d / max(abs(pci.estimate), abs(r_H2[i]))
            println("ext_profile_phylo_signal H2 julia_sp1 vs R $(r_formula[i]) $(r_trait[i]) abs=$d rel=$rel close=$(scorecard_close(pci.estimate, r_H2[i]))")
        end
        for i in 1:2
            d = abs(ptv.estimate - r_tv[i])
            rel = d / max(abs(ptv.estimate), abs(r_tv[i]))
            println("ext_profile_phylo_signal total_variance julia_sp1 vs R phy t$i abs=$d rel=$rel close=$(scorecard_close(ptv.estimate, r_tv[i]))")
        end
    end
end
