using GLLVModels, Test
using DelimitedFiles
using Distributions: NegativeBinomial, Gamma, Beta

# Scorecard row miss_miss_control, missing-response cells for the dispersion
# families. gllvmTMB estimates one dispersion per trait. fit_gllvm_mi does not
# (one scalar), so these cells do not use mi(). They use the existing grouped
# fitters, which already take disp_group = :species and missing responses:
#
#   R: gllvmTMB(value ~ 0 + trait + latent(0 + trait | site, d = 1, unique = FALSE),
#        family = nbinom2() / Gamma(link = "log") / Beta(link = "logit"),
#        unit = "site", missing = miss_control(response = "include" or "drop"))
#   Julia: fit_gllvm(Y; family, K = 1, disp_group = :species)
#
# Y keeps the missing cells. R's "drop" removes those rows before the fit
# (11 rows, including every trait at site 15). The masked Julia fit matches
# that reduced fit on every quantity this file asserts. Comparator
# |a-b| <= 1e-6 + 1e-4*max(|a|,|b|).
#
# Not asserted, on purpose (see the PR comment, DECISIONS proposal):
# NB2 phi.t1 and phi.t2 (Poisson limit; R and Julia both exceed 1e8 and disagree),
# Beta phi.t3 (same flat upper end), and the Beta include logLik (gllvmTMB
# warns that this reported logLik is not the Laplace value).

const _FIXTURE = joinpath(@__DIR__, "..", "fixtures", "parity_miss_miss_control")

_within(a, b) = abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))

function _rvalue(est, component, name)
    hit = findfirst(i -> string(est[i, 1]) == component && string(est[i, 2]) == name,
                    1:size(est, 1))
    hit === nothing && error("missing R quantity $component / $name")
    return Float64(est[hit, 3])
end

_cell(v) = v isa AbstractString ? missing : Float64(v)

function _load_y(tag)
    ys = readdlm(joinpath(_FIXTURE, tag * "_y_sites.csv"), ',', header = true)[1]
    n, p = size(ys)
    Y = Matrix{Union{Missing,Float64}}(undef, p, n)
    for s in 1:n, t in 1:p
        Y[t, s] = _cell(ys[s, t])
    end
    return Y
end

function _check(fit, disp, est; skip = String[])
    Lj = vec(fit.Λ)
    Lr = [_rvalue(est, "loading", "L$k") for k in 1:3]
    if Lj[1] * Lr[1] < 0
        Lj = .-Lj
    end
    checks = Pair{String,Tuple{Float64,Float64}}[
        "traitt1" => (fit.β[1], _rvalue(est, "coef", "traitt1")),
        "traitt2" => (fit.β[2], _rvalue(est, "coef", "traitt2")),
        "traitt3" => (fit.β[3], _rvalue(est, "coef", "traitt3")),
        "phi.t1" => (disp[1], _rvalue(est, "phi", "phi.t1")),
        "phi.t2" => (disp[2], _rvalue(est, "phi", "phi.t2")),
        "phi.t3" => (disp[3], _rvalue(est, "phi", "phi.t3")),
        "L.1" => (Lj[1], Lr[1]),
        "L.2" => (Lj[2], Lr[2]),
        "L.3" => (Lj[3], Lr[3]),
        "logLik" => (fit.loglik, _rvalue(est, "logLik", "logLik")),
    ]
    for (name, (a, b)) in checks
        name in skip && continue
        @test _within(a, b)
    end
end

function _pin(tag, family, disp_of; include_skip = String[], drop_skip = String[])
    Y = _load_y(tag)
    @test count(ismissing, Y) == 11
    @test count(s -> all(ismissing, view(Y, :, s)), 1:size(Y, 2)) == 1
    fit = fit_gllvm(Y; family = family, K = 1, disp_group = :species)
    @test fit.converged
    disp = disp_of(fit)
    @test length(disp) == 3
    inc = readdlm(joinpath(_FIXTURE, tag * "_include_r_estimates.csv"), ',', header = true)[1]
    drp = readdlm(joinpath(_FIXTURE, tag * "_drop_r_estimates.csv"), ',', header = true)[1]
    _check(fit, disp, inc; skip = include_skip)
    _check(fit, disp, drp; skip = drop_skip)
end

@testset "miss_miss_control per-trait dispersion missing-response pins" begin
    @testset "Gamma include and drop" begin
        _pin("gamma", Gamma(), fit -> fit.α)
    end
    @testset "NB2 include and drop" begin
        _pin("nb2", NegativeBinomial(), fit -> fit.r_group;
             include_skip = ["phi.t1", "phi.t2"],
             drop_skip = ["phi.t1", "phi.t2"])
    end
    @testset "Beta include and drop" begin
        _pin("beta", Beta(), fit -> fit.φ;
             include_skip = ["phi.t3", "logLik"],
             drop_skip = ["phi.t3"])
    end
end
