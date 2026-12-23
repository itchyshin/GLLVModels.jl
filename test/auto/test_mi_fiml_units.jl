# fit_gaussian_mi_fiml: the fit must not depend on the units or origin of y, x or Z.
#
# Maths: docs/dev-log/decisions/mi-fiml-units.md. Under x* = α + c x, y*_t = d_t + e y_t and
# Z*_j = h_j + g_j Z_j the parameters move by a known affine map and the log-likelihood changes
# by -n_x log|c| - N_y log|e| (n_x observed predictor values, N_y observed response cells).
# Before this change L-BFGS ran on the data as given: with x in thousandths or in thousands the
# fit stopped short of the maximum (converged = false), and with x or y in millionths it could
# report converged = true tens to thousands of log-likelihood units below the maximum. The
# fitter now works in standard units and maps the estimates back.

using Test, GLLVModels, LinearAlgebra, Random, Statistics, ForwardDiff
using StableRNGs: StableRNG
using StatsModels: @formula

const _G_fu = GLLVModels

_fu_tf(v, sh, c) = ismissing(v) ? missing : sh + c * v

# p × n responses, a site-level predictor with `nmx` missing values, q auxiliary covariates.
# `fy` is the share of missing response cells; `empty` names sites with no observed response;
# `b` is the slope of every trait on x.
function _fu_data(seed; p, n, K, q, nmx, fy = 0.0, empty = Int[], b = 0.7)
    rng = StableRNG(seed)
    Z = q == 0 ? nothing : randn(rng, n, q)
    γ = q == 0 ? Float64[] : [0.6, -0.4][1:q]
    x = 0.4 .+ (q == 0 ? zeros(n) : Z * γ) .+ 0.8 .* randn(rng, n)
    Λ = 0.6 .* (2 .* rand(rng, p, K) .- 1)
    Y = randn(rng, p) .+ b .* x' .+ Λ * randn(rng, K, n) .+ 0.5 .* randn(rng, p, n)
    xm = Vector{Union{Missing,Float64}}(x)
    xm[randperm(rng, n)[1:nmx]] .= missing
    (fy == 0 && isempty(empty)) && return Y, xm, Z
    Ym = Matrix{Union{Missing,Float64}}(Y)
    for s in 1:n, t in 1:p
        rand(rng) < fy && (Ym[t, s] = missing)
    end
    Ym[:, empty] .= missing
    return Ym, xm, Z
end

# What the fitter hands to its objective, in the units of the data.
function _fu_raw(Y, x, Z)
    p, n = size(Y)
    yobs = [!ismissing(v) for v in Y]
    isobs = [!ismissing(v) for v in x]
    yraw = [yobs[t, s] ? Float64(Y[t, s]) : 0.0 for t in 1:p, s in 1:n]
    xraw = [isobs[s] ? Float64(x[s]) : 0.0 for s in 1:n]
    oidx = all(yobs) ? nothing : [findall(view(yobs, :, s)) for s in 1:n]
    return yraw, yobs, xraw, isobs, Z === nothing ? nothing : Matrix{Float64}(Z), oidx
end

_fu_pack(r) = vcat(r.a, r.b_x, r.μ_x, r.γ, log(r.σ_x), log(r.σ_eps), vec(r.Λ))

# Root mean square of the cells `W` of y about per-trait least-squares lines on x with one slope.
function _fu_spread(y, x, W)
    p, n = size(y)
    xm = [sum(x[s] for s in 1:n if W[t, s]) / count(W[t, :]) for t in 1:p]
    ym = [sum(y[t, s] for s in 1:n if W[t, s]) / count(W[t, :]) for t in 1:p]
    num = den = 0.0
    for t in 1:p, s in 1:n
        W[t, s] || continue
        num += (x[s] - xm[t]) * (y[t, s] - ym[t])
        den += (x[s] - xm[t])^2
    end
    slope = num / den
    return sqrt(sum((y[t, s] - ym[t] - slope * (x[s] - xm[t]))^2 for t in 1:p, s in 1:n if W[t, s]) / count(W))
end

@testset "fit_gaussian_mi_fiml: units of y, x and Z" begin

    @testset "standard units: data, parameter map, likelihood constant (seed $seed)" for
            (seed, p, n, K, q, fy) in ((101, 4, 60, 1, 0, 0.0), (102, 5, 90, 2, 2, 0.15), (103, 3, 40, 1, 1, 0.3))
        Y, x, Z = _fu_data(seed; p, n, K, q, nmx = 9, fy)
        # ordinary data moved to awkward units, so that the map has something to do
        Y = _fu_tf.(Y, -300.0, 20.0); x = _fu_tf.(x, 5000.0, 100.0)
        Z === nothing || (Z = 2000.0 .+ 5.0 .* Z)
        yraw, yobs, xraw, isobs, Zraw, oidx = _fu_raw(Y, x, Z)
        u = _G_fu._mi_fiml_standardise(yraw, yobs, xraw, isobs, Zraw, K)

        # the data in standard units
        @test abs(mean(u.x[isobs])) < 1e-12
        @test std(u.x[isobs]) ≈ 1 rtol = 1e-12
        @test all(iszero, u.x[.!isobs])
        @test all(abs(sum(u.y[t, :]) / count(yobs[t, :])) < 1e-12 for t in 1:p)
        # y has unit spread about its lines on x, over the cells whose x is observed
        W = [yobs[t, s] && isobs[s] for t in 1:p, s in 1:n]
        @test _fu_spread(u.y, u.x, W) ≈ 1 rtol = 1e-12
        @test all(iszero, u.y[.!yobs])
        if q > 0
            @test all(abs(mean(u.Z[:, j])) < 1e-12 for j in 1:q)
            @test all(isapprox(std(u.Z[:, j]), 1; rtol = 1e-12) for j in 1:q)
        else
            @test u.Z === nothing
        end
        @test u.x_m ≈ mean(xraw[isobs]) && u.x_s ≈ std(xraw[isobs])

        # the same likelihood at any parameter value, not only at the maximum
        nll_raw(θ) = _G_fu._mi_fiml_nll(θ, yraw, xraw, isobs, Zraw, p, n, K, q, oidx)
        nll_std(θ) = _G_fu._mi_fiml_nll(θ, u.y, u.x, isobs, u.Z, p, n, K, q, oidx)
        npar = p + 4 + q + p * K
        @test size(u.A) == (npar, npar) && length(u.k) == npar
        rng = StableRNG(seed + 1000)
        for _ in 1:4
            θs = 0.4 .* randn(rng, npar)
            θ = u.A * θs .+ u.k
            @test nll_raw(θ) ≈ nll_std(θs) + u.ll_shift rtol = 1e-10
            # gradient and Hessian in the two sets of units: g_s = A' g and H_s = A' H A, which
            # is the rule V = A V_s A' for the inverse information (standard errors)
            gs = ForwardDiff.gradient(nll_std, θs)
            @test u.A' * ForwardDiff.gradient(nll_raw, θ) ≈ gs rtol = 1e-7
            Hs = ForwardDiff.hessian(nll_std, θs)
            @test u.A' * ForwardDiff.hessian(nll_raw, θ) * u.A ≈ Hs rtol = 1e-7
        end
        # the constant: log of the scale of x per observed x, log of the scale of y per observed
        # cell, both computed here from the data as given
        @test u.ll_shift ≈ count(isobs) * log(std(xraw[isobs])) +
                           count(yobs) * log(_fu_spread(yraw, xraw, W)) rtol = 1e-12
    end

    # One fit in ordinary units against refits of the same data in other units.
    # (label, α, c for x; shift per trait index and scale for y; shift per column index and scale for Z)
    units = (
        ("x in millionths",              0.0, 1e-6,   0.0, 1.0,     0.0, 1.0),
        ("x times 1e5",                  0.0, 1e5,    0.0, 1.0,     0.0, 1.0),
        ("x as 50 + 0.01 x",            50.0, 0.01,   0.0, 1.0,     0.0, 1.0),
        ("x as (x + 50) * 1000",         5e4, 1e3,    0.0, 1.0,     0.0, 1.0),
        ("x with the sign changed",      0.0, -1.0,   0.0, 1.0,     0.0, 1.0),
        ("y in millionths",              0.0, 1.0,    0.0, 1e-6,    0.0, 1.0),
        ("y times 1e6",                  0.0, 1.0,    0.0, 1e6,     0.0, 1.0),
        ("y as 250 t + 30 y",            0.0, 1.0,  250.0, 30.0,    0.0, 1.0),
        ("Z times 1000",                 0.0, 1.0,    0.0, 1.0,     0.0, 1e3),
        ("Z as 2000 j + 5 Z",            0.0, 1.0,    0.0, 1.0,  2000.0, 5.0),
        ("x, y and Z together",       5000.0, 100.0, 250.0, 30.0, 2000.0, 5.0),
    )
    cases = (
        (name = "K = 1, x ~ 1, complete y",           seed = 201, p = 4, n = 60,  K = 1, q = 0, nmx = 12, fy = 0.0,  empty = Int[], response = nothing,   b = 0.7),
        (name = "K = 1, x ~ z, missing y",            seed = 202, p = 4, n = 55,  K = 1, q = 1, nmx = 11, fy = 0.1,  empty = Int[], response = "include", b = 0.7),
        # site 7 has x but no response, site 19 has neither
        (name = "K = 2, x ~ z + w, missing y",        seed = 203, p = 6, n = 110, K = 2, q = 2, nmx = 18, fy = 0.1,  empty = [7, 19], response = "include", b = 0.7),
        (name = "K = 3, x ~ z + w",                   seed = 204, p = 7, n = 160, K = 3, q = 2, nmx = 16, fy = 0.05, empty = Int[], response = "include", b = 0.7),
        (name = "response = drop, two empty sites",   seed = 205, p = 3, n = 40,  K = 1, q = 1, nmx = 8,  fy = 0.1,  empty = [3, 21], response = "drop",  b = 0.7),
        (name = "K = 2, x ~ z, slope 60 residual SDs", seed = 206, p = 5, n = 90,  K = 2, q = 1, nmx = 20, fy = 0.1,  empty = Int[], response = "include", b = 30.0),
    )
    @testset "$(c.name)" for c in cases
        Y, x, Z = _fu_data(c.seed; c.p, c.n, c.K, c.q, c.nmx, c.fy, c.empty, c.b)
        form = c.q == 0 ? @formula(x ~ 1) : c.q == 1 ? @formula(x ~ z) : @formula(x ~ z + w)
        fit(yy, xx, ZZ) = c.response === nothing ? fit_gaussian_mi_fiml(yy, xx; K = c.K, Z = ZZ) :
            fit_gaussian_mi_fiml(yy, xx; K = c.K, Z = ZZ, impute = impute_model(form),
                                 missing = miss_control(response = c.response, predictor = "model"))
        f0 = fit(Y, x, Z)
        @test f0.converged
        ks = f0.kept_sites
        c.response == "drop" && @test length(ks) == c.n - 2
        n_x = count(!ismissing, x[ks]); N_y = count(!ismissing, Y[:, ks])
        mis = findall(ismissing, x[ks]); obs = findall(!ismissing, x[ks])
        S0 = f0.Λ * f0.Λ'
        # a site with neither a response nor x is imputed by the covariate-model mean
        bare = [s for s in mis if all(ismissing, Y[:, ks[s]])]
        @test length(bare) == (c.seed == 203 ? 1 : 0)
        for s in bare
            @test f0.eblup_x[s] ≈ f0.μ_x + dot(Z[ks[s], :], f0.γ) rtol = 1e-10
        end
        @testset "$lab" for (lab, ax, cx, dy, ey, hz, gz) in units
            (c.q == 0 && (hz != 0 || gz != 1) && ax == 0) && continue
            Yt = permutedims(hcat([_fu_tf.(Y[t, :], dy * t, ey) for t in 1:c.p]...))
            any(ismissing, Yt) || (Yt = Float64.(Yt))
            xt = _fu_tf.(x, ax, cx)
            Zt = Z === nothing ? nothing : hcat([hz * j .+ gz .* Z[:, j] for j in 1:c.q]...)
            f1 = fit(Yt, xt, Zt)
            @test f1.converged
            @test f1.kept_sites == ks
            @test f1.n_missing == f0.n_missing && f1.n_missing_y == f0.n_missing_y
            # the log-likelihood changes by the known constant only
            @test f1.logLik + n_x * log(abs(cx)) + N_y * log(abs(ey)) ≈ f0.logLik atol = 1e-7
            # every estimate, moved back to the ordinary units
            @test f1.b_x * cx / ey ≈ f0.b_x rtol = 1e-6
            @test [(f1.a[t] - dy * t + ax * f1.b_x) / ey for t in 1:c.p] ≈ f0.a rtol = 1e-6 atol = 1e-6
            @test f1.σ_eps / abs(ey) ≈ f0.σ_eps rtol = 1e-6
            @test f1.σ_x / abs(cx) ≈ f0.σ_x rtol = 1e-6
            @test (f1.Λ * f1.Λ') ./ ey^2 ≈ S0 rtol = 1e-6 atol = 1e-7
            @test [f1.γ[j] * gz / cx for j in 1:c.q] ≈ f0.γ rtol = 1e-6 atol = 1e-7
            @test (f1.μ_x - ax + sum(Float64[hz * j * f1.γ[j] for j in 1:c.q])) / cx ≈ f0.μ_x rtol = 1e-6 atol = 1e-6
            # imputed values move as x does; observed values come back exactly as given
            @test (f1.eblup_x[mis] .- ax) ./ cx ≈ f0.eblup_x[mis] rtol = 1e-6 atol = 1e-6
            @test f1.eblup_x[obs] == Float64.(xt[ks][obs])
        end
    end

    @testset "ordinary units: the fit before this change, within optimiser tolerance" begin
        # Values returned by the fitter at commit a16996a22 (before this change; Julia 1.13.1,
        # Linux x86_64) for the same data, printed to 15 significant digits.
        mc = miss_control(response = "include", predictor = "model")
        Y, x, Z = _fu_data(202; p = 4, n = 55, K = 1, q = 1, nmx = 11, fy = 0.1)
        f = fit_gaussian_mi_fiml(Y, x; K = 1, Z = Z, missing = mc, impute = impute_model(@formula(x ~ z)))
        @test f.converged
        @test f.logLik ≈ -233.451568312698 atol = 1e-8
        @test f.b_x ≈ 0.665200380490726 rtol = 1e-6
        @test f.μ_x ≈ 0.756920480481412 rtol = 1e-6
        @test f.σ_x ≈ 0.839722181167386 rtol = 1e-6
        @test f.σ_eps ≈ 0.506765369760574 rtol = 1e-6
        @test f.γ ≈ [0.591163292522768] rtol = 1e-6
        @test f.a ≈ [0.443669411341008, -1.57710988201918, -1.20111178060371, 1.62420970410054] rtol = 1e-6
        @test diag(f.Λ * f.Λ') ≈ [0.053492408148631, 0.128424958808412, 0.117256111835934, 0.188863409775584] rtol = 1e-6
        @test f.eblup_x[findall(ismissing, x)] ≈ [1.45029549053546, 1.00037615331039, 1.53915228188494,
            0.35177078959553, 0.0338867439060294, 0.961997264887225, 0.423710272410057, 2.84254309258337,
            -0.368651938477995, 0.297855339815747, 0.562055048191606] rtol = 1e-6

        Y, x, Z = _fu_data(203; p = 6, n = 110, K = 2, q = 2, nmx = 18, fy = 0.1, empty = [7])
        f = fit_gaussian_mi_fiml(Y, x; K = 2, Z = Z, missing = mc, impute = impute_model(@formula(x ~ z + w)))
        @test f.converged
        @test f.logLik ≈ -708.970327415458 atol = 1e-8
        @test f.b_x ≈ 0.739982895483639 rtol = 1e-6
        @test f.μ_x ≈ 0.359798072178879 rtol = 1e-6
        @test f.σ_x ≈ 0.869744270512337 rtol = 1e-6
        @test f.σ_eps ≈ 0.484888284098366 rtol = 1e-6
        @test f.γ ≈ [0.697564795341846, -0.455885090803625] rtol = 1e-6
        @test f.a ≈ [1.01152594144096, -1.56880123791784, -1.31219465829505, -0.219577712963471,
                     0.112208928331164, -1.30682182788888] rtol = 1e-6
        # two latent axes: the loadings are fixed only up to a rotation, their cross-product is not
        @test diag(f.Λ * f.Λ') ≈ [0.348849180131855, 0.251109447800311, 0.234919315242132, 0.462600044365272,
                                  0.433152827141032, 0.363745203676383] rtol = 1e-6
        @test f.eblup_x[findall(ismissing, x)] ≈ [-0.340618762102063, 0.214937788722967, -1.27984514670633,
            -0.784566152509223, 1.77391765034769, -1.55053618592891, -0.00906610348067882, 0.891696533725748,
            0.44102692665083, 0.285025379635426, 1.66758140506508, 0.0335091666889877, -1.04126416427354,
            2.00841646414481, -1.88076333026007, 0.532421188013498, -1.00015752409705, -0.365741949450745] rtol = 1e-6
    end

    @testset "inputs with no spread, and a complete y stored with a missing type" begin
        @test _G_fu._mi_center_scale([2.0, 2.0, 2.0]) == (2.0, 1.0)      # constant: centred only
        @test _G_fu._mi_center_scale([3.5]) == (3.5, 1.0)                # one value: centred only
        @test _G_fu._mi_center_scale([1.0, Inf]) == (0.0, 1.0)           # non-finite: left as given
        @test _G_fu._mi_center_scale([1.0, 2.0, 3.0]) == (2.0, 1.0)
        m, s = _G_fu._mi_center_scale(fill(0.1, 50))                     # computed SD is about 1e-17
        @test m ≈ 0.1 && s == 1.0
        # a small but real spread far from zero is still used
        @test _G_fu._mi_center_scale(1e6 .+ 1e-3 .* [1.0, 2.0, 3.0])[2] ≈ 1e-3 rtol = 1e-6

        # the scale of y falls back on its total spread when the spread about x cannot be used
        let n = 40, p = 3, K = 1
            rng = StableRNG(302)
            xv = randn(rng, n); isobs = trues(n) .& (1:n .> 6)
            line = [1.0, -2.0, 0.5] .+ 3.0 .* xv'                        # every cell exactly on a line in x
            u = _G_fu._mi_fiml_standardise(line, trues(p, n), [isobs[s] ? xv[s] : 0.0 for s in 1:n], collect(isobs), nothing, K)
            @test sum(abs2, u.y) / (p * n) ≈ 1 rtol = 1e-12
            noisy = line .+ 0.5 .* randn(rng, p, n)
            yobs = trues(p, n); yobs[:, 7:n] .= false                    # no site has both x and a response
            u = _G_fu._mi_fiml_standardise(noisy .* yobs, yobs, [isobs[s] ? xv[s] : 0.0 for s in 1:n], collect(isobs), nothing, K)
            @test sum(abs2, u.y) / count(yobs) ≈ 1 rtol = 1e-12
            flat = repeat([1.0, -2.0, 0.5], 1, n)                        # no spread at all: centred only
            u = _G_fu._mi_fiml_standardise(flat, trues(p, n), [isobs[s] ? xv[s] : 0.0 for s in 1:n], collect(isobs), nothing, K)
            @test all(iszero, u.y) && u.ll_shift == count(isobs) * log(u.x_s)
        end

        Y, x, Z = _fu_data(301; p = 4, n = 60, K = 1, q = 1, nmx = 10)
        f0 = fit_gaussian_mi_fiml(Y, x; K = 1, Z = Z)
        @test !fit_gaussian_mi_fiml(Y, x; K = 1, Z = Z, iterations = 2).converged     # stopped early
        # a complete y held as Union{Missing,Float64} used to stop with a MethodError
        fu = fit_gaussian_mi_fiml(Matrix{Union{Missing,Float64}}(Y), x; K = 1, Z = Z)
        @test fu.logLik == f0.logLik && fu.b_x == f0.b_x && fu.eblup_x == f0.eblup_x
        # a constant column of Z repeats the intercept: its coefficient stays at zero and the
        # rest of the fit is the fit without it
        fc = fit_gaussian_mi_fiml(Y, x; K = 1, Z = hcat(Z, fill(0.1, 60)))
        @test fc.converged
        @test abs(fc.γ[2]) < 1e-10
        @test fc.logLik ≈ f0.logLik atol = 1e-8
        @test fc.γ[1] ≈ f0.γ[1] rtol = 1e-6
        @test fc.μ_x ≈ f0.μ_x rtol = 1e-6
    end
end
