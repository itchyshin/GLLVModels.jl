# Numeric R-vs-Julia parity for four scorecard rows that were "both sides run" only:
# ext_ordiplot, ext_getREsd, ext_flag_unreliable_loadings and ext_ordination_uncertainty (scores only).
#
# The R side is gllvmTMB 0.8.0 (test/fixtures/parity_ext_ordination_pins_1208/generate.R, PROVENANCE.txt).
# Data: the scorecard datasets gauss, gauss_k2, pois, pois_k2 and bin_logit. Comparator: the scorecard
# rule |a-b| <= 1e-6 + 1e-4*max(|a|,|b|).
#
# Pinned:
#   ext_ordiplot            R ordiplot(fit) returns list(scores, loadings) with rotate = "none"; Julia
#                           ordiplot(fit, Y; rotate = false) returns sites and species. Equal up to one sign
#                           per axis (aligned from the scores). sites * species' needs no sign. axis_prop is
#                           Julia's formula applied to the R scores.
#   ext_getREsd             Julia getREsd is the deprecated name of latent_score_sd, the SD of z | y at the
#                           fitted parameters. The TMB value with that definition is
#                           sdreport(obj, ignore.parm.uncertainty = TRUE).
#   ext_flag_unreliable_loadings
#                           Two confirmatory Gaussian fits (gauss: K = 1 with one non-zero pin; gauss_k2:
#                           K = 2 with the structural zero, a second zero and a non-zero pin). Compared:
#                           estimate, se, lower, upper, pinned, and the flags at the default null region
#                           (-0.1, 0.1) and at (-0.5, 0.5). Julia's confirmatory fit is zero-mean, so it is
#                           fitted to Y centred by trait; with complete balanced data the observed information
#                           is block diagonal between the means and the loadings, so the loading SEs agree.
#                           An axis whose only pins are zeros has a free sign, so the Julia axis is aligned to
#                           R's by the sign of the estimates (a flipped axis swaps lower and upper).
#   ext_ordination_uncertainty
#                           The scores field, for the Poisson and binomial fits (from draft PR 1700).
# Not pinned, because the two packages compute different things:
#   ordination_uncertainty se
#                           R: joint-precision delta-method SD, parameter uncertainty included. Julia: SD of
#                           a conditional parametric bootstrap.
#   R getREsd(fit, block = )  SEs of other random-effect blocks; it refuses these fits (no such block) and
#                           Julia has no function for it. Pinned as a gap, not as agreement.
# The R fits use nlminb with rel.tol = 1e-14. At the nlminb default the R loadings stop about 1e-5 short,
# which moves scores near zero by more than the rule allows.

using Test
using DelimitedFiles
using LinearAlgebra
using Random: MersenneTwister
using GLLVModels
using Distributions: Normal, Poisson, Binomial

const _PIN1208 = joinpath(@__DIR__, "..", "fixtures", "parity_ext_ordination_pins_1208")

# Same shape, non-empty, all finite on both sides, then the scorecard rule. Without the guards an
# empty or broadcast-compatible pair, or Inf against a finite value (the tolerance becomes Inf), passes.
_pin_close(a, b) = size(a) == size(b) && length(a) > 0 && all(isfinite, a) && all(isfinite, b) &&
    all(abs.(a .- b) .<= 1e-6 .+ 1e-4 .* max.(abs.(a), abs.(b)))
_pin_mat(f) = readdlm(joinpath(_PIN1208, f), ',', Float64)
_pin_Y(id) = permutedims(readdlm(joinpath(_PIN1208, id * "_Y.csv"), ',', Float64; skipstart = 1))  # traits x units
_pin_beta(f) = f isa GllvmFit ? f.pars.β : f.β
_pin_lambda(f) = f isa GllvmFit ? f.pars.Λ : f.Λ
_pin_ll(f) = f isa GllvmFit ? f.logLik : f.loglik
# One sign per axis: the lower-triangular loadings leave only that free.
_pin_signs(A, B) = permutedims([dot(A[:, k], B[:, k]) < 0 ? -1.0 : 1.0 for k in 1:size(A, 2)])

_flag_code(x) = ismissing(x) ? -1 : (x ? 1 : 0)

const _PIN1208_CASES = (
    (id = "gauss",     family = Normal(),   K = 1),
    (id = "gauss_k2",  family = Normal(),   K = 2),
    (id = "pois",      family = Poisson(),  K = 1),
    (id = "pois_k2",   family = Poisson(),  K = 2),
    (id = "bin_logit", family = Binomial(), K = 1),
)

@testset "parity: ordiplot, getREsd, flag_unreliable_loadings, ordination_uncertainty scores vs gllvmTMB" begin
    for c in _PIN1208_CASES
        @testset "$(c.id)" begin
            Y = _pin_Y(c.id)
            p, n = size(Y)
            gaussian = c.family isa Normal
            Yd = gaussian ? Y : Int.(Y)          # count and binary post-fit calls take integers
            fit = c.family isa Binomial ?
                fit_gllvm(Y; family = c.family, K = c.K, link = LogitLink()) :
                fit_gllvm(Y; family = c.family, K = c.K)
            @test fit.converged

            @testset "same fit" begin
                lb = vec(_pin_mat(c.id * "_loglik_beta.csv"))
                @test _pin_close(_pin_ll(fit), lb[1])
                @test _pin_close(_pin_beta(fit), lb[2:end])
                Λ = _pin_lambda(fit)
                @test _pin_close(Λ * Λ', _pin_mat(c.id * "_Sshared.csv"))
                gaussian && @test _pin_close(fit.pars.σ_eps, _pin_mat(c.id * "_sigma_eps.csv")[1])
            end

            RS = _pin_mat(c.id * "_ordiplot_scores.csv")       # n x K
            RL = _pin_mat(c.id * "_ordiplot_loadings.csv")     # p x K
            Rprop = vec(_pin_mat(c.id * "_axis_prop.csv"))

            @testset "ext_ordiplot" begin
                o = ordiplot(fit, Yd; rotate = false)
                @test size(o.sites) == (n, c.K) == size(RS)
                @test size(o.species) == (p, c.K) == size(RL)
                sg = _pin_signs(o.sites, RS)
                @test _pin_close(o.sites .* sg, RS)
                @test _pin_close(o.species .* sg, RL)           # the same signs as the scores
                @test _pin_close(o.sites * o.species', RS * RL')
                @test _pin_close(o.axis_prop, Rprop)
                @test sum(o.axis_prop) ≈ 1
                @test o.site_labels == ["site $i" for i in 1:n]
                @test o.species_labels == ["sp $t" for t in 1:p]
                # The principal rotation (the Julia default) keeps the product and the axis shares.
                r = ordiplot(fit, Yd)
                @test _pin_close(r.sites * r.species', RS * RL')
                @test _pin_close(r.axis_prop, Rprop)
                nb = ordiplot(fit, Yd; rotate = false, biplot = false)
                @test size(nb.species) == (0, c.K) && isempty(nb.species_labels)
                @test nb.sites == o.sites
            end

            @testset "ext_getREsd" begin
                Rsd = _pin_mat(c.id * "_cond_sd.csv")           # n x K
                # R reports the scores of the fitted, unrotated loadings.
                s = latent_score_sd(fit, gaussian ? Y : Yd; rotate = false)
                @test size(s) == (n, c.K) == size(Rsd)
                @test _pin_close(s, Rsd)
                old = @test_deprecated getREsd(fit, gaussian ? Y : Yd; rotate = false)
                @test old == s
                # The default is the rotated basis of `getLV` (#1974): with one factor the same SDs,
                # with two factors other SDs per axis and the same total variance per unit.
                r = latent_score_sd(fit, gaussian ? Y : Yd)
                @test sum(abs2, r; dims = 2) ≈ sum(abs2, s; dims = 2)
                @test (r ≈ s) == (c.K == 1)
                if gaussian                                     # one conditional covariance for every unit
                    @test all(s .== s[1:1, :])
                    @test maximum(abs.(Rsd .- Rsd[1:1, :])) < 1e-8
                end
            end

            if !gaussian
                @testset "ext_ordination_uncertainty" begin
                    Rsc = _pin_mat(c.id * "_ou_scores.csv")
                    @test Rsc == RS                             # R returns the ordiplot scores here
                    u = ordination_uncertainty(fit, Yd; n_boot = 20, rotate = false, rng = MersenneTwister(1208))
                    @test size(u.scores) == (n, c.K)
                    @test _pin_close(u.scores .* _pin_signs(u.scores, Rsc), Rsc)
                    @test u.scores == getLV(fit, Yd; rotate = false)
                    # The bootstrap part: shape, sanity and a fixed stream. Not compared with R.
                    @test size(u.se) == size(u.lower) == size(u.upper) == (n, c.K)
                    @test all(isfinite, u.se) && all(>(0), u.se)
                    @test all(u.lower .<= u.upper)
                    @test u.n_boot == 20 && u.level == 0.95
                    u2 = ordination_uncertainty(fit, Yd; n_boot = 20, rotate = false, rng = MersenneTwister(1208))
                    @test u2.se == u.se && u2.lower == u.lower && u2.upper == u.upper
                end
            end
        end
    end

    @testset "ext_flag_unreliable_loadings" begin
        for c in _PIN1208_CASES
            c.family isa Normal || continue
            @testset "$(c.id)" begin
                Y = _pin_Y(c.id)
                p, n = size(Y)
                K = c.K
                M = _pin_mat(c.id * "_flag_M.csv")                  # p x K, NaN = free
                R = _pin_mat(c.id * "_flag_rows.csv")               # trait, axis, est, se, lower, upper, pinned, flags
                @test size(M) == (p, K) && size(R) == (p * K, 9)
                @test R[:, 1] == repeat(1:p, K) && R[:, 2] == repeat(1:K, inner = p)   # R order: trait fastest
                Yc = Y .- sum(Y; dims = 2) ./ n
                fit = fit_gaussian_gllvm(Yc; K = K, lambda_constraint = M)
                @test fit.converged
                rows = flag_unreliable_loadings(fit, Yc)
                rows_w = flag_unreliable_loadings(fit, Yc; null_region = (-0.5, 0.5))
                @test [(r.trait, r.axis) for r in rows] == [(Int(R[i, 1]), Int(R[i, 2])) for i in 1:p*K]
                @test all(r -> r.pd_hessian, rows)
                @test [r.pinned for r in rows] == (R[:, 7] .== 1)
                @test [r.pinned for r in rows] == [!isnan(M[r.trait, r.axis]) || r.axis > r.trait for r in rows]

                est = [r.estimate for r in rows]; se = [r.se for r in rows]
                lo = [r.lower for r in rows]; hi = [r.upper for r in rows]
                # One sign per axis, from the estimates. An axis with a non-zero pin is fixed in sign.
                sg = [(s = sum(est[(k-1)*p+1:k*p] .* R[(k-1)*p+1:k*p, 3]); s < 0 ? -1.0 : 1.0) for k in 1:K]
                sgv = repeat(sg, inner = p)
                @test _pin_close(est .* sgv, R[:, 3])
                @test _pin_close(se, R[:, 4])
                @test _pin_close(ifelse.(sgv .> 0, lo, -hi), R[:, 5])  # a flipped axis swaps the bounds
                @test _pin_close(ifelse.(sgv .> 0, hi, -lo), R[:, 6])
                @test _pin_close(fit.logLik, _pin_mat(c.id * "_flag_loglik.csv")[1])
                # Pinned rows: se 0 and a zero-width interval, as R.
                pin = R[:, 7] .== 1
                @test all(se[pin] .== 0) && all(R[pin, 4] .== 0)
                @test all(lo[pin] .== hi[pin])
                # Flags: exact codes (1 TRUE, 0 FALSE, -1 NA for pinned).
                @test _flag_code.([r.unreliable for r in rows]) == Int.(R[:, 8])
                @test _flag_code.([r.unreliable for r in rows_w]) == Int.(R[:, 9])
                @test length(unique(R[:, 9])) == 3                   # the wide region gives TRUE, FALSE and NA
                # No free bound sits within 1e-3 of a null-region edge, so the flags are not near a tie.
                free = .!pin
                for (a, b) in ((-0.1, 0.1), (-0.5, 0.5))
                    @test minimum(abs.(vcat(R[free, 5] .- a, R[free, 5] .- b, R[free, 6] .- a, R[free, 6] .- b))) > 1e-3
                end
                # The row-table method on the same intervals gives the same flags.
                @test _flag_code.([r.unreliable for r in flag_unreliable_loadings(rows_w; null_region = (-0.1, 0.1))]) == Int.(R[:, 8])
            end
        end
    end

    @testset "R getREsd(fit) refuses these fits" begin
        # Fixture guard only: the R class is a string the generator wrote from a live R call at
        # generation time. This test cannot see a later change in R; regenerate to refresh it.
        txt = read(joinpath(_PIN1208, "PROVENANCE.txt"), String)
        for c in _PIN1208_CASES
            @test occursin("$(c.id) getREsd(fit): gllvmTMB_getREsd_block_absent", txt)
        end
        # Julia side: getREsd is only a forwarding shim to latent_score_sd, so the R call shapes
        # (no data matrix, or block =) have no method. Pins that gap until a real mirror exists.
        fit = fit_gllvm(_pin_Y("gauss"); family = Normal(), K = 1)
        @test_throws MethodError getREsd(fit)
        @test_throws MethodError getREsd(fit; block = "unit")
    end

    @testset "_pin_close guards" begin
        @test _pin_close(1.0, 1.0 + 1e-9)
        @test _pin_close([1.0, 2.0], [1.0, 2.0])
        @test !_pin_close(1.0, 1.1)
        @test !_pin_close(Inf, 1.0) && !_pin_close(1.0, Inf)
        @test !_pin_close(-Inf, 1.0) && !_pin_close(Inf, Inf) && !_pin_close(-Inf, -Inf)
        @test !_pin_close(NaN, NaN) && !_pin_close(NaN, 1.0)
        @test !_pin_close([1.0, Inf], [1.0, 1.0])
        @test !_pin_close(Float64[], Float64[])
        @test !_pin_close(Float64[], [1.0])
        @test !_pin_close(zeros(5, 1), zeros(5))
        @test !_pin_close(1.0, [1.0, 1.0])
    end
end
