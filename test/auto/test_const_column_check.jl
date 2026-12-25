# P82 CONST-COLUMN (refs #1143): a Gamma or Beta species whose observed cells are all equal
# and that has a dispersion of its own is an ArgumentError naming the species. The
# likelihood of such a species is unbounded in its dispersion, so the fit used to run the
# dispersion to infinity and report a meaningless log-likelihood.
using Test, GLLVModels, Random, Distributions

@testset "constant Gamma or Beta species with its own dispersion is refused" begin
    thrown(f) = try; f(); nothing; catch e; e; end
    rng = MersenneTwister(11)
    p, n = 4, 30
    z = randn(rng, n)
    eta = [0.3 * j + 0.5 * z[i] for j in 1:p, i in 1:n]
    Yg = [rand(rng, Gamma(3.0, exp(eta[j, i]) / 3.0)) for j in 1:p, i in 1:n]
    Yb = [(m = 1 / (1 + exp(-eta[j, i])); rand(rng, Distributions.Beta(10m, 10(1 - m)))) for j in 1:p, i in 1:n]
    Yg[2, :] .= 2.5
    Yb[2, :] .= 0.5
    named(e, caller) = e isa ArgumentError && startswith(e.msg, "$caller: species 2 (row 2 of Y) is constant at") &&
                       occursin("own dispersion", e.msg)

    @testset "Beta, per-species dispersion" begin
        @test named(thrown(() -> fit_gllvm(Yb; family = GLLVModels.Beta(), K = 1)), "fit_beta_gllvm_grouped")
        @test named(thrown(() -> fit_beta_gllvm_grouped(Yb; K = 1)), "fit_beta_gllvm_grouped")
        X = reshape(randn(rng, p * n), p, n, 1)
        @test named(thrown(() -> fit_beta_gllvm_grouped_cov(Yb; X = X, K = 1)), "fit_beta_gllvm_grouped_cov")
    end
    @testset "Gamma, per-species dispersion" begin
        @test named(thrown(() -> fit_gllvm(Yg; family = Gamma(), K = 1, disp_group = :species)), "fit_gamma_gllvm_grouped")
        @test named(thrown(() -> fit_gamma_gllvm_grouped(Yg; K = 1)), "fit_gamma_gllvm_grouped")
        X = reshape(randn(rng, p * n), p, n, 1)
        @test named(thrown(() -> fit_gamma_gllvm_grouped_cov(Yg; X = X, K = 1)), "fit_gamma_gllvm_grouped_cov")
    end
    @testset "a masked-out varying cell does not hide a constant species; one observed cell is not constant" begin
        Ym = copy(Yg); Ym[2, 1] = 9.0                    # species 2 varies only in a cell the mask drops
        mask = trues(p, n); mask[2, 1] = false
        @test named(thrown(() -> fit_gamma_gllvm_grouped(Ym; K = 1, mask = mask)), "fit_gamma_gllvm_grouped")
        Ys = copy(Yg); Ys[2, 1] = 9.0                    # unmasked: species 2 is not constant, no refusal
        @test !(thrown(() -> fit_gamma_gllvm_grouped(Ys; K = 1, iterations = 3)) isa ArgumentError)
    end
    @testset "not refused: shared dispersion, shared group" begin
        # default Gamma has one shared shape; a constant species is bounded by the others
        @test isfinite(fit_gllvm(Yg; family = Gamma(), K = 1).loglik)
        # a constant species in a dispersion group with another species
        @test !(thrown(() -> fit_gamma_gllvm_grouped(Yg; K = 1, group = [1, 1, 2, 3], iterations = 3)) isa ArgumentError)
    end
end

# A dispersion group whose members are ALL constant has, in effect, its own dispersion with no
# information about it: refused like the singleton case (reviewer finding on the first version).
# A constant species in a group with a varying species is outside CONST-COLUMN-SCOPE: not refused.
@testset "a dispersion group made only of constant species is refused" begin
    thrown(f) = try; f(); nothing; catch e; e; end
    rng = MersenneTwister(23)
    p, n = 4, 30
    z = randn(rng, n)
    eta = [0.3 * j + 0.5 * z[i] for j in 1:p, i in 1:n]
    Yg = [rand(rng, Gamma(3.0, exp(eta[j, i]) / 3.0)) for j in 1:p, i in 1:n]
    Yb = [(m = 1 / (1 + exp(-eta[j, i])); rand(rng, Distributions.Beta(10m, 10(1 - m)))) for j in 1:p, i in 1:n]
    Yvar = copy(Yg); Ybvar = copy(Yb)
    Yg[1, :] .= 1.5; Yg[2, :] .= 2.5            # species 1 and 2 constant, in one group
    Yb[1, :] .= 0.4; Yb[2, :] .= 0.5
    X = reshape(randn(rng, p * n), p, n, 1)
    grp = [1, 1, 2, 3]
    named(e, caller) = e isa ArgumentError &&
        startswith(e.msg, "$caller: species 1, 2 (rows of Y) share one dispersion group") &&
        occursin("every one of them is constant", e.msg)

    @testset "Gamma, all-constant group" begin
        @test named(thrown(() -> fit_gamma_gllvm_grouped(Yg; K = 1, group = grp)), "fit_gamma_gllvm_grouped")
        @test named(thrown(() -> fit_gamma_gllvm_grouped_cov(Yg; X = X, K = 1, group = grp)), "fit_gamma_gllvm_grouped_cov")
    end
    @testset "Beta, all-constant group" begin
        @test named(thrown(() -> fit_beta_gllvm_grouped(Yb; K = 1, group = grp)), "fit_beta_gllvm_grouped")
        @test named(thrown(() -> fit_beta_gllvm_grouped_cov(Yb; X = X, K = 1, group = grp)), "fit_beta_gllvm_grouped_cov")
    end
    @testset "one shared group with every species constant" begin
        Yc = copy(Yg); Yc .= [1.5 * j for j in 1:p, i in 1:n]
        e = thrown(() -> fit_gamma_gllvm_grouped(Yc; K = 1, group = ones(Int, p)))
        @test e isa ArgumentError && startswith(e.msg, "fit_gamma_gllvm_grouped: species 1, 2, 3, 4 (rows of Y) share one dispersion group")
    end
    @testset "constant species grouped with a varying species is not refused" begin
        Ym = copy(Yvar); Ym[2, :] .= 2.5          # species 2 constant, species 1 (same group) varies
        Bm = copy(Ybvar); Bm[2, :] .= 0.5
        @test !(thrown(() -> fit_gamma_gllvm_grouped(Ym; K = 1, group = [1, 1, 2, 3], iterations = 3)) isa ArgumentError)
        @test !(thrown(() -> fit_beta_gllvm_grouped(Bm; K = 1, group = [1, 1, 2, 3], iterations = 3)) isa ArgumentError)
    end
    @testset "shared-shape Gamma with a constant column still fits" begin
        Ys = copy(Yvar); Ys[2, :] .= 2.5            # one constant column, the others vary
        fit = fit_gllvm(Ys; family = Gamma(), K = 1)
        @test isfinite(fit.loglik)
        @test fit.converged
    end
end

# An offset that varies over the observed cells moves the mean of a constant species, so an
# intercept no longer fits every cell and the dispersion has a finite maximum: not refused.
@testset "a constant species is refused only when its offset is constant too" begin
    thrown(f) = try; f(); nothing; catch e; e; end
    rng = MersenneTwister(3)
    p, n = 4, 40
    z = randn(rng, n)
    O = 0.8 .* randn(rng, p, n)
    eta = [0.3 * j + 0.5 * z[i] + O[j, i] for j in 1:p, i in 1:n]
    Yg = [rand(rng, Gamma(3.0, exp(eta[j, i]) / 3.0)) for j in 1:p, i in 1:n]
    Yb = [(m = 1 / (1 + exp(-eta[j, i])); clamp(rand(rng, Distributions.Beta(10m, 10(1 - m))), 1e-6, 1 - 1e-6))
          for j in 1:p, i in 1:n]
    Yg[2, :] .= 2.5; Yb[2, :] .= 0.5
    refused(e) = e isa ArgumentError && occursin("species 2 (row 2 of Y) is constant at", e.msg)

    @testset "$name" for (name, fit, Y, disp) in (
            ("Gamma", fit_gamma_gllvm_grouped, Yg, f -> f.α[2]),
            ("Beta", fit_beta_gllvm_grouped, Yb, f -> f.φ[2]))
        f = fit(Y; K = 1, offset = O)
        @test isfinite(f.loglik) && f.converged
        @test 0.5 < disp(f) < 100                       # an ordinary value, not a runaway
        # No offset, a scalar, one value per species, and a full matrix of equal values.
        for o in (nothing, 0.3, fill(0.3, p), fill(0.3, p, n))
            @test refused(thrown(() -> fit(Y; K = 1, offset = o)))
        end
        # Only the offsets of observed cells count.
        o = fill(0.3, p, n); o[2, 5] = 1.7
        @test !refused(thrown(() -> fit(Y; K = 1, offset = o, iterations = 2)))
        mask = trues(p, n); mask[2, 5] = false
        @test refused(thrown(() -> fit(Y; K = 1, offset = o, mask = mask)))
        # The offset of the constant species decides, not that of another species.
        o = copy(O); o[2, :] .= 0.0
        @test refused(thrown(() -> fit(Y; K = 1, offset = o)))
    end
    @testset "fit_gllvm passes the offset on" begin
        @test isfinite(fit_gllvm(Yg; family = Gamma(), K = 1, disp_group = :species, offset = O).loglik)
        @test refused(thrown(() -> fit_gllvm(Yg; family = Gamma(), K = 1, disp_group = :species)))
    end
    @testset "a group of constant species is kept when the offset of one of them varies" begin
        Y2 = copy(Yg); Y2[1, :] .= 1.5
        o = zeros(p, n)
        grp = [1, 1, 2, 3]
        e = thrown(() -> fit_gamma_gllvm_grouped(Y2; K = 1, group = grp, offset = o))
        @test e isa ArgumentError && occursin("species 1, 2 (rows of Y) share one dispersion group", e.msg)
        o[1, :] .= O[1, :]
        @test !(thrown(() -> fit_gamma_gllvm_grouped(Y2; K = 1, group = grp, offset = o, iterations = 2)) isa ArgumentError)
    end
end
