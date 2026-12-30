# Wald Hessians must not depend on the units of a parameter (lane f8-25-1214).
#
# `_fd_hessian` and `_grad_fd_hessian` used a fixed absolute step for a parameter
# smaller than 1. For the coefficient of a covariate recorded in large units that
# step was as long as the coefficient's standard error, and `confint(fit, Y; X)`
# returned standard errors that changed with the units of `X`.
using Test, GLLVModels, LinearAlgebra

const _FDS = GLLVModels

# Poisson-type objective with an exact Hessian: f(x) = Σ_k exp(a_k'x) - y_k a_k'x.
function _fds_problem(scale::Real)
    n = 40
    A = hcat(ones(n), [sinpi(0.37 * k) for k in 1:n], [scale * cospi(0.23 * k) for k in 1:n])
    y = [1.0 + mod(7 * k, 5) for k in 1:n]
    f = x -> (η = A * x; sum(exp.(η)) - dot(y, η))
    g = x -> A' * (exp.(A * x) .- y)
    hess = x -> A' * Diagonal(exp.(A * x)) * A
    x0 = [0.4, -0.3, 0.2 / scale]
    return f, g, hess, x0
end

# The step rule before this change, for the "unchanged where it was fine" checks.
function _fds_old_fd_hessian(f, x)
    m = length(x)
    h = [eps()^(1 / 4) * max(abs(x[i]), 1.0) for i in 1:m]
    H = Matrix{Float64}(undef, m, m)
    f0 = f(x)
    for i in 1:m
        xp = copy(x); xp[i] += h[i]
        xm = copy(x); xm[i] -= h[i]
        H[i, i] = (f(xp) - 2 * f0 + f(xm)) / h[i]^2
    end
    for i in 1:m, j in (i + 1):m
        xpp = copy(x); xpp[i] += h[i]; xpp[j] += h[j]
        xpm = copy(x); xpm[i] += h[i]; xpm[j] -= h[j]
        xmp = copy(x); xmp[i] -= h[i]; xmp[j] += h[j]
        xmm = copy(x); xmm[i] -= h[i]; xmm[j] -= h[j]
        H[i, j] = H[j, i] = (f(xpp) - f(xpm) - f(xmp) + f(xmm)) / (4 * h[i] * h[j])
    end
    return H
end

function _fds_old_grad_fd_hessian(g, x)
    m = length(x)
    H = Matrix{Float64}(undef, m, m)
    for i in 1:m
        h = cbrt(eps()) * max(abs(x[i]), 1.0)
        xp = copy(x); xp[i] += h
        xm = copy(x); xm[i] -= h
        H[:, i] .= (g(xp) .- g(xm)) ./ (2h)
    end
    return (H .+ H') ./ 2
end

# Relative error of the standard errors a Hessian implies.
_fds_se(H) = sqrt.(diag(inv(Symmetric(Matrix(H)))))
_fds_se_err(H, Hexact) = maximum(abs.(_fds_se(H) .- _fds_se(Hexact)) ./ _fds_se(Hexact))

@testset "Wald Hessian step does not depend on parameter units (f8-25-1214)" begin
    @testset "_fd_hessian against the exact Hessian, coordinate scale $scale" for scale in
            (1.0, 1e2, 1e3, 1e4, 1e5)
        f, g, hess, x0 = _fds_problem(scale)
        H = _FDS._fd_hessian(f, x0)
        @test all(isfinite, H)
        @test isposdef(Symmetric(H))
        @test _fds_se_err(H, hess(x0)) < 1e-4
    end

    @testset "_grad_fd_hessian against the exact Hessian, coordinate scale $scale" for scale in
            (1.0, 1e2, 1e3, 1e4, 1e5, 1e6)
        f, g, hess, x0 = _fds_problem(scale)
        H = _FDS._grad_fd_hessian(g, x0)
        @test H !== nothing
        @test _fds_se_err(H, hess(x0)) < 1e-5
    end

    @testset "a well-scaled problem keeps the default step exactly" begin
        f, g, hess, x0 = _fds_problem(1.0)
        @test _FDS._fd_hessian(f, x0) == _fds_old_fd_hessian(f, x0)
        @test _FDS._grad_fd_hessian(g, x0) == _fds_old_grad_fd_hessian(g, x0)
    end

    @testset "failed arms still give NaN, never a shortened step" begin
        # The objective returns the failure sentinel beyond x[1] = 1e-5, inside the default
        # step; a shorter step would land inside the domain and report a finite curvature.
        edge = x -> x[1] > 1e-5 ? 1e12 : 50.0 * sum(abs2, x)
        H = _FDS._fd_hessian(edge, [0.0, 0.0])
        @test isnan(H[1, 1])
        @test isnan(H[1, 2])
        @test H[2, 2] ≈ 100.0 rtol = 1e-6
        failing = x -> 1e12
        @test all(isnan, _FDS._fd_hessian(failing, [0.1, 0.2]))
        @test _FDS._grad_fd_hessian(x -> nothing, [0.1, 0.2]) === nothing
    end

    @testset "confint(fit, Y; X) standard errors are equivariant to the units of X" begin
        p, n = 3, 80
        z = [sinpi(0.731 * i) + 0.5 * cospi(1.37 * i) for i in 1:n]
        x = [cospi(0.413 * i) + 0.4 * sinpi(2.17 * i) for i in 1:n]
        β = [1.0, 0.5, 0.0]; λ = [0.5, -0.4, 0.3]; γ = [0.3, -0.2, 0.1]
        Y = [floor(Int, exp(β[t] + λ[t] * z[i] + γ[t] * x[i]) * (1.0 + 0.6 * sinpi(0.917 * i + 0.31 * t)) + 0.5)
             for t in 1:p, i in 1:n]
        design(v) = (X = zeros(p, n, p); for t in 1:p; X[t, :, t] .= v; end; X)
        wald(v) = begin
            X = design(v)
            fit = fit_gllvm_cov(Y; family = _FDS.Poisson(), X = X, K = 1)
            # With X near 1e4 the optimiser reaches the maximum (checked below) but may not say
            # so: false on Julia 1.10, true on 1.13. Wald intervals refuse such a fit (#1608).
            # The Hessian step is what is tested here, so the same values go in marked converged.
            marked = _FDS.GllvmCovFit((k === :converged ? true : getfield(fit, k)
                                       for k in fieldnames(typeof(fit)))...)
            ci = confint(marked, Y; X = X, method = :wald)
            (fit = fit, ci = ci, idx = findall(startswith("gamma"), ci.term))
        end
        base = wald(x)
        @test base.fit.converged
        @test base.ci.pd_hessian
        @test length(base.idx) == p
        se0 = base.ci.se[base.idx]
        @testset "X multiplied by $scale, shifted by $shift" for (scale, shift) in
                ((1e2, 0.0), (1e4, 0.0), (300.0, 5.0))
            r = wald(scale .* (x .+ shift))
            @test isapprox(r.fit.loglik, base.fit.loglik; atol = 1e-5)
            @test r.ci.pd_hessian
            @test isapprox(r.ci.estimate[r.idx] .* scale, base.ci.estimate[base.idx]; rtol = 1e-3)
            @test isapprox(r.ci.se[r.idx] .* scale, se0; rtol = 1e-3)
        end
    end
end
