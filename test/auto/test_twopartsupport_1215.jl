using GLLVModels, Test, Random

# Q-F7-1 (G3): the eight public two-part marginals refuse a NaN or negative observed entry.
# On main every `_tp_pieces` branch tests `y > 0`, so such an entry was scored as an observed
# zero and the marginal returned a finite number. Out-of-support values that the fitters let
# through (0.5, 1e300, N + 1) are NOT refused here: the bootstrap-verdict tests rely on them.

@testset "two-part marginals refuse NaN / negative entries (Q-F7-1)" begin
    G = GLLVModels
    Random.seed!(3)
    p, n, K = 4, 12, 1
    Λ = 0.3 .* randn(p, K); βz = fill(0.2, p); βc = fill(0.5, p)
    Y = Float64[rand() < 0.7 ? rand(1:4) : 0 for t in 1:p, s in 1:n]
    Yp = Float64[Y[t, s] > 0 ? 0.5 + Y[t, s] : 0.0 for t in 1:p, s in 1:n]
    Yb = clamp.(Yp ./ 6, 0.0, 0.9)
    calls = [
        "hurdle_poisson_marginal_loglik_laplace" => Z -> G.hurdle_poisson_marginal_loglik_laplace(Z, Λ, βz, βc),
        "hurdle_nb_marginal_loglik_laplace"      => Z -> G.hurdle_nb_marginal_loglik_laplace(Z, Λ, βz, βc, 2.0),
        "zip_marginal_loglik_laplace"            => Z -> G.zip_marginal_loglik_laplace(Z, Λ, βz, βc),
        "zinb_marginal_loglik_laplace"           => Z -> G.zinb_marginal_loglik_laplace(Z, Λ, βz, βc, 2.0),
        "zib_marginal_loglik_laplace"            => Z -> G.zib_marginal_loglik_laplace(Z, Λ, βz, βc, 6),
        "delta_lognormal_marginal_loglik_laplace" => Z -> G.delta_lognormal_marginal_loglik_laplace(Z, Λ, βz, βc, 0.7),
        "delta_lognormal_marginal_loglik_laplace" => Z -> G.delta_lognormal_marginal_loglik_laplace(Z, Λ, βz, βc, fill(0.7, p)),
        "delta_gamma_marginal_loglik_laplace"    => Z -> G.delta_gamma_marginal_loglik_laplace(Z, Λ, βz, βc, 2.0),
        "delta_gamma_marginal_loglik_laplace"    => Z -> G.delta_gamma_marginal_loglik_laplace(Z, Λ, βz, βc, fill(2.0, p)),
        "beta_hurdle_marginal_loglik_laplace"    => Z -> G.beta_hurdle_marginal_loglik_laplace(Z, Λ, βz, βc, 5.0),
    ]
    data(name) = startswith(name, "delta_") ? Yp : startswith(name, "beta_") ? Yb : Y
    for (name, f) in calls
        Z0 = data(name)
        @test isfinite(f(Z0))                     # valid data unchanged
        for v in (NaN, -1.0)
            Z = copy(Z0); Z[2, 3] = v
            err = try f(Z); nothing catch e e end
            @test err isa ArgumentError
            err isa ArgumentError && @test occursin(name, err.msg) && occursin("Y[2, 3]", err.msg)
        end
    end
end
