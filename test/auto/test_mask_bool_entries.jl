using GLLVModels, Test, Distributions, StableRNGs

# An observation mask that is not a Bool matrix and not a 0/1 matrix (a 2, a 0.5, a NaN, a
# `missing`) used to stop every Laplace and variational fitter and marginal with
# `TypeError: non-boolean (Int64) used in boolean context`, with no mention of `mask`. It is an
# `ArgumentError` that names `mask`, its eltype and the first offending entry. A 0/1 numeric
# mask is accepted and read as Bool (see test_mask_01_1215.jl). Bool-valued masks of any
# container type behave as before.

@testset "observation masks with values other than 0 or 1 are refused with a clear error" begin
    rng = StableRNG(20261215)
    p, n = 3, 12
    Y  = rand(rng, Poisson(3.0), p, n)
    Yb = rand(rng, 0:1, p, n)
    Yg = rand(rng, Gamma(2.0, 1.0), p, n)
    Yu = clamp.(rand(rng, Beta(2.0, 3.0), p, n), 1e-3, 1 - 1e-3)
    Yd = copy(Yg); Yd[1, 1:4] .= 0.0; Yd[2, 5:7] .= 0.0; Yd[3, 9:10] .= 0.0
    N1 = ones(Int, p, n)
    Λ  = fill(0.3, p, 1)
    b  = zeros(p)
    mb = trues(p, n); mb[2, 3] = false; mb[1, 1] = false
    GM = GLLVModels

    calls = [
        "fit_poisson_gllvm"      => m -> fit_poisson_gllvm(Y; K = 1, mask = m),
        "fit_nb_gllvm"           => m -> fit_nb_gllvm(Y; K = 1, mask = m),
        "fit_binomial_gllvm"     => m -> fit_binomial_gllvm(Yb; K = 1, mask = m),
        "fit_gamma_gllvm"        => m -> fit_gamma_gllvm(Yg; K = 1, mask = m),
        "fit_beta_gllvm"         => m -> fit_beta_gllvm(Yu; K = 1, mask = m),
        "fit_exponential_gllvm"  => m -> fit_exponential_gllvm(Yg; K = 1, mask = m),
        "fit_gllvm"              => m -> fit_gllvm(Y; K = 1, family = Poisson(), mask = m),
        "fit_poisson_gllvm_va"   => m -> fit_poisson_gllvm_va(Y; K = 1, mask = m),
        "fit_nb_gllvm_va"        => m -> fit_nb_gllvm_va(Y; K = 1, mask = m),
        "fit_binomial_gllvm_va"  => m -> fit_binomial_gllvm_va(Yb; K = 1, mask = m),
        "fit_beta_gllvm_va"      => m -> fit_beta_gllvm_va(Yu; K = 1, mask = m),
        "fit_gamma_gllvm_va"     => m -> fit_gamma_gllvm_va(Yg; K = 1, mask = m),
        "fit_exponential_gllvm_va" => m -> fit_exponential_gllvm_va(Yg; K = 1, mask = m),
        "fit_delta_gamma_gllvm_va" => m -> fit_delta_gamma_gllvm_va(Yd; K = 1, mask = m),
        "poisson_marginal_loglik_va"     => m -> poisson_marginal_loglik_va(Y, Λ, b; mask = m),
        "nb_marginal_loglik_va"          => m -> nb_marginal_loglik_va(Y, Λ, b, 2.0; mask = m),
        "binomial_marginal_loglik_va"    => m -> binomial_marginal_loglik_va(Yb, N1, Λ, b; mask = m),
        "beta_marginal_loglik_va"        => m -> beta_marginal_loglik_va(Yu, Λ, b, 5.0; mask = m),
        "gamma_marginal_loglik_va"       => m -> gamma_marginal_loglik_va(Yg, Λ, b, 2.0; mask = m),
        "exponential_marginal_loglik_va" => m -> exponential_marginal_loglik_va(Yg, Λ, b; mask = m),
        "delta_gamma_marginal_loglik_va" => m -> delta_gamma_marginal_loglik_va(Yd, Λ, b, b, 2.0; mask = m),
        "marginal_loglik_laplace" => m -> GM.marginal_loglik_laplace(Poisson(), Y, N1, Λ, b, LogLink(); mask = m),
        "marginal_loglik_laplace, weighted" => m -> GM.marginal_loglik_laplace(Poisson(), Y, N1, Λ, b, LogLink(); mask = m, weights = ones(p, n)),
    ]
    m2 = 2 .* Int.(mb)
    mh = Float64.(mb); mh[2, 3] = 0.5
    mn = Float64.(mb); mn[1, 2] = NaN
    masks = ["Int 0/2" => m2, "Float64 with 0.5" => mh, "Float64 with NaN" => mn]

    @testset "$name, mask as $lab" for (name, f) in calls, (lab, m) in masks
        err = try
            f(m)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        if err isa ArgumentError
            msg = sprint(showerror, err)
            @test occursin("`mask`", msg)
            @test occursin("Bool", msg)
            @test occursin(string(eltype(m)), msg)
            @test !occursin("non-boolean", msg)
        end
    end

    @testset "Bool-valued masks are unchanged" begin
        ref_va = poisson_marginal_loglik_va(Y, Λ, b; mask = mb)
        ref_la = GM.marginal_loglik_laplace(Poisson(), Y, N1, Λ, b, LogLink(); mask = mb)
        for m in (Matrix{Bool}(mb), Matrix{Any}(mb), Matrix{Union{Missing,Bool}}(mb))
            @test poisson_marginal_loglik_va(Y, Λ, b; mask = m) == ref_va
            @test GM.marginal_loglik_laplace(Poisson(), Y, N1, Λ, b, LogLink(); mask = m) == ref_la
        end
        f_bit = fit_poisson_gllvm(Y; K = 1, mask = mb)
        f_any = fit_poisson_gllvm(Y; K = 1, mask = Matrix{Any}(mb))
        @test f_any.loglik == f_bit.loglik
        @test isfinite(f_bit.loglik)
    end

    @testset "a mask holding `missing` names the entry" begin
        m = Matrix{Union{Missing,Bool}}(mb); m[3, 2] = missing
        err = try fit_poisson_gllvm(Y; K = 1, mask = m); nothing catch e; e end
        @test err isa ArgumentError
        err isa ArgumentError && @test occursin("(3, 2)", sprint(showerror, err))
    end
end
