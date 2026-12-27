using Test
using GLLVModels

# 15 Dec 2026 decision (G4): `zi_binomial(trials = 4.0)`, a whole-valued real scalar, is
# accepted and gives the same fit as `trials = 4`; wrong values are a named ArgumentError.
@testset "zi_binomial: whole-valued real trials (1215)" begin
    p, n = 3, 16
    Y = [mod(3t + 5s, 5) for t in 1:p, s in 1:n]
    N = fill(4, p, n)
    fit(tr) = fit_zi_gllvm(Y; family = zi_binomial(), K = 1, trials = tr, iterations = 30)
    ref = fit(4)
    f = fit(4.0)
    @test f.trials == N
    @test isapprox(f.loglik, ref.loglik; atol = 1e-10)
    @test fit(Float64.(N)).loglik == ref.loglik
    for bad in (4.5, -1.5, NaN, Inf, -Inf)
        e = try fit(bad); nothing catch err; err end
        @test e isa ArgumentError
        @test occursin("zi_binomial: trials must be a whole number", e.msg)
    end
    @test_throws ArgumentError fit(-4.0)      # refused by 0 <= y <= trials
    Nf = Float64.(N); Nf[2, 5] = 4.5
    e = try fit(Nf); nothing catch err; err end
    @test e isa ArgumentError
    @test occursin("cell (2, 5)", e.msg)
end
