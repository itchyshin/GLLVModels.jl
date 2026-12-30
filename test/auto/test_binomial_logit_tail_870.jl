# Binomial logit (#870): η is clamped to ±30 but μ was also clamped to [1e-12, 1 - 1e-12],
# which binds from |η| = 27.6. A wrong-side cell there scored log(1e-12), and the μ-based
# score (true dμ/dη over the clamped μ(1−μ)) was 0.09 instead of 1 at η = −30.
using Test, GLLVModels

const _GMlt = GLLVModels

@testset "Binomial logit: log density and score past |η| = 27.6 (#870)" begin
    fam = _GMlt.Binomial(); lk = _GMlt.LogitLink()
    logp(η, n, y) = log(binomial(n, y)) - y * log1p(exp(-η)) - (n - y) * log1p(exp(η))
    Λ0 = zeros(2, 1)
    for a in (28.0, 29.0, 30.0), n in (1, 5)
        β = [-a, a]; y = [float(n), 0.0]; N = fill(float(n), 2)      # both cells wrong-side
        v = _GMlt.binomial_marginal_loglik_laplace(reshape(y, 2, 1), reshape(N, 2, 1), Λ0, β, lk)
        @test isapprox(v, logp(-a, n, n) + logp(a, n, 0); atol = 1e-10)
    end
    # The mode search and the value agree with the AD gradient (which never clamped μ).
    Y = reshape([1, 0, 1], 3, 1); N = ones(Int, 3, 1)
    β = [-29.0, 0.3, -0.2]; Λ = reshape([0.5, 0.8, -0.6], 3, 1)
    θ = [β; _GMlt.pack_lambda(Λ)]
    f(θ) = _GMlt.binomial_marginal_loglik_laplace(Y, N, _GMlt.unpack_lambda(θ[4:end], 3, 1), θ[1:3], lk)
    h = 1e-5
    fd = [(f([θ[j] + (j == i) * h for j in eachindex(θ)]) -
           f([θ[j] - (j == i) * h for j in eachindex(θ)])) / 2h for i in eachindex(θ)]
    @test isapprox(_GMlt.binomial_laplace_grad(Y, N, Λ, β), fd; atol = 1e-6)
end
