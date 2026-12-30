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

@testset "Binomial logit: value and gradient agree on the positive tail (#870)" begin
    # y = 0 at large positive η mirrors y = 1 at large negative η: one likelihood, so one
    # value. There 1 − μ keeps few digits, so the value and score must come from η.
    lk = _GMlt.LogitLink(); N = ones(Int, 3, 1)
    Λ = reshape([2.5, 1.8, -1.6], 3, 1)
    value(Y, θ) = _GMlt.binomial_marginal_loglik_laplace(Y, N, _GMlt.unpack_lambda(θ[4:end], 3, 1), θ[1:3], lk)
    Y = reshape([1, 0, 1], 3, 1); Ym = 1 .- Y
    for a in (20.0, 27.0, 28.0, 29.0)
        β = [-a, 0.3, -0.2]
        θm = [-β; _GMlt.pack_lambda(-Λ)]
        @test isapprox(value(Ym, θm), value(Y, [β; _GMlt.pack_lambda(Λ)]); atol = 1e-10)
        h = 1e-5
        fd = [(value(Ym, [θm[j] + (j == i) * h for j in eachindex(θm)]) -
               value(Ym, [θm[j] - (j == i) * h for j in eachindex(θm)])) / 2h for i in eachindex(θm)]
        @test isapprox(_GMlt.binomial_laplace_grad(Ym, N, -Λ, -β), fd; atol = 1e-6)
    end
end

@testset "Binomial logit: covariate route keeps one clamp for score, value and merit (#870)" begin
    # This route still takes its score and value from the two-argument clamp. A mode search
    # whose merit used the core's unclamped density returned -Inf for this site.
    β = [15.715534236063458, 4.787829422431, 18.217346966484648, -11.331313617235676,
         11.160041471593477, 3.2970236752587114]
    Λ = reshape([-11.480874316650521, -3.1750274475450717, 0.0399702837935829,
                 -8.190190674922258, 6.3943649002925955, 7.854883219048187], 6, 1)
    Y = reshape([0, 0, 1, 1, 0, 0], 6, 1); N = ones(Int, 6, 1)
    v = _GMlt._marginal_loglik_offset(_GMlt.Binomial(), Y, N, Λ, β, zeros(6, 1), _GMlt.LogitLink())
    @test isapprox(v, -41.640105029430224; rtol = 1e-8)
end

@testset "Binomial logit: AGHQ k = 1 is the Laplace site past |η| = 27.6 (#870)" begin
    fam = _GMlt.Binomial(); lk = _GMlt.LogitLink()
    y = [1, 0]; n = [1, 1]; Λ = reshape([0.5, 0.3], 2, 1); β = [-29.0, 29.0]
    @test _GMlt.aghq_stage1a_loglik_site(fam, y, n, Λ, β, lk; k = 1) ==
          _GMlt.laplace_loglik_site(fam, y, n, Λ, β, lk)
end

@testset "Binomial logit: the AGHQ adapter's mode start matches its clamped joint (#870)" begin
    # The adapter's joint keeps μ inside [1e-12, 1 - 1e-12]. Started from the core's unclamped
    # mode, its mode check failed at this site.
    β = [-16.63571153177289, -36.877930553275526, 18.908404073387555, -31.721163881012703,
         6.536212121972109, 21.53464764054168]
    Λ = reshape([-3.9994497653286807, 0.7220000684690763, -1.9217475725091995,
                 -4.6945981976376485, -1.3009621710080703, 7.518048352270308], 6, 1)
    Y = reshape([0, 5, 0, 1, 3, 2], 6, 1); N = reshape([5, 5, 1, 1, 5, 5], 6, 1)
    prob = _GMlt.aghq_binomial_problem(Y, 1; k = 5, N = N)
    θ = [β; _GMlt.pack_lambda(Λ)]
    @test isapprox(prob.objective(θ, prob.adapt(θ)), 206.4437267176318; rtol = 1e-8)
end
