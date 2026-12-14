using GLLVModels, LinearAlgebra, Test

@testset "Structured Gaussian information criteria use observed cells" begin
    values = [sin(i + j/3) + 0.2 * cos(i*j) for i in 1:3, j in 1:12]
    Y = Matrix{Union{Missing,Float64}}(values)
    Y[2, 3] = missing
    Y[:, 7] .= missing
    mask = .!ismissing.(Y)
    units = collect(axes(Y, 2))
    p, n = size(Y)
    K = [0.65^abs(i-j) for i in units, j in units]
    tip = Matrix{Float64}(I, n, n)
    sources = [SourceCovariance(K; groups=units, name=:phy, mode=:indep),
               SourceCovariance(tip; groups=units, name=:tip, mode=:indep)]
    selected = findall(vec(mask))
    trait = mod1.(selected, p)
    unit = cld.(selected, p)
    design = GLLVModels._trait_mean_design(p, n)
    fixed_sd = 0.2
    theta = [0.2, -0.1, 0.3, log(0.6), log(0.4), log(0.5), log(0.3), log(0.7), log(0.8)]
    B = [Diagonal(exp.(2 .* theta[4:6])), Diagonal(exp.(2 .* theta[7:9]))]
    full_covariance = kron(K, B[1]) + kron(tip, B[2]) + fixed_sd^2 * I
    residual = vec(values)[selected] - design[selected, :] * theta[1:p]
    L = cholesky(Symmetric(full_covariance[selected, selected]))
    expected = (length(selected)*log(2pi) + logdet(L) + dot(residual, L \ residual)) / 2
    actual = GLLVModels._masked_rank_gaussian_nll(theta, vec(values)[selected], design[selected, :],
        sources, p, [K[unit, unit], tip[unit, unit]], trait, fixed_sd)
    @test actual ≈ expected atol=1e-12

    ranks = (phy=[0, 1], tip=[0])
    options = (; ranks, criterion=:bic, sigma_eps_fixed=fixed_sd, iterations=0)
    derived = select_lv(Y, sources; options...)
    values[.!mask] .= NaN
    explicit = select_lv(values, sources; mask, options...)
    @test length(explicit.attempts) == 2
    @test derived.best === explicit.best === nothing
    @test derived.observation_mask == explicit.observation_mask == mask
    @test explicit.observation_mask !== mask
    for (a, b) in zip(derived.attempts, explicit.attempts)
        @test a.status === b.status === :nonconverged
        @test a.loglik == b.loglik
        @test a.nobs == 32
        @test a.bic ≈ -2a.loglik + log(32) * a.npar
        @test a.bic_sites ≈ -2a.loglik + log(11) * a.npar
    end
    aliased = select_lv(Y, sources; ranks, criterion=:bic)
    @test all(row -> row.status == :error && occursin("cannot rule out residual confounding", row.message),
              aliased.attempts)
    pure_latent = SourceCovariance(tip; groups=units, name=:tip, rank=p, unique=false)
    latent_alias = select_lv(Y, [sources[1], pure_latent]; ranks=(phy=[0],), criterion=:bic)
    @test occursin("cannot rule out residual confounding", only(latent_alias.attempts).message)
    disjoint = Matrix{Union{Missing,Float64}}(missing, p, n)
    for j in units
        disjoint[mod1(j, p), j] = sin(j)
    end
    one_loading = SourceCovariance(tip; groups=units, name=:tip, rank=1, unique=false)
    disjoint_alias = select_lv(disjoint, [sources[1], one_loading]; ranks=(phy=[0],), criterion=:bic)
    @test occursin("cannot rule out residual confounding", only(disjoint_alias.attempts).message)
    replicated = repeat(1:6; inner=2)
    replicated_tip = SourceCovariance(Matrix{Float64}(I, 6, 6); groups=replicated,
                                      name=:tip, mode=:indep)
    supported = select_lv(Y, [sources[1], replicated_tip]; ranks=(phy=[0],),
                          criterion=:bic, iterations=0)
    @test only(supported.attempts).status === :nonconverged
    @test isfinite(only(supported.attempts).loglik)
    @test_throws ArgumentError select_lv(Y, sources; ranks, criterion=:blocked_cv)
    @test_throws ArgumentError select_lv(Y, sources; ranks, criterion=:bic, family=GLLVModels.Poisson())
end
