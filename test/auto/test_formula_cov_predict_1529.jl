# Issue #1529: @formula Beta/Gamma/Ordinal covariate fits need in-sample
# predict(fit, Y, X), keyword X (as GllvmCovFit after #1457), and
# population-level new-site predict(fit, X).
using GLLVModels, Test, Random, Distributions, StatsModels

function _p1529_site_design(p::Int, n::Int, x::AbstractVector)
    X = zeros(p, n, 1)
    for s in 1:n, t in 1:p
        X[t, s, 1] = x[s]
    end
    return X
end

function _p1529_newsite_design(p::Int, xnew::AbstractVector)
    n = length(xnew)
    X = zeros(p, n, 1)
    for s in 1:n, t in 1:p
        X[t, s, 1] = xnew[s]
    end
    return X
end

function _p1529_need_x_error(fit, Y)
    err = try
        predict(fit, Y)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("provide the same X", err.msg)
    err_nothing = try
        predict(fit, Y; X = nothing)
        nothing
    catch e
        e
    end
    @test err_nothing isa ArgumentError
    @test occursin("provide the same X", err_nothing.msg)
end

@testset "#1529 formula cov predict: Beta/Gamma/Ordinal" begin
    Random.seed!(11271127)
    p, n = 5, 30
    x = collect(range(-1.0, 1.0; length = n))
    data = (x = x,)
    X = _p1529_site_design(p, n, x)
    Xnew = _p1529_newsite_design(p, [-0.5, 0.0, 1.0])

    Yβ = [clamp(rand(Beta(2, 5)) + 0.05 * x[s], 1e-4, 1 - 1e-4) for t in 1:p, s in 1:n]
    fitβ = gllvm(@formula(y ~ 1 + x), Yβ, data; family = Beta(), K = 1, iterations = 400)
    @test fitβ isa BetaGroupedCovFit
    μβ = predict(fitβ, Yβ, X)
    @test size(μβ) == (p, n)
    @test all(0 .< μβ .< 1)
    @test predict(fitβ, Yβ; X = X) == μβ
    @test fitted(fitβ, Yβ, X) == μβ
    _p1529_need_x_error(fitβ, Yβ)
    ηβ = predict(fitβ, Xnew; type = :link)
    @test ηβ ≈ fitβ.β .+ GLLVModels._build_offset(Xnew, fitβ.γ)
    μβ_new = predict(fitβ, Xnew)
    @test size(μβ_new) == (p, 3)
    @test all(0 .< μβ_new .< 1)
    @test μβ_new ≈ GLLVModels.linkinv.(Ref(fitβ.link), GLLVModels._clamp_eta.(ηβ))
    @test_throws ArgumentError predict(fitβ, Xnew; type = :class)

    Yg = [rand(Gamma(2, 2.0)) for t in 1:p, s in 1:n]
    fitγ = gllvm(@formula(y ~ 1 + x), Yg, data; family = Gamma(), K = 1, iterations = 400)
    @test fitγ isa GammaGroupedCovFit
    μg = predict(fitγ, Yg, X)
    @test size(μg) == (p, n)
    @test all(μg .> 0)
    @test predict(fitγ, Yg; X = X) == μg
    @test fitted(fitγ, Yg, X) == μg
    _p1529_need_x_error(fitγ, Yg)
    ηγ = predict(fitγ, Xnew; type = :link)
    @test ηγ ≈ fitγ.β .+ GLLVModels._build_offset(Xnew, fitγ.γ)
    μg_new = predict(fitγ, Xnew)
    @test size(μg_new) == (p, 3)
    @test all(μg_new .> 0)
    @test μg_new ≈ GLLVModels.linkinv.(Ref(fitγ.link), GLLVModels._clamp_eta.(ηγ))

    Yo = [rand(1:4) for t in 1:p, s in 1:n]
    fito = gllvm(@formula(y ~ 1 + x), Yo, data; family = Ordinal(), K = 1, iterations = 500)
    @test fito isa OrdinalPerTraitCovFit
    cls = predict(fito, Yo, X)
    @test size(cls) == (p, n)
    @test all(1 .<= cls .<= 4)
    @test predict(fito, Yo; X = X) == cls
    @test predict(fito, Yo, X; type = :response) == cls
    _p1529_need_x_error(fito, Yo)
    ηo = predict(fito, Xnew; type = :link)
    @test ηo ≈ fito.β .+ GLLVModels._build_offset(Xnew, fito.γ)
    cls_new = predict(fito, Xnew)
    @test size(cls_new) == (p, 3)
    @test all(1 .<= cls_new .<= 4)
    @test predict(fito, Xnew; type = :response) == cls_new
    Po = predict(fito, Xnew; type = :prob)
    @test size(Po) == (p, 3, 4)
    @test all(0 .<= Po .<= 1)
end
