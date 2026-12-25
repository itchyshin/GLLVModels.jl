# RowEffectFit predict/getLV site-count validation (#1565).
using GLLVModels, Test, Distributions

@testset "RowEffectFit predict site-count validation (#1565)" begin
    Y = [
        4 1 1 2 4 3 4 1 2 4 2 2 5 1 1 5 4 2 4 4
        1 5 1 2 3 3 5 2 2 2 6 3 5 4 5 5 5 4 2 0
        2 2 5 6 2 5 4 1 6 4 6 1 3 1 4 6 1 2 2 3
        5 2 1 0 3 3 4 1 4 5 4 3 5 1 4 4 0 1 4 1
        2 4 6 3 4 2 1 2 1 5 3 6 2 3 0 3 6 6 2 2
    ]
    p, n = size(Y)
    fit = fit_roweffect_gllvm(Y; family = Poisson(), K = 1, iterations = 80)

    # In-sample training-size behavior is unchanged.
    η = predict(fit, Y; type = :link)
    μ = predict(fit, Y; type = :response)
    @test size(η) == (p, n)
    @test size(μ) == (p, n)
    @test all(isfinite, η)
    @test all(isfinite, μ)
    @test predict(fit, Y) == μ
    @test fitted(fit, Y) == μ
    @test μ ≈ exp.(η)
    Z = getLV(fit, Y; rotate = false)
    @test size(Z) == (n, 1)
    @test η ≈ fit.β .+ repeat(fit.ρ', p, 1) .+ fit.Λ * Z' atol = 1e-12

    Ym = Matrix{Union{Missing, Int}}(Y)
    Ym[1, 1] = missing
    @test size(predict(fit, Ym)) == (p, n)
    @test size(getLV(fit, Ym)) == (n, 1)

    # Fewer sites than training throws a clear ArgumentError instead of DimensionMismatch.
    Y_few = Y[:, 1:5]
    for fn in (
        () -> predict(fit, Y_few),
        () -> predict(fit, Y_few; type = :link),
        () -> predict(fit, Y_few; type = :response),
        () -> fitted(fit, Y_few),
        () -> getLV(fit, Y_few),
        () -> residuals(fit, Y_few),
        () -> predict(fit, Ym[:, 1:5]),
        () -> getLV(fit, Ym[:, 1:5]),
    )
        err = try
            fn()
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin(string(n), err.msg)
        @test occursin("5", err.msg)
    end

    # Zero sites and more sites than training also throw ArgumentError.
    Y_empty = Y[:, 1:0]
    @test_throws ArgumentError predict(fit, Y_empty)
    @test_throws ArgumentError getLV(fit, Y_empty)

    Y_more = hcat(Y, Y[:, 1:2])
    for fn in (() -> predict(fit, Y_more), () -> getLV(fit, Y_more))
        err = try
            fn()
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin(string(n), err.msg)
        @test occursin(string(n + 2), err.msg)
    end

    # Invalid `type` is still caught before site-count validation.
    err_type = try
        predict(fit, Y_few; type = :mean)
        nothing
    catch e
        e
    end
    @test err_type isa ArgumentError
    @test occursin("type must be :link or :response; got :mean", err_type.msg)
end
