# refs #1509: one-arg coeftable(fit) / coef_table(fit) throws an ArgumentError
# naming the required response matrix Y rather than a raw MethodError.
using GLLVModels, Test, Random, Distributions

@testset "coeftable missing-Y ArgumentError guidance (refs #1509)" begin
    rng = MersenneTwister(1509)
    p, K, n = 4, 1, 30

    Λ = [0.6; -0.4; 0.5; 0.3]
    Y_gauss = reshape(Λ, p, K) * randn(rng, K, n) .+ 0.4 .* randn(rng, p, n)
    fit_gauss = fit_gaussian_gllvm(Y_gauss; K = K)

    η_pois = 1.0 .+ 0.4 .* (reshape(Λ, p, K) * randn(rng, K, n))
    Y_pois = [rand(rng, Poisson(exp(η_pois[t, s]))) for t in 1:p, s in 1:n]
    fit_pois = fit_poisson_gllvm(Y_pois; K = K, iterations = 80)

    @testset "GllvmFit (Gaussian)" begin
        @test fit_gauss isa GllvmFit

        err = try
            coeftable(fit_gauss)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("Y", err.msg)
        @test occursin("coeftable(fit, Y)", err.msg)

        err_kw = try
            coeftable(fit_gauss; level = 0.90)
            nothing
        catch e
            e
        end
        @test err_kw isa ArgumentError
        @test occursin("coeftable(fit, Y)", err_kw.msg)

        err_ct = try
            coef_table(fit_gauss)
            nothing
        catch e
            e
        end
        @test err_ct isa ArgumentError
        @test occursin("Y", err_ct.msg)
        @test occursin("coef_table(fit, Y)", err_ct.msg)

        ct = coeftable(fit_gauss, Y_gauss)
        @test ct isa GllvmCoefTable
        @test length(ct.term) == length(ct.estimate) > 0
    end

    @testset "PoissonFit" begin
        @test fit_pois isa PoissonFit

        err = try
            coeftable(fit_pois)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("Y", err.msg)
        @test occursin("coeftable(fit, Y)", err.msg)

        err_ct = try
            coef_table(fit_pois)
            nothing
        catch e
            e
        end
        @test err_ct isa ArgumentError
        @test occursin("Y", err_ct.msg)
        @test occursin("coef_table(fit, Y)", err_ct.msg)

        ct = coeftable(fit_pois, Y_pois)
        @test ct isa GllvmCoefTable
        @test length(ct.term) == length(ct.estimate) > 0
    end

    @testset "no method ambiguities for coeftable or coef_table" begin
        touched = (:coeftable, :coef_table)
        ambs = Test.detect_ambiguities(GLLVModels)
        hit = filter(ambs) do (a, b)
            a.name in touched || b.name in touched
        end
        @test isempty(hit)
    end
end
