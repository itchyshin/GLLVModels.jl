using GLLVModels, Test, Random
using Distributions: NegativeBinomial
using Optim: BFGS, iterations

@testset "Released matrix-to-formula migrations" begin
    @testset "Gaussian with a shared slope and explicit optimizer" begin
        rng = MersenneTwister(614)
        p, n, K = 3, 64, 1
        x = range(-1.0, 1.0; length=n)
        offset = 0.2 .* sin.(x)
        Y = [0.4, -0.7, 0.2] .+ 0.9 .* x' .+ offset' .+
            [0.65, -0.45, 0.5] * randn(rng, n)' .+ 0.33 .* randn(rng, p, n)
        X = zeros(p, n, p + 1)
        for r in 1:p
            X[r, :, r] .= 1
            X[r, :, end] .= x
        end
        # The middle coefficient is held at zero to check the ordering of the
        # three response intercepts before the shared slope.
        fixed = [false, true, false, false]
        for budget in (250, 1)
            controls = (; K, offset=reshape(offset, 1, n), optimizer=:bfgs,
                        iterations=budget, g_tol=1e-8, β_fixed=fixed)
            old = fit_gaussian_gllvm(Y; X, controls...)
            new = gllvm(@formula(y ~ 1 + x), Y, (; x); controls...)
            @test new.converged == old.converged == (budget > 1)
            @test loglikelihood(new) == loglikelihood(old)
            @test coef(new) == coef(old)
            @test iszero(coef(new)[2])
            @test sigma_y_site(new) == sigma_y_site(old)
            @test predict(new, Y; X) == predict(old, Y; X)
            @test optimizer_info(new).requested === :bfgs
            @test optimizer_info(new).actual === optimizer_info(old).actual === BFGS
            @test [stage.controls for stage in optimizer_info(new).stages] ==
                  [stage.controls for stage in optimizer_info(old).stages]
            @test iterations(new.optim_result) == iterations(old.optim_result)
            if budget == 1
                @test iterations(new.optim_result) == budget
            end
        end
    end

    @testset "NB2 shared dispersion with an offset and an observation mask" begin
        rng = MersenneTwister(617)
        p, n, K = 3, 72, 1
        offset = reshape(0.4 .* sin.(range(0, 5; length=n)), 1, n)
        η = [1.2, 1.45, 1.15] .+ offset .+ [0.8, -0.5, 0.6] * randn(rng, n)'
        r = 3.5
        Y = [rand(rng, NegativeBinomial(r, r / (r + exp(η[i, j])))) for i in 1:p, j in 1:n]
        mask = trues(p, n)
        mask[1, 4] = mask[2, 12] = mask[3, 21] = false
        data = (;)
        family = NegativeBinomial()
        # The complete fit also checks predictions. The masked fit uses the
        # measured cells for fitting, with a deliberately changed hidden count.
        for selected in (nothing, mask)
            old = fit_gllvm(Y; family, K, offset, mask=selected)
            input = copy(Y)
            if selected !== nothing
                input[.!selected] .= 1000
            end
            new = gllvm(@formula(y ~ 1), input, data;
                        family, K, offset, mask=selected, disp_group=nothing)
            @test new isa typeof(old)
            @test new.r == old.r
            @test new.β == old.β
            @test new.Λ == old.Λ
            @test new.offset == old.offset
            @test loglikelihood(new) == loglikelihood(old)
            @test nobs(new, input; mask=selected) ==
                  (selected === nothing ? length(input) : count(mask))
            @test new.converged == old.converged
            if selected === nothing
                old_link = predict(old, input; type=:link)
                @test predict(new, input; type=:link) == old_link
                @test predict(new, input) ≈ exp.(old_link) atol=1e-12 rtol=0
            end
        end
        grouped = gllvm(@formula(y ~ 1), Y, data; family, K, offset)
        @test length(grouped.r_group) == p
    end
end
