using GLLVModels, LinearAlgebra, Test

@testset "Known sampling covariance uses retained fitted rows" begin
    unit = [1, 2, 3, 4, 1, 2, 3, 4]
    response = repeat(["b", "a"]; inner=4)
    value = [1.1, 0.4, -0.2, 0.5, 0.9, -0.7, 1.3, -0.1]
    data = (; unit, response, value)
    V = Matrix(Diagonal(range(0.025, 0.11; length=length(value))))
    formula = :(value ~ 0 + response + meta_V(V))
    fit = gllvm(formula, data; known_V=V)
    @test fit.fit.converged
    @test GLLVModels.modelframe(fit).unit == unit
    @test GLLVModels.modelframe(fit).response == response
    @test GLLVModels.modelframe(fit).value == value

    # Compute the two fitted estimands from the complete Gaussian marginal.
    X = GLLVModels.modelmatrix(fit)
    C = Symmetric(V + (fit.fit.sigma2 + 1e-8)*I)
    beta = (X' * (C \ X)) \ (X' * (C \ value))
    fixed = X * beta
    conditional = fixed + (V + 1e-8I) * (C \ (value - fixed))
    @test collect(coef(fit)) ≈ beta
    @test predict(fit; re_form=:zero) ≈ fixed
    @test fitted(fit) ≈ conditional
    @test collect(stderror(fit)).^2 ≈ diag(Matrix(vcov(fit)))
    @test GLLVModels.dof_residual(fit) == length(value) - length(beta) - 1
    # Returned frame and design can be changed without corrupting the fit.
    view = GLLVModels.modelframe(fit)
    view.value[1] += 100
    @test GLLVModels.modelframe(fit).value[1] == value[1]
    @test_throws ArgumentError gllvm(formula, data; known_V=-V)
end

@testset "Poisson known sampling modes and scales" begin
    family = GLLVModels.Poisson()
    unit = repeat(1:6, 2)
    response = repeat(["b", "a"]; inner=6)
    value = [0, 1, 3, 2, 1, 2, 2, 1, 4, 1, 0, 3]
    data = (; unit, response, value)
    x = cos.(eachindex(value))
    V = Matrix(Diagonal(range(0.023, 0.105; length=length(value)))) + 0.03*(x*x')
    formula = :(value ~ 0 + response + meta_V(V))
    fit = gllvm(formula, data; known_V=V, family)
    @test fit.fit.converged

    eta = predict(fit; type=:link)
    fixed = predict(fit; type=:link, re_form=:zero)
    mu = fitted(fit)
    @test maximum(abs, (V + 1e-8I) \ (eta - fixed) - (value - mu)) < 1e-8
    @test mu ≈ exp.(eta)
    @test fixed ≈ GLLVModels.modelmatrix(fit) * collect(coef(fit))
    @test collect(stderror(fit)).^2 ≈ diag(Matrix(vcov(fit)))
    @test GLLVModels.dof_residual(fit) == length(value) - 2

    fresh = (unit=[14, 13], response=["a", "b"])
    link = predict(fit, fresh; type=:link, re_form=:zero)
    @test predict(fit; newdata=fresh, type=:response, re_form=:zero) ≈ exp.(link)
    for invalid in (-1.0, 1.5)
        bad = merge(data, (; value=[invalid; value[2:end]]))
        @test_throws ArgumentError gllvm(formula, bad; known_V=V, family)
    end
end
