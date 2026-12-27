using Test, Random, Distributions, GLLVModels

# gllvmTMB's getResidualCor() is extract_Sigma(link_residual = "none"): the latent part only.
@testset "getResidualCor on Laplace count fits (refs #1480)" begin
    Random.seed!(77)
    Y = rand(Poisson(2), 4, 30)
    Yn = rand(NegativeBinomial(2, 0.4), 4, 28)
    withΛ(f, Λ) = typeof(f)((n === :Λ ? Λ : getfield(f, n) for n in fieldnames(typeof(f)))...)
    fits = ((fit_poisson_gllvm(Y; K = 1, iterations = 100), Y),
            (fit_nb_gllvm(Yn; K = 1, iterations = 120), Yn))
    for (fit, y) in fits
        # K = 1: one latent variable carries all of the covariance.
        s = sign.(vec(fit.Λ))
        @test all(!iszero, s)
        @test getResidualCor(fit, y) ≈ s * s'
        # Hand values: rows (1,0), (1,1), (0,2), (-3,0) have cosines 1/√2, 0, -1, ...
        r = 1 / sqrt(2)
        R = getResidualCor(withΛ(fit, [1.0 0.0; 1.0 1.0; 0.0 2.0; -3.0 0.0]))
        @test R ≈ [1 r 0 -1; r 1 r -r; 0 r 1 0; -1 -r 0 1]
        # Y and mask are accepted and ignored; level follows the grouped NB2 method.
        @test getResidualCor(fit) == getResidualCor(fit, y) == getResidualCor(fit, y; mask = trues(size(y)))
        @test getResidualCor(fit; level = :B) == getResidualCor(fit)
        @test_throws ArgumentError getResidualCor(fit; level = :unit_obs)
        # correlation() adds the link residual, so it is a different matrix.
        @test !(getResidualCor(fit, y) ≈ correlation(fit, y))
    end
end
