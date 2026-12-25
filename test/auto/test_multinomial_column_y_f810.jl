# fit_multinomial_gllvm: an n×1 column Y with n == K fitted to loglik = -Inf (the objective
# re-read Y as a one-hot candidate once n_categories = K was known and scored 1e12), and a
# one-hot Y with a conflicting n_categories had the keyword ignored with no message.
using Test, GLLVModels

@testset "multinomial: column Y with n == K, one-hot vs n_categories (f8-10-1214)" begin
    y = [1, 2, 3, 4]
    fv = fit_multinomial_gllvm(y)
    fc = fit_multinomial_gllvm(reshape(y, 4, 1))
    @test fv.converged && isfinite(fv.loglik)
    @test fc.n_categories == 4
    @test fc.loglik == fv.loglik
    @test fc.converged == fv.converged
    @test fc.β == fv.β
    @test fv.loglik ≈ 4 * log(1 / 4) atol = 1e-6

    y3 = [1, 2, 3, 1, 2, 3, 3]                       # n ≠ K column: unchanged
    @test fit_multinomial_gllvm(reshape(y3, :, 1)).loglik == fit_multinomial_gllvm(y3).loglik

    oh = zeros(Int, 3, length(y3)); for (i, k) in enumerate(y3); oh[k, i] = 1; end
    @test fit_multinomial_gllvm(oh).loglik == fit_multinomial_gllvm(y3).loglik
    @test fit_multinomial_gllvm(oh; n_categories = 3).loglik == fit_multinomial_gllvm(y3).loglik
    @test_throws ArgumentError fit_multinomial_gllvm(oh; n_categories = 5)
    @test_throws ArgumentError GLLVModels.multinomial_loglik(oh, zeros(4); n_categories = 5)

    # an integer-valued code too large for Int is an ArgumentError, not an InexactError
    @test_throws ArgumentError GLLVModels.multinomial_loglik([1, 2, 1e300], zeros(2))
end
