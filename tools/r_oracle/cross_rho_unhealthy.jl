using GLLVModels, Test

@testset "Native cross-rho refusal with no healthy fits" begin
    one = ones(1, 1)
    refit(K, rho) = (; loglik = -(rho - 0.25)^2, converged = false, pd_hessian = false)
    @test_throws r"no refit with finite logLik" profile_cross_rho(one, one, one, [-0.25, 0.25], refit)
end
