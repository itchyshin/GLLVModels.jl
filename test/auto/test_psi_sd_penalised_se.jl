using GLLVModels, Test, LinearAlgebra

# `_psi_sd_diagnostics` computes the curvature of the penalised Hessian and then of the
# unpenalised one through a nested helper. The helper assigned `se`, which is the same
# variable as the outer `se` (a closure shares its enclosing locals), so the second call
# overwrote the penalised standard errors with the unpenalised ones whenever the unpenalised
# Hessian was positive definite. `standard_errors` is documented as `se_type = :penalised`;
# on a source fit with Gamma priors on two Psi SDs it was up to 5.4 times the value gllvmTMB
# reports, and the inflated-SE screen (`standard_errors_admissible`, `:degenerate`) read the
# wrong numbers. With a non-positive-definite unpenalised Hessian the helper returned early
# and the result was right, which is the only case the existing tests exercised.

@testset "penalised standard errors come from the penalised Hessian" begin
    target = (target = :unique_variance, parameter_index = 2, kernel = :oak, trait = :t1)
    H = [4.0 0.5; 0.5 9.0]            # penalised
    H0 = [4.0 0.05; 0.05 0.01]        # unpenalised, still positive definite
    base = (optimizer_finished = true, logLik = -0.92, log_prior = -0.10,
            gradient = [0.0, 0.0], hessian = H, hessian_unpenalised = H0,
            theta = [0.0, log(0.4)], parameter_names = ["beta:t1", "oak.unique_sd[t1]"],
            prior_targets = [target])
    d = GLLVModels._psi_sd_diagnostics(; base...)
    @test d.pd_hessian && d.pd_hessian_unpenalised
    @test d.se_type === :penalised
    @test d.standard_errors ≈ sqrt.(diag(inv(H))) rtol = 1e-12
    @test !(d.standard_errors ≈ sqrt.(diag(inv(H0))))

    # the inflated-SE screen reads the penalised errors: a weak unpenalised direction that
    # the prior holds is admissible ...
    weak = GLLVModels._psi_sd_diagnostics(; merge(base, (hessian_unpenalised = [4.0 0.0; 0.0 1e-12],))...)
    @test weak.pd_hessian_unpenalised
    @test weak.standard_errors ≈ sqrt.(diag(inv(H))) rtol = 1e-12
    @test weak.standard_errors_admissible && isempty(weak.inflated_se_params)
    @test weak.convergence_status === :converged
    # ... and a weak penalised direction is flagged even when the unpenalised one is sharp
    sharp = GLLVModels._psi_sd_diagnostics(; merge(base, (hessian = [1.0 0.0; 0.0 1e-12],
                                                          hessian_unpenalised = [1.0 0.0; 0.0 2.0]))...)
    @test !sharp.standard_errors_admissible
    @test only(sharp.inflated_se_params).name == "oak.unique_sd[t1]"
    @test sharp.convergence_status === :degenerate
end
