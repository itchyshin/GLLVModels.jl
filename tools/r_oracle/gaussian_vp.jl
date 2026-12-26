# Usage: julia --startup-file=no --project=ENV gaussian_vp.jl matched-vp.csv
using GLLVModels, LinearAlgebra, Statistics, Test

lines = readlines(only(ARGS))
@test first(lines) == "id,a,b,c,d"
Y = stack([parse.(Float64, split(line, ',')[2:5]) for line in lines[2:end]])
p, n = size(Y)
X = zeros(p, n, p)
for j in 1:p
    X[j, :, j] .= 1
end

@testset "Identified Gaussian variance shares" begin
    fit = fit_gaussian_gllvm(Y; K = 1, has_diag = true, X)
    @test fit.converged
    shared = vec(sum(abs2, fit.pars.Λ; dims = 2))
    folded_diag = fit.pars.σ²_B .+ fit.pars.σ²_W .+ abs2(fit.pars.σ_eps)
    covariance = sigma_y_site(fit)
    @test diag(covariance) ≈ shared + folded_diag
    shares = hcat(shared, folded_diag) ./ diag(covariance)
    @test vec(sum(shares; dims = 2)) ≈ ones(p)
    @test shares[:, 1] ≈ extract_proportions(fit)
    # Construct the R display split from the observed-data convention.
    fixed_residual_sd = max(1e-3 * std(vec(Y)), 1e-6)
    residual_share = abs2(fixed_residual_sd) ./ diag(covariance)
    r_columns = hcat(shares[:, 1], shares[:, 2] - residual_share, residual_share)
    @test isapprox(fixed_residual_sd, 0.001418311617077593; rtol = 1e-12)
    r_vp = [0.7280889362440615 0.2719092555659043 1.808190034098111e-6;
            0.5764704417809285 0.4235271916184810 2.366600590425284e-6;
            0.6760004317082990 0.3239963497181763 3.218573524634033e-6;
            0.3378394243850010 0.6621578572312268 2.718383772190077e-6]
    @test maximum(abs, r_columns - r_vp) < 5e-6
    @test maximum(abs, residual_share - r_vp[:, 3]) < 2e-11
    data = (id = collect(1:n), a = Y[1, :], b = Y[2, :], c = Y[3, :], d = Y[4, :])
    rfit = GLLVModels.R.gllvm(:(traits(a, b, c, d) ~ 1 + latent(1 | id, d = 1)), data;
                                 unit = "id")
    @test rfit.fit.converged
    vp = GLLVModels.R.VP(rfit)
    @test vp.rownames == ["a", "b", "c", "d"]
    @test vp.colnames == ("rr_B", "diag_B", "residual")
    @test maximum(abs, Matrix(vp) - r_vp) < 1e-5
    @test maximum(abs, vp[:, 3] - r_vp[:, 3]) < 2e-11
    @test abs(rfit.fit.loglik - (-283.4117056213356)) < 1e-6
    r_sigma = [1.1124980257623 0.6299985330329 -0.5849991968545 0.4500007941642;
               0.6299985330329 0.8499988765640 -0.4549997178449 0.3500008811562;
               -0.5849991968545 -0.4549997178449 0.6249998105499 -0.3250011287947;
               0.4500007941642 0.3500008811562 -0.3250011287947 0.7400014169142]
    @test maximum(abs, covariance - r_sigma) < 1e-5
    @test maximum(abs, rfit.fit.Λ * rfit.fit.Λ' + Diagonal(rfit.fit.φ²) - r_sigma) < 1e-5
    @test GLLVModels.VP(fit) ≈ shares
    println((likelihood = fit.logLik, shares, covariance, r_columns, qualified = Matrix(vp)))
end
