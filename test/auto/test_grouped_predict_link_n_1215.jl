using Test
using GLLVModels
using LinearAlgebra
using SparseArrays

# Binomial predict(fit, new_design; type = :link) must not demand N: the linear
# predictor does not use the trials. :response on a new design still needs N.
function _gpl_design(p::Int, n::Int)
    D = zeros(p * n, p)
    for obs in 1:n, trait in 1:p
        D[(obs - 1) * p + trait, trait] = 1.0
    end
    D
end

function _gpl_fit()
    p, n = 2, 3
    beta = [log(2.0), log(3.0)]
    term = GroupingTerm(:unit; mode = :indep)
    parameters = [beta; log(0.5); log(0.6)]
    labels = ["trait1", "trait2", "unit.log_sd[1]", "unit.log_sd[2]"]
    return GroupedNonGaussianFit(beta, GLLVModels.Binomial(), nothing,
        [Matrix(Diagonal([0.25, 0.36]))], [term], parameters,
        -12.5, true, 1e-8, 0.25, true, 7, :converged, _gpl_design(p, n),
        Union{String,Symbol}["trait1", "trait2"], labels, (p, n),
        [1.0 2.0 1.0; 2.0 1.0 4.0], [5.0 10.0 2.0; 4.0 3.0 6.0],
        [sparse(collect(1:n), collect(1:n), ones(n), n, n)], :binomial, :none, :ok)
end

@testset "grouped Binomial predict :link needs no N (Q-F16-4)" begin
    fit = _gpl_fit()
    new_design = _gpl_design(2, 4)
    new_trials = [4.0 5.0 6.0 7.0; 2.0 3.0 4.0 5.0]
    eta = reshape(new_design * fit.beta, 2, 4)
    @test GLLVModels.predict(fit, new_design; type = :link) == eta
    @test GLLVModels.predict(fit, new_design; type = :link, N = new_trials) == eta
    # a wrong N is still reported with :link
    @test_throws DimensionMismatch GLLVModels.predict(fit, new_design; type = :link, N = ones(2, 3))
    @test_throws ArgumentError GLLVModels.predict(fit, new_design; type = :link, N = fill(1.5, 2, 4))
    # :response and :mean on a new design still require N
    @test_throws ArgumentError GLLVModels.predict(fit, new_design)
    @test_throws ArgumentError GLLVModels.predict(fit, new_design; type = :response)
    @test_throws ArgumentError GLLVModels.predict(fit, new_design; type = :mean)
    @test GLLVModels.predict(fit, new_design; N = new_trials) ==
          new_trials .* inv.(1.0 .+ exp.(-eta))
end
