# Compare the effect of selecting Julia's fixed-effect block on the stored fixtures.
using DelimitedFiles, GLLVModels, Test
import Distributions

root, out = ARGS
cases = (
    (name = "poisson", path = "poisson-wide-final/counts.csv", family = Distributions.Poisson(), rank = 1, fit_options = (;)),
    (name = "bernoulli", path = "binomial-bernoulli-default-r/responses.csv", family = Distributions.Binomial(), rank = 1, fit_options = (; hessian = :observed)),
    (name = "nb2", path = "nb2-interior/counts.csv", family = GLLVModels.NegativeBinomial(), rank = 2, fit_options = (; g_tol = 1e-7, iterations = 800)),
)
for case in cases
    @testset "Fixed effects for $(case.name)" begin
        values = readdlm(joinpath(root, case.path), ',', Any; skipstart = 1)
        table = (unit = Int.(values[:, 1]), response = String.(values[:, 2]), value = Int.(values[:, 3]))
        labels = sort(unique(table.response))
        units = sort(unique(table.unit))
        @test table.response == repeat(labels, length(units))
        @test table.unit == repeat(units; inner = length(labels))
        Y = reshape(table.value, length(labels), length(units))
        fit = gllvm(@formula(value ~ 1), table; case.family, K = case.rank, response = :response,
                    unit = :unit, case.fit_options...)
        @test fit.converged
        selector = ["beta[$i]" for i in eachindex(labels)]
        covariance = vcov(fit, Y; parm = selector)
        interval = confint(fit, Y; parm = selector, method = :wald)
        r, header = readdlm(joinpath(out, "$(case.name)-r-fixed.csv"), ',', Any; header = true)
        r_covariance = readdlm(joinpath(out, "$(case.name)-r-vcov.csv"), ',', Float64)
        @test vec(header) == ["response", "estimate", "lower", "upper"]
        @test r[:, 1] == labels
        @test interval.term == selector
        @info "Maximum absolute discrete inference differences" case = case.name estimate = maximum(abs.(coef(fit) .- r[:, 2])) covariance = maximum(abs.(covariance .- r_covariance)) lower = maximum(abs.(interval.lower .- r[:, 3])) upper = maximum(abs.(interval.upper .- r[:, 4]))
        @test all(isapprox.(coef(fit), r[:, 2]; atol = 1e-4, rtol = 0))
        @test all(isapprox.(covariance, r_covariance; atol = 1e-5, rtol = 0))
        @test all(isapprox.(interval.lower, r[:, 3]; atol = 1e-4, rtol = 0))
        @test all(isapprox.(interval.upper, r[:, 4]; atol = 1e-4, rtol = 0))
    end
end
