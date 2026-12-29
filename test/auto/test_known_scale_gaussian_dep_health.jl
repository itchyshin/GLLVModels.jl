using GLLVModels, LinearAlgebra, Test

@testset "Known-SD Gaussian public covariance and fitted score" begin
    wide = (unit=1:6, a=[-2.,-1.,0.,1.,2.,0.], b=[-1.,1.,-2.,2.,1.,-1.])
    form = :(responses(a,b) ~ 1 + dep(1 | unit))
    sd = 0.25
    fit = gllvm(form, wide; known_sigma_eps=sd)
    expected = Matrix(vcov(fit; corr=true))
    @test diag(expected) == ones(2)
    for multiplier in (1e-80, 1e80)
        scaled = (unit=wide.unit, a=wide.a .* multiplier, b=wide.b .* multiplier)
        rescaled_fit = gllvm(form, scaled; known_sigma_eps=sd*multiplier)
        @test Matrix(vcov(rescaled_fit; corr=true)) ≈ expected atol=2e-15 rtol=0
        @test Matrix(vcov(rescaled_fit)) ./ abs2(multiplier) ≈ Matrix(vcov(fit))
    end
    @test sum(diagnostic_table(residuals(fit); table=:fit_health_status).n) == 14

    # Move one retained measurement to test the score away from stationarity.
    # The fitted coordinates stay fixed for this check.
    L = cholesky(Symmetric(Matrix(extract_Sigma(fit).Sigma))).L
    theta = [coef(fit); L[1,1]; L[2,2]; L[2,1]]
    fit.responses[1,1] += 0.65
    function likelihood(coords)
        lower = [coords[3] zero(coords[3]); coords[5] coords[4]]
        V = lower * lower' + sd^2 * I
        E = fit.responses .- coords[1:2]
        return (size(E,2) * logdet(V) + sum(E .* (V \ E))) / 2
    end
    step = 1e-5
    finite_difference = map(eachindex(theta)) do index
        direction = zeros(length(theta))
        direction[index] = step
        return (likelihood(theta + direction) - likelihood(theta - direction)) / (2 * step)
    end
    expected_score = maximum(abs, finite_difference)
    @test expected_score > 0.01
    report = check_gllvmTMB(fit; se=false)
    row = only(findall(==("max_gradient"),report.component))
    @test report.status[row] == "WARN"
    @test parse(Float64,report.value[row]) ≈ expected_score rtol=5e-4
    row = only(findall(==("max_fixed_se"),report.component))
    @test ismissing(report.value[row])
    row = only(findall(==("boundary_sigma_eps"),report.component))
    @test check_gllvmTMB(fit; sigma_eps_thresh=10.0).status[row] == "PASS"
end
