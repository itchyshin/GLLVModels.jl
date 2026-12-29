using GLLVModels, DelimitedFiles, Test
const GL = GLLVModels
const ref = ARGS[1]
@assert realpath(pathof(GL)) == realpath("src/GLLVModels.jl")

matrix(name) = readdlm(joinpath(ref, name * ".tsv"), '\t', Float64)
labels = readlines(joinpath(ref,"beta-labels.txt"))

@testset "Ordinary Gamma variational fixed-effect Wald" begin
    Y = matrix("response")
    @test size(Y) == (5, 140)
    unit = ["u" * lpad(string(i), 3, '0') for i in axes(Y,2)]
    table = (; unit, r1=Y[1,:], r2=Y[2,:], r3=Y[3,:], r4=Y[4,:], r5=Y[5,:])
    fit = gllvm(:(responses(r1,r2,r3,r4,r5) ~ 1 + latent(1 | unit, d=1, unique=false)),
                table; unit=:unit, family=GL.Gamma(), integration=:va)
    @test fit.fit.converged
    @test nobs(fit) == length(Y)
    @test abs(fit.elbo + only(matrix("objective"))) < 1e-6
    params = readdlm(joinpath(ref,"parameters.tsv"),'\t',Any)
    Rshape = exp.(Float64.(params[params[:,1] .== "log_phi_gamma",2]))
    @test exp.(fit.fit.logshape) ≈ Rshape atol=3e-5 rtol=0
    cov = vcov(fit)
    @test cov.rownames == labels
    @test collect(cov.colnames) == labels
    @test Matrix(cov) ≈ matrix("vcov") atol=2e-7 rtol=0
    info = vcov(fit; format=:report)
    @test info.covariance == cov
    @test info.route == "va_wald_profile_schur" && info.calibrated === false
    @test info.uncertainty_basis == "VA-Wald profiled Schur information"
    default = confint(fit)
    @test default.rownames == labels
    @test Matrix(default) ≈ matrix("interval95") atol=2e-6 rtol=0
    nine = confint(fit; level=.9, format=:report)
    @test nine.intervals.rownames == labels
    @test nine.route == info.route && !nine.calibrated
    @test Matrix(nine.intervals) ≈ matrix("interval90") atol=2e-6 rtol=0
    selection = [3,1,3]
    selected = confint(fit; parm=labels[selection], level=.9)
    @test selected == confint(fit; parm=selection, level=.9)
    @test selected.rownames == labels[selection]
    @test readlines(joinpath(ref,"selected90-labels.txt")) ==
          [labels[3], labels[1], labels[3] * ".1"]
    @test Matrix(selected) ≈ matrix("selected90") atol=2e-6 rtol=0
    @test Matrix(selected)[1,:] == Matrix(selected)[3,:]
    @test_throws ArgumentError confint(fit; method=:profile)
    @test_throws ArgumentError loglikelihood(fit)
    println("Gamma public covariance max gap: ", maximum(abs, Matrix(cov)-matrix("vcov")))
    println("Gamma default interval max gap: ", maximum(abs, Matrix(default)-matrix("interval95")))
end
