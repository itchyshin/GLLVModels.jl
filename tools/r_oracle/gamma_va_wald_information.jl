using GLLVModels, DelimitedFiles, ForwardDiff, LinearAlgebra, Test
const GL = GLLVModels
const OUT = only(ARGS)
readfloat(name) = readdlm(joinpath(OUT, name * ".tsv"), '\t', Float64)
readstrings(name) = readlines(joinpath(OUT,name * ".txt"))

# Negative ELBO contribution with eta ~ N(mu,variance), shape held as a fitted
# GLOBAL coordinate and z_i ~ N(0,1). This does not call the package VA objective.
function negative_unit(x, y)
    p = length(y)
    mean_z, log_sd_z = x[end-1], x[end]
    variance_z = exp(2log_sd_z)
    result = (mean_z^2 + variance_z - 1) / 2 - log_sd_z
    for j in 1:p
        beta, loading, log_shape = x[j], x[p+j], x[2p+j]
        shape = exp(log_shape)
        mu = beta + loading * mean_z
        variance = loading^2 * variance_z
        result -= shape * log_shape - GL.loggamma(shape) + (shape - 1) * log(y[j]) -
                  shape * mu - shape * y[j] * exp(-mu + variance/2)
    end
    return result
end

@assert realpath(pkgdir(GLLVModels)) == realpath(pwd())
@assert BLAS.get_num_threads() == 1
@testset "Complete rank-one Gamma VA-Wald at the pinned fitted state" begin
    parameters = readdlm(joinpath(OUT,"parameters.tsv"), '\t', Any)
    pick(name) = Float64.(parameters[parameters[:,1] .== name,2])
    Y = readfloat("response")
    p,n = size(Y)
    @test (p,n) == (5,140)
    beta, loading, log_shape = pick("beta"), pick("theta_rr"), pick("log_phi_gamma")
    mean_z, log_sd_z = pick("m"), pick("log_L_diag")
    theta = vcat(beta,loading,log_shape)
    @test length(theta) == 15 && length(mean_z) == length(log_sd_z) == n
    @test readstrings("global-parameter-order") == repeat(["beta","theta_rr","log_phi_gamma"]; inner=p)
    labels = readstrings("beta-labels")
    @test length(unique(labels)) == p
    @test readstrings("selected90-labels") == [labels[3],labels[1],labels[3] * ".1"]
    k = length(theta)
    fixed = 1:k
    posterior = (k+1):(k+2)
    info = zeros(k,k)
    negative_elbo = 0.0
    for i in 1:n
        y = view(Y,:,i)
        state = vcat(theta, mean_z[i], log_sd_z[i])
        negative_elbo += negative_unit(state,y)
        H = ForwardDiff.hessian(x -> negative_unit(x,y), state)
        B = H[posterior,fixed]
        local_factor = cholesky(Symmetric(H[posterior,posterior]))
        info .+= H[fixed,fixed] - B' * (local_factor \ B)
    end
    @test negative_elbo ≈ only(readfloat("objective")) atol=1e-8 rtol=0
    full = inv(cholesky(Symmetric(info)))
    @test full ≈ readfloat("global-covariance") atol=2e-7 rtol=0
    covariance = full[1:p,1:p]
    @test covariance ≈ readfloat("vcov") atol=2e-7 rtol=0
    # Holding dispersion fixed changes the Hessian inversion problem. Compare it
    # independently without assuming a calibrated coverage level for either result.
    fixed_dispersion = inv(cholesky(Symmetric(info[1:2p,1:2p])))[1:p,1:p]
    @test minimum(diag(covariance - fixed_dispersion)) >= -1e-12
    z95 = 1.959963984540054
    z90 = 1.6448536269514722
    se = sqrt.(diag(covariance))
    ci(z) = hcat(beta - z * se, beta + z * se)
    @test ci(z95) ≈ readfloat("interval95") atol=2e-6 rtol=0
    @test ci(z90) ≈ readfloat("interval90") atol=2e-6 rtol=0
    @test ci(z90)[[3,1,3],:] ≈ readfloat("selected90") atol=2e-6 rtol=0
    println("Fixed-state negative ELBO gap: ", abs(negative_elbo - only(readfloat("objective"))))
    println("Full covariance max gap: ", maximum(abs,full-readfloat("global-covariance")))
    println("Largest beta variance change from profiling shapes: ", maximum(diag(covariance - fixed_dispersion)))
end
