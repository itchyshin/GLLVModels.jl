using GLLVModels, LinearAlgebra, Test, TOML

@testset "Exact kernel pair preserves the observed covariance" begin
    path = joinpath(@__DIR__,"..","fixtures","parity_miss_meta_V","exact_pair_fixture.toml")
    c = first(TOML.parsefile(path)["case"])
    n, units = c["n"], c["n_unit"]
    ui, ti = Int.(c["unit_id"]), Int.(c["trait_id"])
    long = (unit=ui, response=string.(ti), value=Float64.(c["y"]))
    K1 = reshape(Float64.(c["K_phy"]),units,units)
    K2 = reshape(Float64.(c["K_tip"]),units,units)
    V = reshape(Float64.(c["V"]),n,n)
    formula = :(value ~ 0 + response +
        kernel_latent(unit,K=K1,name="first",unique=true) +
        kernel_latent(unit,K=K2,name="second",unique=true) + meta_V(V))
    controls = (; known_sigma_eps=0, kernel_env=(;K1,K2))
    fit = gllvm(formula,long; controls..., known_V=V)
    one = Matrix(extract_Sigma(fit;level=:first).Sigma)
    two = Matrix(extract_Sigma(fit;level=:second).Sigma)
    C = cholesky(Symmetric(K1[ui,ui] .* one[ti,ti] + K2[ui,ui] .* two[ti,ti] + V))
    residual = long.value - fitted(fit)
    nll = 0.5 * (n*log(2pi) + logdet(C) + dot(residual,C\residual))
    @test loglikelihood(fit) ≈ -nll atol=1e-10 rtol=0
    @test fit.optimizer_converged
    @test fit.convergence_status === :boundary
    @test GLLVModels.modelframe(fit).unit == long.unit
    @test GLLVModels.modelframe(fit).response == long.response
    @test GLLVModels.dof_residual(fit) == n - 15
    @testset "Different ranks and input-row weights" begin
        mixed = :(value ~ 0 + response +
            kernel_latent(unit,K=K1,d=2,name="first",unique=true) +
            kernel_latent(unit,K=K2,d=1,name="second",unique=true) + meta_V(V))
        weighted = gllvm(mixed, long; controls..., known_V=V, weights=ones(n))
        @test weighted.ranks == (2, 1)
        @test GLLVModels.dof_residual(weighted) == n - 17
        @test loglikelihood(weighted) > loglikelihood(fit)
        @test_throws ArgumentError gllvm(mixed, long; controls..., known_V=V,
            weights=[0; ones(n-1)])
    end
    @testset "Retained predictions use all input rows" begin
        values = Vector{Union{Missing,Float64}}(long.value)
        values[4] = missing
        masked = merge(long, (; value=values))
        include_responses = miss_control(response="include")
        retained = gllvm(formula, masked; controls..., known_V=V,
            missing=include_responses)
        @test nobs(retained) == n-1
        @test size(GLLVModels.modelmatrix(retained), 1) == n-1
        @test length(GLLVModels.modelframe(retained).value) == n-1
        prediction = predict(retained; format=:table)
        @test prediction.unit == long.unit
        @test prediction.response == long.response
        @test isfinite(prediction.est[4])
    end
    @test_throws ArgumentError gllvm(formula,long; controls..., known_V=V[1:2,1:2])
    @test_throws ArgumentError gllvm(formula,long; controls..., known_V=-V)
end


@testset "Snapping a tiny variance preserves the exact likelihood" begin
    feasible(x) = (x[1] + 1)^2
    singular_at_zero(x) = x[1] > 0 ? log(x[1]) : 1e20
    start = [1e-10]
    @test GLLVModels._exact_pair_at_bound(feasible, start, 1:1) == ([0.0], 1.0)
    @test GLLVModels._exact_pair_at_bound(singular_at_zero, start, 1:1) ==
        (start, singular_at_zero(start))
end


@testset "Singular exact kernel pair refuses an invalid fit" begin
    rows = (unit=repeat(1:3; outer=3), response=repeat(["a", "b", "c"]; inner=3),
        value=collect(1.0:9.0))
    K1 = Matrix(Diagonal([1.0, 0.0, 1.0]))
    K2 = Matrix(Diagonal([2.0, 0.0, 1.0]))
    formula = :(value ~ 0 + response +
        kernel_latent(unit,K=K1,d=2,name="first",unique=true) +
        kernel_latent(unit,K=K2,d=1,name="second",unique=true))
    @test_throws "No finite marginal fit" gllvm(formula, rows;
        known_sigma_eps=0, kernel_env=(;K1,K2))
end
