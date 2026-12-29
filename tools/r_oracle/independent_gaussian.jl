using DelimitedFiles, GLLVModels, LinearAlgebra, Statistics, Test

length(ARGS) == 2 || error("Usage: independent_gaussian.jl INPUT.csv ORACLE_DIR")
input, output = ARGS
raw, _ = readdlm(input, ',', Float64; header=true)
data = (id=Int.(raw[:,1]), a=raw[:,2], b=raw[:,3], c=raw[:,4], d=raw[:,5])
n = length(data.id)
long = map(reverse, (id=repeat(data.id,4), response=repeat(["a","b","c","d"]; inner=n),
                     value=vcat(data.a,data.b,data.c,data.d)))
expected(key) = readdlm(joinpath(output, "$key.tsv"), '\t', Float64)
function check_independent(fit, key)
    result = loglikelihood(fit; format=:report)
    ll, parameters, count, residual, eps = vec(expected("$key-fit"))
    @test fit.fit.converged
    @test size(fit.fit.Λ) == (4,0)
    @test fit.fit.fixed_residual_sd ≈ eps atol=1e-14 rtol=0
    @test result.loglikelihood ≈ ll atol=1e-8 rtol=0
    @test result.df == dof(fit) == parameters
    @test result.nobs == nobs(fit) == count
    @test dof_residual(fit) == residual
    @test fit.units == data.id
    @test fit.traits == ["a","b","c","d"]
    @test coef(fit) ≈ vec(expected("$key-coef")) atol=1e-6 rtol=0
    @test coef(fit) ≈ [mean(getproperty(data, name)) for name in (:a,:b,:c,:d)] atol=1e-14 rtol=0
    vp = GLLVModels.VP(fit)
    @test vp.colnames == ("diag_B","residual")
    @test vp.rownames == fit.traits
    ref_vp, _ = readdlm(joinpath(output,"$key-vp.tsv"), '\t', Float64; header=true)
    total = extract_Sigma(fit; part=:total)
    unique = extract_Sigma(fit; part=:unique)
    shared = extract_Sigma(fit; part=:shared)
    @test Matrix(total.Sigma) == Diagonal(unique.s)
    @test all(iszero, shared.Sigma)
    @test total.R == Matrix{Float64}(I,4,4)
    oracle_sigma = expected("$key-sigma")
    oracle_sd = expected("$key-sd")
    sd = getREsd(fit; block="diag_unit")
    @info "Independent fit gaps" key likelihood=abs(ll-loglikelihood(fit)) covariance=maximum(abs,Matrix(total.Sigma)-oracle_sigma) uncertainty=maximum(abs,sd-oracle_sd)
    @test maximum(abs, Matrix(vp) - ref_vp) < 1e-9
    @test maximum(abs, Matrix(total.Sigma)-oracle_sigma) < 2e-6
    for index in eachindex(oracle_sd)
        @test abs(sd[index] - oracle_sd[index]) < 1e-7
    end
    correlations = extract_correlations(fit; format=:r_table)
    ref, _ = readdlm(joinpath(output,"$key-cor.tsv"), '\t', String; header=true)
    @test length(correlations) == size(ref,1)
    for (index, row) in enumerate(correlations)
        @test (row.tier, row.trait_i, row.trait_j) == Tuple(ref[index,1:3])
        @test iszero(row.correlation)
        @test ismissing(row.lower) && ismissing(row.upper)
        @test row.method == row.interval_status == "none"
    end
    return sd
end
@testset "Independent Gaussian formulas and reports" begin
    for common in (false,true)
        tag = common ? "common" : "separate"
        wide_formula = :(responses(a,b,c,d) ~ 1 + indep(1 | id, common=$common))
        long_formula = :(value ~ 0 + response + indep(0 + response | id, common=$common))
        wf = gllvm(wide_formula,data; unit=:id)
        lf = gllvm(long_formula,long; response="response",unit="id")
        @test check_independent(wf,"$tag-wide") == check_independent(lf,"$tag-long")
    end
    legacy = gllvm(:(traits(a,b,c,d) ~ 1 + indep(1 | id)),data; unit=:id)
    @test dof(legacy) == 8
    implicit = gllvm(:(responses(a,b,c,d) ~ indep(1 | id)), data; unit=:id)
    @test loglikelihood(implicit) == loglikelihood(legacy)
    @test_throws ArgumentError gllvm(:(responses(a) ~ 1 + indep(1 | id)), data)
    old_long = merge(long,(trait=long.response,))
    @test loglikelihood(gllvm(:(value ~ 0+trait+indep(0+trait | id)),old_long; trait=:trait)) ==
          loglikelihood(legacy)
    reordered = gllvm(:(responses(d,b,a,c) ~ 1 + indep(1 | id)), map(reverse, data))
    @test reordered.traits == ["d","b","a","c"]
    @test reordered.units == reverse(data.id)
    @test coef(reordered) ≈ coef(legacy)[[4,2,1,3]] atol=1e-14 rtol=0
    @test loglikelihood(reordered) ≈ loglikelihood(legacy) atol=1e-12 rtol=0
    @test_throws ArgumentError gllvm(:(responses(a,b,c,d) ~ 1 + indep(1 | id)),data; unit=:unknown)
    @test_throws ArgumentError gllvm(:(responses(a,b,c,d) ~ 1 + indep(1 | id,common=1)),data)
    @test_throws ArgumentError gllvm(:(responses(a,b,c,d) ~ 1 + latent(1 | id,d=0)),data; unit=:id)
    @test_throws ArgumentError GLLVModels.fit_gaussian_pervar_gllvm(legacy.responses; K=0)
    @test_throws ArgumentError gllvm(:(responses(a,b,c,d) ~ 1 + indep(1 | id)),data; weights=ones(n))
    duplicated = map(col -> vcat(col,col[1]),long)
    @test_throws ArgumentError gllvm(:(value ~ 0+response+indep(0+response | id)),duplicated)
    missing_cell = map(col -> col[2:end], long)
    @test_throws ArgumentError gllvm(:(value ~ 0+response+indep(0+response | id)),missing_cell)

    large = (id=data.id, a=1e80 .* data.a, b=1e80 .* data.b)
    large_fit = gllvm(:(responses(a,b) ~ 1 + indep(1 | id)), large)
    large_covariance = extract_Sigma(large_fit; part=:total)
    @test isfinite(loglikelihood(large_fit))
    @test all(v -> isfinite(v) && v > 1e150, diag(large_covariance.Sigma))
    @test large_covariance.R == Matrix{Float64}(I,2,2)

    boundary = merge(data,(d=ones(n),))
    fit = gllvm(:(responses(a,b,c,d) ~ 1 + indep(1 | id)), boundary)
    ref = vec(expected("boundary"))
    @test loglikelihood(fit) ≈ ref[1] atol=5e-5 rtol=0
    @test 0 < ref[end] < 1e-12
    @test iszero(fit.fit.ψ²[end])
    unavailable = @test_logs (:warn, r"zero boundary") getREsd(fit)
    @test size(unavailable) == (4,n) && all(isnan,unavailable)
    @test all(isnan, extract_Sigma(fit; part=:total).R[1:3,4])
    julia_cor = extract_correlations(fit; format=:r_table)
    r_cor, _ = readdlm(joinpath(output,"boundary-cor.tsv"), '\t', String; header=true)
    @test length(julia_cor) == size(r_cor,1) == 6
    for (index, row) in enumerate(julia_cor)
        @test (row.tier, row.trait_i, row.trait_j) == Tuple(r_cor[index,1:3])
        @test parse(Float64, r_cor[index,4]) == 0
        if row.trait_j == "d"
            @test ismissing(row.correlation)
        else
            @test iszero(row.correlation)
        end
    end
end
