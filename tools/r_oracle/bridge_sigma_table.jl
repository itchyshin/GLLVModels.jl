using DelimitedFiles, GLLVModels, LinearAlgebra, Test
const GL = GLLVModels
if first(ARGS) == "--twolevel"
    out = ARGS[2]
    @testset "Paired two-level Gaussian point estimates" begin
        raw = readdlm(joinpath(out, "next-twolevel-data.tsv"), '\t', Float64)
        unit = Int.(raw[:,1])
        y = permutedims(raw[:,2:4])
        fit = fit_twolevel_gaussian(y, unit; K_B = 1, K_W = 1)
        fixture(name) = readdlm(joinpath(out, "next-twolevel-$name.tsv"), '\t', Float64)
        @test fit.converged
        @test fit.loglik ≈ fixture("fit")[1] atol=1e-7 rtol=0
        @test maximum(abs, extract_Sigma(fit; level=:unit).Sigma - fixture("between")) < 1e-5
        @test maximum(abs, extract_Sigma(fit; level=:unit_obs).Sigma - fixture("within")) < 1e-5
        @test maximum(abs, extract_ICC_site(fit) - vec(fixture("icc"))) < 1e-5
        @test maximum(abs, extract_repeatability(fit) - vec(fixture("repeatability"))) < 1e-5
    end
    exit()
end

out, runtime = ARGS

function compare_rows(rows, file, tol)
    want, header = readdlm(file, '\t', Any; header = true)
    @test propertynames(first(rows)) == Tuple(Symbol.(vec(header)))
    @test length(rows) == size(want, 1)
    for (j, key) in enumerate(propertynames(first(rows)))
        actual = getproperty.(rows, key)
        expected = want[:, j]
        if key in (:estimate, :truth, :error, :abs_error, :lower, :upper)
            @test ismissing.(actual) == (expected .== "NA")
            valid = .!ismissing.(actual)
            @test all(isapprox.(actual[valid], Float64.(expected[valid]); atol = tol, rtol = 0))
        elseif key === :diagonal
            @test actual == (expected .== "TRUE")
        else
            @test actual == expected
        end
    end
end

@testset "Matched point covariance reports" begin
    for file in readdir(joinpath(out, "pin"))
        @test read(joinpath(out, "pin", file)) == read(joinpath(out, "candidate", file))
    end
    for tag in ("gaussian", "gaussian-unique", "beta")
        if tag == "beta"
            raw = readdlm(joinpath(runtime, "response-kernel-coefficients", "bridge-beta",
                                  "pin", "beta-masked-input.tsv"), '\t', Any)
            y = permutedims(map(x -> x == "NA" ? missing : Float64(x), raw[:, 2:end]))
            data = (; unit = String.(raw[:,1]), r1 = y[1,:], r2 = y[2,:], r3 = y[3,:], r4 = y[4,:])
            fit = gllvm(:(responses(r1,r2,r3,r4) ~ 1 + latent(1 | unit,d=1,unique=false)),
                        data; unit=:unit, family=GL.Beta(), missing=miss_control(response="include"))
            labels = ["r1","r2","r3","r4"]
            opts = (; y, response_names = labels)
            @test fit.converged
            @test extract_Sigma(fit; opts..., level=:unit_obs) === nothing
            @test extract_Sigma(fit; opts...).Sigma == extract_residual_cov(fit; opts...,format=:r_matrix)
            @test extract_Sigma(fit; link_residual=:none).Sigma == fit.Λ * fit.Λ'
            atol = 1e-10
        else
            separate = tag == "gaussian-unique"
            raw, header = readdlm(joinpath(runtime, separate ? "matched-vp.csv" : "matched-gaussian.csv"),
                                  ',', Float64; header = true)
            data = NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(eachcol(raw)))
            formula = separate ?
                :(responses(a,b,c,d) ~ 1 + latent(1 | id,d=1,unique=true)) :
                :(responses(a,b,c) ~ 1 + latent(1 | id,d=1,unique=false))
            fit = gllvm(formula,data; unit=:id)
            labels = fit.traits
            opts = (;)
            @test fit.fit.converged
            atol = separate ? 1e-5 : 1e-4
        end
        ref(name) = joinpath(out,"pin","$tag-$name.tsv")
        for entries in (:unique,:all,:upper,:lower,:offdiag,:diag)
            rows = @test_logs extract_Sigma_table(fit; opts..., entries)
            compare_rows(rows,ref("total-$entries"),atol)
        end
        for part in (:shared,:unique)
            compare_rows(extract_Sigma_table(fit; opts...,part,entries=:lower),ref(String(part)),atol)
        end
        for rule in (:auto,:none)
            rows = extract_Sigma_table(fit; opts...,level=["unit_obs","unit","unit"],
                                       measure="correlation",link_residual=rule)
            compare_rows(rows,ref("correlation-$rule"),atol)
            @test isequal(rows,extract_Sigma_table(fit; opts...,level=:all,measure=:correlation,link_residual=rule))
        end
        @test_throws ArgumentError extract_Sigma_table(fit; opts...,level=:unit_obs)
        @test_throws ArgumentError extract_Sigma_table(fit; opts...,part=:shared,measure=:correlation)
        n = length(labels)
        truth = [i == j ? i + 1.0 : 0.2/(abs(i-j)+1) for i in 1:n, j in 1:n]
        truth = reverse(reverse(truth; dims=1); dims=2)
        names = reverse(labels)
        compare_rows(compare_Sigma_table(fit,truth; opts...,truth_names=names),ref("compare-cov"),atol)
        named = GL._GaussianNamedMatrix(truth,names,Tuple(names))
        compare_rows(compare_Sigma_table(fit,named; opts...,measure=:correlation,entries=:offdiag),
                     ref("compare-cor"),atol)
        rows = extract_Sigma_table(fit; opts...)
        partial = copy(truth)
        partial[1,2] = partial[2,1] = NaN
        compare_rows(compare_Sigma_table(rows,partial; truth_names=names),ref("compare-missing"),atol)
        @test_throws ArgumentError compare_Sigma_table(rows,truth[:,1:end-1])
        @test_throws ArgumentError compare_Sigma_table(rows,truth; truth_names=fill("bad",n))
        @test_throws ArgumentError compare_Sigma_table(empty(rows),truth)
    end
end
