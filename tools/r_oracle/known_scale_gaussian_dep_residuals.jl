using DelimitedFiles, GLLVModels, LinearAlgebra, Random, Statistics, Test

length(ARGS) == 2 || error("Usage: known_scale_gaussian_dep_residuals.jl INPUT ORACLE_DIR")
input, oracle = ARGS
raw, _ = readdlm(input, ',', Float64; header=true)
wide = (unit=Int.(raw[:,1]), a=raw[:,2], b=raw[:,3], c=raw[:,4], d=raw[:,5])
n = length(wide.unit)
long = map(reverse, (unit=repeat(wide.unit,4), response=repeat(["a","b","c","d"];inner=n),
                     value=vcat(wide.a,wide.b,wide.c,wide.d)))

function compare(rows, key)
    cells, header = readdlm(joinpath(oracle,"$key.tsv"), '\t', Any; header=true)
    @test keys(rows) == Tuple(Symbol.(vec(header)))
    @test length(rows.residual) == size(cells,1)
    for (index,name) in enumerate(keys(rows))
        actual = rows[name]
        expected = cells[:,index]
        if name in (:observed,:cdf_lower,:cdf_upper,:u,:residual)
            @test all(abs.(actual - Float64.(expected)) .< 5e-7)
        elseif name === :seed
            missing_seed = expected .== "NA"
            @test ismissing.(actual) == missing_seed
            @test actual[.!missing_seed] == expected[.!missing_seed]
        else
            @test actual == expected
        end
    end
end

@testset "Known-SD Gaussian dep exact residual report" begin
    wf = gllvm(:(responses(a,b,c,d) ~ 1 + dep(1 | unit)),wide;known_sigma_eps=.30)
    lf = gllvm(:(value ~ 0 + response + dep(0 + response | unit)),long;known_sigma_eps=.30)
    for (label,fit) in (("wide",wf),("long",lf))
        Random.seed!(17)
        expected_random = rand(UInt)
        Random.seed!(17)
        rep = residuals(fit)
        rows = diagnostic_table(rep)
        compare(rows,"$label-normal")
        compare(diagnostic_table(residuals(fit;scale="uniform")),"$label-uniform")
        selected = residuals(fit; response=["unknown","b"],seed=103.5,condition_on_RE=false)
        compare(diagnostic_table(selected),"$label-selected")
        @test rand(UInt)==expected_random
        @test diagnostic_table(rep;table=:row_status)==(;status=["ok"],n=[256])
        @test all(rows.cdf_lower .== rows.cdf_upper)
        @test diagnostic_table(residuals(fit;trait="b")).residual == rows.residual[rows.trait .== "b"]
        @test rows.residual ≈ (rows.observed - fitted(fit;format=:r_vector)) ./ .30 atol=1e-12 rtol=0
        @test_throws ArgumentError diagnostic_table(rep;table=:fit_health_status)
        @test isequal(diagnostic_table(residuals(fit;type="r",scale="u",condition_on_RE="ignored")),
                       diagnostic_table(residuals(fit;scale=:uniform)))
        @test_throws ArgumentError residuals(fit;trait=missing)
        @test_throws ArgumentError residuals(fit;response="unknown")
        @test_throws ArgumentError residuals(fit;response="a",trait="a")
        @test_throws ArgumentError residuals(fit;type=:invalid)
        @test_throws ArgumentError residuals(fit;scale=:invalid)
        @test_throws ArgumentError residuals(fit;seed=Inf)
    end

    tails = (unit=1:128,a=vcat(50.0,zeros(127)),b=vcat(0.0,-50.0,zeros(126)))
    fit = gllvm(:(responses(a,b) ~ 1 + dep(1 | unit)),tails;known_sigma_eps=5)
    full = diagnostic_table(residuals(fit))
    selected = findall(==(50),abs.(full.observed))
    compare(map(col -> col[selected],full),"clipped")
    @test full.cdf_lower[selected[1]] == 1
    @test full.cdf_lower[selected[2]] < eps()
    @test full.u[selected] == [1-eps(),eps()]
    @test all(isfinite,full.residual[selected])

    x = [-1.0,-1.0,1.0,1.0]
    z = [-1.0,1.0,-1.0,1.0]
    y = x .+ 2.0^-30 .* z
    sd = 2.0^-60
    near = (unit=1:4,a=x,b=y)
    fit = gllvm(:(responses(a,b) ~ 1 + dep(1 | unit)),near;known_sigma_eps=sd)
    reference = setprecision(256) do
        centered = permutedims(BigFloat.(hcat(x,y)))
        centered .-= mean(centered; dims=2)
        covariance = centered * centered' / length(x)
        Float64.(vec(BigFloat(sd) * (covariance \ centered)))
    end
    @test maximum(abs, reference) > 1e-12
    @test diagnostic_table(residuals(fit)).residual ≈ reference atol=2e-15 rtol=0
end
