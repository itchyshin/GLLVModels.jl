using DelimitedFiles, Distributions, GLLVModels, LinearAlgebra, Statistics, Test

length(ARGS) == 3 || error("Usage: known_scale_gaussian_dep_profile.jl INPUT PIN_DIR NAMING_DIR")
input, pin, candidate = ARGS
raw, _ = readdlm(input, ',', Float64; header=true)
wide = (unit=Int.(raw[:,1]), a=raw[:,2], b=raw[:,3], c=raw[:,4], d=raw[:,5])
n = length(wide.unit)
long = map(reverse, (unit=repeat(wide.unit,4), response=repeat(["a","b","c","d"]; inner=n),
                     value=vcat(wide.a,wide.b,wide.c,wide.d)))
wf = :(responses(a,b,c,d) ~ 1 + dep(1 | unit))
lf = :(value ~ 0 + response + dep(0 + response | unit))

function read_registry(root, key)
    rows, labels = readdlm(joinpath(root,"$key.tsv"), '\t', Any; header=true)
    return NamedTuple{Tuple(Symbol.(vec(labels)))}(Tuple(eachcol(rows)))
end

function check_registry(table, reference)
    @test keys(table) == keys(reference)
    fixed = table.target_class .== "fixed_effect"
    for col in keys(table)
        if col === :estimate || col === :link_estimate
            @test table[col][fixed] ≈ Float64.(reference[col][fixed]) atol=3e-7 rtol=0
        elseif col === :profile_ready
            @test table[col] == (reference[col] .== "TRUE")
        else
            @test table[col] == reference[col]
        end
    end
    @test table.estimate == table.link_estimate
    if any(.!fixed)
        # Compare orientation-invariant covariance for packed loading values.
        function covariance(values)
            L = zeros(4,4)
            L[diagind(L)] .= values[1:4]
            k = 4
            for j in 1:4, i in j+1:4
                k += 1
                L[i,j] = values[k]
            end
            return L * L'
        end
        @test covariance(table.estimate[.!fixed]) ≈ covariance(reference.estimate[.!fixed]) atol=2e-7 rtol=0
    end
end

@testset "Known-SD Gaussian profile readiness and intervals" begin
    level = .9
    requested = ["b_fix[4]","b_fix[2]","b_fix[2]"]
    cutoff = quantile(Chisq(1),level)
    sample = hcat(wide.a,wide.b,wide.c,wide.d)
    centered = sample .- mean(sample;dims=1)
    scatter = centered' * centered / n
    for layout in ("wide","long"), scenario in ("interior","floor","skipped")
        sd = scenario == "floor" ? .65 : .30
        fit = layout == "wide" ? gllvm(wf,wide;known_sigma_eps=sd) :
              gllvm(lf,long;known_sigma_eps=sd)
        key = "$layout-$scenario"
        check_registry(profile_targets(fit),read_registry(pin,"$key-targets"))
        ready = profile_targets(fit;ready_only=true)
        check_registry(ready,read_registry(candidate,"$key-ready"))
        @test all(ready.profile_ready)
        profile = confint(fit;parm=requested,level,format=:matrix)
        @test profile.rownames == ["b_fix[2]","b_fix[4]"]
        @test profile.colnames == ("5.0 %","95.0 %")
        reference = readdlm(joinpath(pin,"$key-profile.tsv"),Float64)
        println(key," profile endpoint gap ",maximum(abs,Matrix(profile)-reference))
        @test Matrix(profile) ≈ reference atol=2e-4 rtol=0
        wald = confint(fit,requested;method="wald",level,format=:matrix)
        wald_scenario = scenario == "skipped" ? "interior" : scenario
        waldref = readdlm(joinpath(pin,"$layout-$wald_scenario-wald.tsv"),Float64)
        @test Matrix(wald) ≈ waldref atol=4e-7 rtol=0
        @test maximum(abs,Matrix(wald)-Matrix(profile)) > 0.001
        if scenario=="floor"
            for (row,target) in enumerate((2,4))
                exact = vec(readdlm(joinpath(pin,"floor-exact-$target.tsv"),Float64))
                @test profile[row,:] ≈ exact atol=5e-9 rtol=0
            end
        else
            for (row,target) in enumerate((2,4))
                radius = sqrt(scatter[target,target]*expm1(cutoff/n))
                @test profile[row,:] ≈ mean(sample[:,target]) .+ [-radius,radius] atol=5e-13 rtol=0
            end
        end
        native = confint(fit;method=:wald,level)
        exact_numeric = confint(fit,[4,2,2];method=:wald,level,format=:matrix)
        @test exact_numeric.rownames == native.term[[4,2,2]]
        numeric = readdlm(joinpath(candidate,"$layout-$wald_scenario-numeric.tsv"),Any)
        @test exact_numeric.rownames == string.(numeric[:,1])
        @test Matrix(exact_numeric) ≈ Float64.(numeric[:,2:3]) atol=4e-7 rtol=0
        @test isempty(confint(fit;parm=Int[],format=:matrix))
        @test_throws ArgumentError confint(fit;parm="Lambda_B_packed[1]")
        @test_throws ArgumentError confint(fit;parm="b_fix[5]")
        @test_throws ArgumentError confint(fit;parm="b_fix[1]",method=:bootstrap)
        @test_throws ArgumentError confint(fit;parm="b_fix[1]",level=1)
    end

    for target in (2,4)
        points = readdlm(joinpath(pin,"floor-moved-$target.tsv"),Float64)
        floor = .65^2
        spectrum = eigvals(Symmetric(scatter))
        clamped = max.(spectrum,floor)
        baseline = sum(log.(clamped) .+ spectrum ./ clamped)
        for (delta,expected) in eachrow(points)
            value = GLLVModels._known_scale_dep_profile_deviance(centered' / sqrt(n),floor,target,delta)
            @test n*(value-baseline) ≈ expected atol=4e-9 rtol=0
        end
    end
end
