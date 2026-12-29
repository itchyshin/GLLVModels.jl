using DelimitedFiles, GLLVModels, LinearAlgebra, Test

length(ARGS) == 3 || error("Usage: known_scale_gaussian_dep_health.jl INPUT PIN_DIR CANDIDATE_DIR")
input, pin, candidate = ARGS
raw, _ = readdlm(input, ',', Float64; header=true)
wide = (unit=Int.(raw[:,1]), a=raw[:,2], b=raw[:,3], c=raw[:,4], d=raw[:,5])
n = length(wide.unit)
long = map(reverse, (unit=repeat(wide.unit,4), response=repeat(["a","b","c","d"]; inner=n),
                     value=vcat(wide.a,wide.b,wide.c,wide.d)))
wide_formula = :(responses(a,b,c,d) ~ 1 + dep(1 | unit))
long_formula = :(value ~ 0 + response + dep(0 + response | unit))

function read_health(root, key)
    rows, labels = readdlm(joinpath(root,"$key.tsv"), '\t', Any; header=true)
    return NamedTuple{Tuple(Symbol.(vec(labels)))}(Tuple(eachcol(rows)))
end

function check_health(actual, reference, scenario)
    @test keys(actual) == keys(reference)
    @test actual.component == reference.component
    positions = Dict(key=>i for (i,key) in pairs(actual.component))
    for key in ("optimizer_convergence","restart_history","selected_restart","sdreport")
        i = positions[key]
        @test actual.status[i] == "INFO"
        @test ismissing(actual.value[i])
    end
    for key in ("convergence_status","boundary_flags","rotation_convention_unit")
        i = positions[key]
        @test actual.status[i] == reference.status[i]
        @test actual.value[i] == reference.value[i]
    end
    for key in ("max_gradient","weak_axis_unit","cross_loading_structure_unit","boundary_sigma_eps")
        i = positions[key]
        @test actual.status[i] == reference.status[i]
    end
    @test parse(Float64,actual.value[positions["max_gradient"]]) < 5e-10
    for key in ("cross_loading_structure_unit","boundary_sigma_eps")
        i = positions[key]
        expected = reference.value[i] isa Real ? reference.value[i] : parse(Float64,reference.value[i])
        @test parse(Float64,actual.value[i]) ≈ expected atol=0.001 rtol=0
    end
    axis = positions["weak_axis_unit"]
    parse_share(value) = parse.(Float64,split(last(split(value,"shares=")),','))
    @test parse_share(actual.value[axis]) ≈ parse_share(reference.value[axis]) atol=0.001 rtol=0
    for key in ("pd_hessian","hessian_rank")
        i = positions[key]
        if scenario == "interior"
            @test actual.status[i] == reference.status[i] == "PASS"
            @test actual.value[i] == string(reference.value[i])
        else
            @test actual.status[i] == "WARN"
            @test ismissing(actual.value[i])
        end
    end
    i = positions["max_fixed_se"]
    @test actual.status[i] == reference.status[i]
    if scenario == "skipped"
        @test ismissing(actual.value[i])
    else
        @test parse(Float64,actual.value[i]) ≈ parse(Float64,string(reference.value[i])) atol=1e-4 rtol=0
    end
end

@testset "Known-SD Gaussian health and fixed covariance" begin
    old_long = (unit=long.unit, trait=long.response, value=long.value)
    legacy = gllvm(:(value ~ 0 + trait + dep(0 + trait | unit)),old_long; trait=:trait,known_sigma_eps=.3)
    @test vcov(legacy).rownames == vec(readdlm(joinpath(pin,"long-interior-labels.tsv"),String))
    for layout in ("wide","long"), scenario in ("interior","floor","skipped")
        sd = scenario == "floor" ? .65 : .30
        fit = layout == "wide" ? gllvm(wide_formula,wide;known_sigma_eps=sd) :
              gllvm(long_formula,long;known_sigma_eps=sd)
        report = check_gllvmTMB(fit; se=scenario!="skipped")
        strict = check_gllvmTMB(fit; format=:table,se=scenario!="skipped",
                               gradient_thresh=0,se_thresh=.12,weak_axis_thresh=.07,
                               cross_loading_thresh=.7,sigma_eps_thresh=.7)
        key = "$layout-$scenario"
        cv = vcov(fit)
        se = standard_errors(fit)
        covref = readdlm(joinpath(pin,"$key-vcov.tsv"),Float64)
        corrref = readdlm(joinpath(pin,"$key-corr.tsv"),Float64)
        println(key," fixed covariance maximum gap ", maximum(abs,Matrix(cv)-covref))
        @test Matrix(cv) ≈ covref atol=8e-8 rtol=0
        @test Matrix(vcov(fit;parm=:fixed,corr=true)) ≈ corrref atol=5e-6 rtol=0
        labels = vec(readdlm(joinpath(candidate,"$key-labels.tsv"),String))
        @test cv.rownames == labels
        @test cv.colnames == Tuple(labels)
        @test cv[labels[2],labels[1]] == cv[2,1]
        @test se.term == labels
        @test se.estimate ≈ vec(readdlm(joinpath(pin,"$key-means.tsv"),Float64)) atol=4e-7 rtol=0
        @test se.se ≈ sqrt.(diag(cv)) atol=5e-16 rtol=0
        @test se.pd_hessian
        if scenario != "skipped"
            @test isequal(diagnostic_table(residuals(fit);table=:check_gllvmTMB),report)
            @test isequal(diagnostic_table(predictive_check(fit);table=:check_gllvmTMB),report)
        end
        check_health(report,read_health(pin,"$key-health"),scenario)
        check_health(strict,read_health(candidate,"$key-strict"),scenario)
    end
    @test_throws ArgumentError check_gllvmTMB(legacy;format=:unknown)
    @test_throws ArgumentError check_gllvmTMB(legacy;gradient_thresh=Inf)
    @test_throws ArgumentError vcov(legacy;parm=:loadings)
end
