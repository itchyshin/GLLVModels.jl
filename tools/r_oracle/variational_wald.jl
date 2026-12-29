using GLLVModels, DelimitedFiles, LinearAlgebra, Test

const GL = GLLVModels
const OUT = only(ARGS)
readcsv(tag, key) = readdlm(joinpath(OUT, "va-wald-$tag-$key.csv"), ',', Any; header = true)
function fit_case(tag, marker, rank; link = nothing, tier = :gh)
    raw, header = readcsv(tag, "data")
    keys = Tuple(Symbol.(vec(header)))
    columns = ([v == "missing" ? missing : Float64(v) for v in raw[:, j]] for j in 2:size(raw,2))
    data = NamedTuple{keys}((String.(raw[:, 1]), columns...))
    terms = if marker isa GL.Binomial
        p = (size(raw, 2) - 1) ÷ 2
        ["r$j=cbind(s$j,f$j)" for j in 1:p]
    else
        string.(keys[2:end])
    end
    formula = Meta.parse("responses($(join(terms, ','))) ~ 1 + latent(1 | unit, d = $rank, unique = false)")
    options = marker isa GL.Binomial ? (; link, va_eval_method = tier) : (;)
    fit = gllvm(formula, data; unit = :unit, family = marker, integration = :va,
                missing = miss_control(response = "include"), options...)
    return fit, data
end

function checks(tag, marker, rank; options...)
    fit, source = fit_case(tag, marker, rank; options...)
    Rcov, covheader = readcsv(tag, "covariance")
    R90, ciheader = readcsv(tag, "interval90")
    R95, header95 = readcsv(tag, "interval95")
    covariance = vcov(fit)
    ci = confint(fit; level = .9)
    ci95 = confint(fit)
    labels = String.(Rcov[:, 1])
    @test fit.fit.converged
    @test covariance.rownames == ci.rownames == labels
    @test covariance.colnames == Tuple(vec(covheader)[2:end])
    @test ci.colnames == Tuple(vec(ciheader)[2:end])
    @test ci95.colnames == Tuple(vec(header95)[2:end])
    errors = (maximum(abs, Matrix(covariance) - Float64.(Rcov[:,2:end])),
              maximum(abs, Matrix(ci) - Float64.(R90[:,2:end])),
              maximum(abs, Matrix(ci95) - Float64.(R95[:,2:end])))
    println(tag, " covariance, 90% and 95% interval differences ", errors)
    @test errors[1] < 1e-6
    @test max(errors[2], errors[3]) < 2e-5
    @test isposdef(Symmetric(Matrix(covariance)))
    @test getLV(fit) == extract_latent_scores(fit)
    if tag == "gaussian-one"
        selection = [3,1,3]
        selected = confint(fit, selection; level = .9)
        @test selected.rownames == labels[selection]
        @test Matrix(selected) == Matrix(confint(fit; parm = labels[selection], level = .9))
        @test Matrix(confint(fit, (3.9,1); level = .9)) == Matrix(ci)[[3,1],:]
        @test size(confint(fit, Int[]), 1) == 0
        @test Matrix(confint(fit, labels[2]; level = .9)) == Matrix(ci)[2:2,:]
        @test_throws ArgumentError confint(fit; parm = 0)
        @test_throws ArgumentError confint(fit; parm = true)
        @test_throws ArgumentError confint(fit; parm = "no-such-beta")
        @test_throws ArgumentError confint(fit; level = 1)
        @test_throws ArgumentError confint(fit; level = false)
        @test_throws ArgumentError confint(fit; method = :profile)
        @test_throws ArgumentError vcov(fit; format = :unknown)
        # The fit-owned matrix is independent of the input table.
        fill!(source.r1, 999.0)
        @test Matrix(vcov(fit)) == Matrix(covariance)
        for (call, field) in ((vcov, :covariance), (confint, :intervals))
            result = call(fit; format = :report)
            @test hasproperty(result, field) && !result.calibrated
            @test result.route == "va_wald_profile_schur"
            @test result.uncertainty_basis == "VA-Wald profiled Schur information"
        end
    end
    if tag == "binomial-jj"
        @test_throws ArgumentError getLV(fit; se = true)
    end
end

@testset "Ordinary variational fixed-effect covariance and intervals" begin
    for (tag, marker, rank) in (("gaussian-one", GL.Normal(), 1),
                                ("gaussian-two", GL.Normal(), 2),
                                ("gaussian-masked", GL.Normal(), 2),
                                ("lognormal-masked", lognormal(), 2),
                                ("poisson-complete", GL.Poisson(), 1),
                                ("poisson-two", GL.Poisson(), 2),
                                ("poisson-masked", GL.Poisson(), 1))
        checks(tag, marker, rank)
    end
    checks("binomial-probit", GL.Binomial(), 1; link = ProbitLink())
    checks("binomial-cloglog", GL.Binomial(), 2; link = CLogLogLink())
    checks("binomial-logit", GL.Binomial(), 1)
    checks("binomial-jj", GL.Binomial(), 1; tier = :jj)
end
