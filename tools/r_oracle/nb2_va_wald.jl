using GLLVModels, DelimitedFiles, LinearAlgebra, Test
const GL = GLLVModels
const OUT, FIXTURES = ARGS
const CHOICE = [3, 1, 3]
readnum(tag, part) = readdlm(joinpath(OUT, "$tag-$part.tsv"), '\t', Float64)

@testset "Fixed-effect NB2 variational Wald covariance and intervals" begin
    for (tag, n, p, rank, measured) in (("one", 180, 5, 1, 900),
                                        ("masked", 180, 5, 1, 898),
                                        ("two", 200, 7, 2, 1391))
        @testset "$tag" begin
            raw, header = readdlm(joinpath(FIXTURES, "va-nb2-fit-$tag-data.csv"), ','; header = true)
            names = Tuple(Symbol.(vec(header)))
            columns = ([v == "missing" ? missing : Int(v) for v in raw[:, j]] for j in 2:size(raw, 2))
            data = NamedTuple{names}((String.(raw[:, 1]), columns...))
            formula = :(responses($(names[2:end]...)) ~ 1 + latent(1 | unit, d = $rank, unique = false))
            policy = tag == "one" ? miss_control() : miss_control(response = "include")
            fit = gllvm(formula, data; unit = :unit, integration = :va, family = nbinom2(), missing = policy)
            @test fit.measured == measured
            @test fit.fit.converged

            cov = vcov(fit; format = :report)
            ci = confint(fit, CHOICE; level = .90, format = :report)
            labels = string.("trait", names[2:end])
            @test Tuple(cov.covariance.rownames) == labels
            @test ci.intervals.rownames == collect(labels[CHOICE])
            @test ci.intervals == confint(fit; parm = collect(labels[CHOICE]), level = .90)
            @test cov.route == ci.route == "va_wald_profile_schur"
            @test !cov.calibrated && !ci.calibrated
            @test cov.uncertainty_basis == ci.uncertainty_basis == "VA-Wald profiled Schur information"
            @test_throws ArgumentError confint(fit; method = :profile)

            par = readdlm(joinpath(OUT, "$tag-point.tsv"), '\t', Any)
            pick(name) = Float64.(par[par[:, 1] .== name, 2])
            theta = GL._ProfiledWideVAState(pick("beta"), GL.unpack_lambda(pick("theta_rr"), p, rank),
                                           pick("log_phi_nbinom2"), fit.elbo, true, 0)
            pinned = GL._VariationalFit(theta, fit.family, fit.responses, fit.units, fit.measured,
                       fit.gh_nodes, fit.elbo, reshape(pick("m"), n, rank), fit.variances,
                       reshape(pick("log_L_diag"), n, rank), pick("L_off"), fit.wald_data)
            info = GL._va_posterior_wald_information(pinned, pinned.wald_data)
            full = inv(cholesky(Symmetric(info)))
            @test isapprox(full, readnum(tag, "full"); atol = 2e-7, rtol = 0)
            @test isapprox(Matrix(vcov(pinned)), readnum(tag, "covariance"); atol = 2e-7, rtol = 0)
            @test isapprox(Matrix(confint(pinned, CHOICE; level = .90)), readnum(tag, "interval");
                           atol = 2e-6, rtol = 0)
            covariance_gap = maximum(abs, Matrix(cov.covariance) - readnum(tag, "covariance"))
            interval_gap = maximum(abs, Matrix(ci.intervals) - readnum(tag, "interval"))
            @test covariance_gap < 1e-5
            @test interval_gap < 1e-4
            println(tag, " shared full covariance gap ", maximum(abs, full - readnum(tag, "full")),
                    " and independent fit covariance/interval gaps ", (covariance_gap, interval_gap))
        end
    end
end
