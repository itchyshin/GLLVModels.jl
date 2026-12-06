using GLLVModels, Test, Tables, Distributions

# fixed_effect_priors(): Julia twin of gllvmTMB::fixed_effect_priors() (pinned c6a2bce).
# Reference MAP fits: test/fixtures/parity_fixed_effect_priors/ (see PROVENANCE.md).

_fep_fixture(f) = joinpath(@__DIR__, "..", "fixtures", "parity_fixed_effect_priors", f)

function _fep_read(path)
    ls = readlines(path)
    hdr = [strip(h, '"') for h in split(ls[1], ',')]
    return hdr, [split(l, ',') for l in ls[2:end] if !isempty(strip(l))]
end

@testset "fixed_effect_priors constructor" begin
    a = fixed_effect_priors("logit"; intercepts = ["a", "b"], slopes = ["x"], standardized = true)
    @test a.sd ≈ fill(sqrt(pi^2 / 3), 3)
    @test round(a.sd[1]; digits = 3) == 1.814
    @test all(iszero, a.mean)
    @test a.calibration.convention == "latent_variance_reference_normal"
    @test a.calibration.link == "logit"
    @test a.calibration.residual_variance ≈ pi^2 / 3
    @test a.calibration.predictors_rescaled === false
    @test a.calibration.continuous_predictor_sd == 0.5

    b = fixed_effect_priors(:probit; intercepts = ["a"], slopes = ["x"], standardized = true)
    @test b.sd == [1.0, 1.0]
    @test b.calibration.link == "probit"

    c = fixed_effect_priors("logit"; intercepts = ["a", "b"], slopes = ["x"],
        standardized = true, intercept_scale = 2, slope_scale = 0.5, additional_variance = 0.7)
    @test c.sd ≈ [2, 2, 0.5] .* sqrt(pi^2 / 3 + 0.7)
    @test c.calibration.additional_variance == 0.7
    @test c.calibration.intercept_scale == 2 && c.calibration.slope_scale == 0.5
    d = fixed_effect_priors("probit"; slopes = ["x"], standardized = true, slope_scale = 3,
        additional_variance = 3)
    @test d.sd == [3 * sqrt(1 + 3)]

    # Table contract: a Tables.jl row table whose rows `priors =` already parses
    @test Tables.istable(typeof(a))
    cols = Tables.columns(a)
    @test Tables.columnnames(cols) == (:prior, :class, :coef)
    @test collect(Tables.getcolumn(cols, :coef)) == ["a", "b", "x"]
    @test all(==("fixef"), Tables.getcolumn(cols, :class))
    ctl = GLLVModels._gllv_prior_table_controls(a)
    @test [s.coef for s in ctl.coefficient_priors] == ["a", "b", "x"]
    @test all(s -> s.kind === :normal && s.location == 0, ctl.coefficient_priors)
    @test [s.scale for s in ctl.coefficient_priors] == a.sd          # exact round trip
    @test [s.scale for s in GLLVModels._gllv_prior_table_controls(c).coefficient_priors] == c.sd
end

@testset "fixed_effect_priors refusals" begin
    ok = (; intercepts = ["a"], slopes = ["x"], standardized = true)
    @test_throws ArgumentError fixed_effect_priors("cloglog"; ok...)
    @test_throws ArgumentError fixed_effect_priors("Logit"; ok...)
    @test_throws ArgumentError fixed_effect_priors(1; ok...)
    @test_throws ArgumentError fixed_effect_priors(["logit", "probit"]; ok...)
    @test_throws "link" fixed_effect_priors("cloglog"; ok...)
    # standardized must be explicitly true
    @test_throws "standardized = true" fixed_effect_priors("logit"; intercepts = ["a"], slopes = ["x"])
    @test_throws ArgumentError fixed_effect_priors("logit"; ok..., standardized = false)
    @test_throws ArgumentError fixed_effect_priors("logit"; ok..., standardized = 1)
    # names: distinct, nonempty, at least one
    @test_throws "distinct" fixed_effect_priors("logit"; intercepts = ["a"], slopes = ["a"], standardized = true)
    @test_throws "distinct" fixed_effect_priors("logit"; intercepts = ["a", "a"], standardized = true)
    @test_throws "nonempty" fixed_effect_priors("logit"; intercepts = [""], slopes = ["x"], standardized = true)
    @test_throws "nonempty" fixed_effect_priors("logit"; standardized = true)
    @test_throws ArgumentError fixed_effect_priors("logit"; intercepts = [1], slopes = ["x"], standardized = true)
    # scales: finite positive scalars
    for bad in (0, -1, Inf, NaN, [1, 2], true, "2")
        @test_throws "finite positive" fixed_effect_priors("logit"; ok..., intercept_scale = bad)
        @test_throws "finite positive" fixed_effect_priors("logit"; ok..., slope_scale = bad)
    end
    # additional variance: finite nonnegative scalar (zero allowed)
    for bad in (-0.1, Inf, NaN, [1.0], true, "1")
        @test_throws "nonnegative" fixed_effect_priors("logit"; ok..., additional_variance = bad)
    end
    @test fixed_effect_priors("logit"; ok..., additional_variance = 0).sd[1] ≈ sqrt(pi^2 / 3)
    # overflow of the generated SD
    @test_throws "overflow" fixed_effect_priors("logit"; ok..., intercept_scale = floatmax(Float64))
end

@testset "fixed_effect_priors end-to-end MAP parity with gllvmTMB c6a2bce" begin
    hdr, rows = _fep_read(_fep_fixture("bin_x.csv"))
    col(name) = [parse(Float64, r[findfirst(==(name), hdr)]) for r in rows]
    p = count(h -> occursin(r"^y[0-9]+$", h), hdr); n = length(rows)
    Y = permutedims(reduce(hcat, [col("y$j") for j in 1:p]))
    x1 = col("x1")
    X = zeros(p, n, 1); for j in 1:p, i in 1:n; X[j, i, 1] = x1[i]; end
    tn = ["t$j" for j in 1:p]

    rh, rr = _fep_read(_fep_fixture("reference.csv"))
    ref = Dict((r[1][2:end-1], r[2][2:end-1]) => parse(Float64, r[3]) for r in rr)
    cases = Dict(
        "default" => (; intercept_scale = 1, slope_scale = 1, additional_variance = 0),
        "scaled" => (; intercept_scale = 2, slope_scale = 0.5, additional_variance = 0.7))
    for (nm, cs) in cases
        @testset "$nm" begin
            pri = fixed_effect_priors("logit"; intercepts = tn .* "::(Intercept)",
                slopes = ["x1"], standardized = true, cs...)
            @test pri.sd[1] ≈ ref[(nm, "sd.intercept")] rtol = 1e-12
            @test pri.sd[end] ≈ ref[(nm, "sd.slope")] rtol = 1e-12
            f = fit_gllvm_cov(Y; family = Binomial(), X = X, K = 1, priors = pri,
                coefficient_names = ["x1"], response_names = tn)
            @test f.converged
            md = f.prior_metadata
            for j in 1:p
                @test f.β[j] ≈ ref[(nm, "b.t$j")] rtol = 1e-3 atol = 1e-4
            end
            @test only(f.γ) ≈ ref[(nm, "g.x1")] rtol = 1e-3 atol = 1e-4
            @test -f.loglik ≈ ref[(nm, "likelihood_nll")] rtol = 1e-6
            @test md.fixed_effect_penalty ≈ ref[(nm, "prior_nll")] rtol = 1e-4
            @test md.total_objective ≈ ref[(nm, "optimization_nll")] rtol = 1e-6
            @test md.loading_penalty == 0
        end
    end
end
