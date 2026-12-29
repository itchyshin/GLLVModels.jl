using GLLVModels, DelimitedFiles, LinearAlgebra, Distributions, Test
const GL = GLLVModels
out, gaussian, binomial, poisson = ARGS
raw, head = readdlm(gaussian, ',', Float64; header=true)
data = NamedTuple{Tuple(Symbol.(vec(head)))}(Tuple(eachcol(raw)))
const rule = :gllvmtmb

read_table(name) = first(readdlm(joinpath(out, name * ".tsv"), '\t', Any; header=true))
read_lines(name) = readlines(joinpath(out, name * ".txt"))
maxgap(a, b) = maximum(abs, a - b)

function check_report(fit, name; model_opts=(;), tolerance=1e-5)
    for (option, opts) in (
        ("auto", (;)),
        ("none", (; link_residual="none")),
        ("aliases", (; tiers=("unit_obs", "unit"), link_residual="none")),
        ("repeated", (; tiers=["B","B"])),
        ("absent", (; tiers="W")),
        ("absent_none", (; tiers="W",link_residual="none")),
        ("empty", (; tiers=String[])),
        ("phy", (; tiers=:phy)),
        ("invalid", (; tiers="unknown")),
    )
        key = name * "-" * option
        if isfile(joinpath(out, key * "-error.txt"))
            @test_throws ArgumentError extract_Omega(fit; rule, model_opts..., opts...)
            continue
        end
        result = extract_Omega(fit; rule, model_opts..., opts...)
        r = read_table(key)
        n = isqrt(size(r, 1))
        @test size(result.Omega) == size(result.R_Omega) == (n,n)
        @test result.Omega.rownames == result.R_Omega.rownames == String.(r[1:n,1])
        @test collect(result.Omega.colnames) == collect(result.R_Omega.colnames) == String.(r[1:n:end,2])
        @test maxgap(vec(Matrix(result.Omega)), Float64.(r[:,3])) < tolerance
        expected_missing = r[:,4] .== "NA"
        observed_r = vec(Matrix(result.R_Omega))
        @test ismissing.(observed_r) == expected_missing
        regular = .!expected_missing
        if any(regular)
            @test maxgap(Float64.(observed_r[regular]), Float64.(r[regular,4])) < tolerance
        end
        @test result.tiers_used == read_lines(key * "-tiers")
        @test join(result.note, '\n') == join(read_lines(key * "-note"), '\n')
        has_split = isfile(joinpath(out, key * "-residual.tsv"))
        @test hasproperty(result, :residual_split) == has_split
        if has_split
            split = read_table(key * "-residual")
            @test result.residual_split.trait == split[:,1]
            @test maxgap(result.residual_split.sigma2_d, Float64.(split[:,2])) < tolerance
            @test result.residual_split.sigma2_e == split[:,3]
            @test maxgap(result.residual_split.sigma2_total, Float64.(split[:,4])) < tolerance
        end
    end
end

@testset "Pinned R total covariance report" begin
    shared = gllvm(:(responses(c,a,b) ~ 1 + latent(1 | id, d=1, unique=false)), data; unit=:id)
    unique = gllvm(:(responses(c,a,b) ~ 1 + latent(1 | id, d=1, unique=true)), data; unit=:id)
    fixed = gllvm(:(responses(c,a,b) ~ 1), data; unit=:id)
    @test shared.fit.converged && unique.fit.converged && fixed.fit.converged
    check_report(shared, "shared")
    check_report(unique, "unique"; tolerance=5e-5)
    check_report(fixed, "fixed")
    @test extract_Omega(shared) == extract_Omega(shared.fit)
    @test iszero(extract_Omega(fixed.fit))
    @test extract_Omega(shared.fit; rule, response_names=["c","a","b"]).Omega ==
        extract_Omega(shared; rule).Omega
    @test_throws ArgumentError extract_Omega(shared; tiers="B")

    for (name, link) in (("logit", GL.LogitLink()), ("probit", GL.ProbitLink()), ("cloglog", GL.CLogLogLink()))
        params = read_table(name * "-fit")
        fit = GL.BinomialFit(Float64.(params[:,1]), reshape(Float64.(params[:,2]), :, 1),
                            link, NaN, true, 0)
        check_report(fit, name; model_opts=(; response_names=["a","b","c"]), tolerance=1e-10)
    end
    b, _ = readdlm(binomial, ',', Any; header=true)
    Y = reshape(Int.(b[:,3]), 3, :)
    N = reshape(Int.(b[:,5]), 3, :)
    bfit = fit_binomial_gllvm(Y; K=1, N)
    @test bfit.converged
    check_report(bfit, "logit"; model_opts=(; response_names=["a","b","c"]), tolerance=5e-5)

    a, _ = readdlm(poisson, ',', Any; header=true)
    obs = reshape(Int.(a[:,3]), 4, :)
    lambda = read_table("poisson-fit")
    pfit = GL.PoissonFit(Float64.(lambda[:,1]), reshape(Float64.(lambda[:,2]), :, 1),
                         GL.LogLink(), NaN, true, 0)
    names = ["a","b","c","d"]
    check_report(pfit, "poisson"; model_opts=(; response_names=names, y=obs), tolerance=2e-7)
    observed = gllvm(@formula(value ~ 1), obs, (;); family=Poisson(), K=1)
    @test observed.converged
    check_report(observed, "poisson"; model_opts=(; response_names=names, y=obs), tolerance=1e-4)
    @test_throws ArgumentError extract_Omega(observed; rule)
    @test !hasproperty(extract_Omega(observed; rule, link_residual=:none), :residual_split)
end
