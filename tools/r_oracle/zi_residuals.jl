using GLLVModels, DelimitedFiles, Random, Test
const GL = GLLVModels
const out = only(ARGS)
const fixtures = joinpath(@__DIR__, "..", "..", "test", "fixtures")
const seed = 928
const labels = ["a", "b", "c"]
read_oracle(name) = readdlm(joinpath(out, name * ".tsv"), '\t', Any; header=true)

function shared_fit(name, prefix, N)
    r, _ = read_oracle(prefix * "-parameters")
    phi = name == "zi_nbinom2" ? Float64.(r[:, 5]) : Float64[]
    return GL.ZiFit(Symbol(name), Float64.(r[:, 1]), reshape(Float64.(r[:, 2]), :, 1),
                    Float64.(r[:, 3]), Float64.(r[:, 4]), phi, N, NaN, true, 0, NaN)
end

function check_report(report, name)
    r, header = read_oracle(name)
    data = diagnostic_table(report)
    @test Symbol.(vec(header)) == collect(keys(data))
    for column in (1:7..., 12:15...)
        key = keys(data)[column]
        @test data[key] == r[:, column]
    end
    for column in 8:11
        key = keys(data)[column]
        @test maximum(abs, data[key] - Float64.(r[:, column])) < 3e-7
    end
    return data
end

@testset "Pinned R zero-inflated quantile residuals" begin
    for (name, family) in (("zi_poisson", zi_poisson()), ("zi_nbinom2", zi_nbinom2()),
                           ("zi_binomial", zi_binomial()))
        raw, _ = readdlm(joinpath(fixtures, name * "_p1_data.csv"), ',', Int; header=true)
        p, n = maximum(raw[:, 2]), maximum(raw[:, 1])
        Y = permutedims(reshape(raw[:, 3], n, p))
        N = size(raw, 2) == 4 ? permutedims(reshape(raw[:, 4], n, p)) : nothing
        fit = shared_fit(name, name, N)
        opts = (; y=Y, seed, response_names=labels, rule=:gllvmtmb)
        report = residuals(fit; opts..., scale=:uniform)
        full = check_report(report, name * "-uniform")
        check_report(residuals(fit; opts...), name * "-normal")
        selected = check_report(residuals(fit; opts..., response="b", scale="uniform"),
                                name * "-selected")
        @test selected == diagnostic_table(residuals(fit; opts..., trait=:b, scale=:uniform))
        @test maximum(abs, selected.u - full.u[full.trait .== "b"]) > 0.1
        @test diagnostic_table(report; table=:row_status) == (; status=["ok"], n=[length(Y)])
        @test diagnostic_table(report; table=:fit_health_status).status == ["PASS"]
        @test size(residuals(fit, Y; rng=Xoshiro(seed))) == size(Y)
        Random.seed!(82)
        expected = rand()
        Random.seed!(82)
        residuals(fit; opts...)
        @test rand() == expected

        if N === nothing
            table = (; unit=1:n, a=Y[1, :], b=Y[2, :], c=Y[3, :])
            form = :(responses(a, b, c) ~ 1 + latent(1 | unit, d=1, unique=false))
        else
            table = (; unit=1:n, a=Y[1, :], b=Y[2, :], c=Y[3, :], af=N[1, :] - Y[1, :],
                      bf=N[2, :] - Y[2, :], cf=N[3, :] - Y[3, :])
            form = :(responses(a=cbind(a, af), b=cbind(b, bf), c=cbind(c, cf)) ~
                     1 + latent(1 | unit, d=1, unique=false))
        end
        wide = gllvm(form, table; unit=:unit, family)
        @test wide.converged
        actual = diagnostic_table(residuals(wide; rule=:gllvmtmb, seed, scale=:uniform))
        @test actual.trait == full.trait
        @test maximum(abs, actual.u - full.u) < 1e-4
        @test actual == diagnostic_table(residuals(wide; opts..., scale=:uniform))

        if N !== nothing
            original, _ = read_oracle("zi_binomial-long-order")
            order = [LinearIndices(Y)[findfirst(==(label), labels), Int(unit)]
                     for (unit, label) in eachrow(original)]
            long = shared_fit(name, "zi_binomial-long", N)
            check_report(residuals(long; opts..., row_order=order, scale=:uniform),
                         "zi_binomial-long-uniform")
            check_report(residuals(long; opts..., row_order=order, response="b", scale=:uniform),
                         "zi_binomial-long-selected")

            Yzero, Nzero = copy(Y), copy(N)
            Yzero[1, 1] = Nzero[1, 1] = 0
            zero_fit = shared_fit(name, "zi_binomial-zero", Nzero)
            zero_opts = merge(opts, (; y=Yzero))
            zero = check_report(residuals(zero_fit; zero_opts..., scale=:uniform),
                                "zi_binomial-zero-uniform")
            @test zero.var".row" == 1:(length(Y) - 1)
            @test zero.trait[1] == "b"
            check_report(residuals(zero_fit; zero_opts..., response="b", scale=:uniform),
                         "zi_binomial-zero-selected")
        end
        @test_throws ArgumentError residuals(fit)
        @test_throws ArgumentError residuals(fit; opts..., response="absent")
        @test_throws ArgumentError residuals(fit; opts..., response="a", trait="a")
        @test_throws ArgumentError residuals(fit; opts..., type=:unsupported)
        @test_throws ArgumentError residuals(fit; opts..., scale=:link)
        @test_throws ArgumentError residuals(fit; opts..., row_order=fill(1, length(Y)))
    end

    # The first response's probability interval rounds to one point.
    point = GL.ZiFit(:zi_poisson, [100.0, 0.0], zeros(2, 1), [0.0, 0.0], [0.5, 0.5],
                     Float64[], nothing, NaN, true, 0, NaN)
    degenerate = diagnostic_table(residuals(point; y=reshape([1, 0], 2, 1), seed, scale=:uniform))
    first_uniform, _ = read_oracle("point-interval")
    @test degenerate.cdf_lower[1] == degenerate.cdf_upper[1] == degenerate.u[1] == 0.5
    @test degenerate.u[2] ≈ degenerate.cdf_upper[2] * first_uniform[1] atol=1e-15
end
