using GLLVModels, DelimitedFiles, Test
const GL = GLLVModels

out = only(ARGS)
fixtures = joinpath(@__DIR__, "..", "..", "test", "fixtures")
read_oracle(name) = readdlm(joinpath(out, name * ".tsv"), '\t', Any; header=true)

@testset "R zero-inflated training and fresh predictions" begin
    for (name, family) in (("zi_poisson", zi_poisson()), ("zi_nbinom2", zi_nbinom2()),
                           ("zi_binomial", zi_binomial()))
        @testset "$name" begin
            raw, _ = readdlm(joinpath(fixtures, name * "_p1_data.csv"), ',', Int; header=true)
            p, n = maximum(raw[:, 2]), maximum(raw[:, 1])
            Y = permutedims(reshape(raw[:, 3], n, p))
            N = size(raw, 2) == 4 ? permutedims(reshape(raw[:, 4], n, p)) : nothing
            r, header = read_oracle(name * "-wide")
            parameters, _ = read_oracle(name * "-parameters")
            response_names, unit_names = ["a", "b", "c"], collect(1:n)
            @test vec(header) == ["response", "unit", "link", "observed", "fixed_link", "fixed_response"]
            @test length(Set((r[i, 1], r[i, 2]) for i in axes(r, 1))) == length(Y)
            phi = family isa ZiNbinom2 ? Float64.(parameters[:, 5]) : Float64[]
            shared = GL.ZiFit(Symbol(name), Float64.(parameters[:, 1]), reshape(Float64.(parameters[:, 2]), p, 1),
                Float64.(parameters[:, 3]), Float64.(parameters[:, 4]), phi, N, NaN, true, 0, NaN)

            opts = (; y=Y, rule=:gllvmtmb, response_names, unit_names)
            conditional = predict(shared; opts..., format=:r_table)
            @test keys(conditional) == (:unit, :trait, :est)
            @test conditional.unit == string.(r[:, 2])
            @test conditional.trait == r[:, 1]
            @test conditional.est ≈ Float64.(r[:, 3]) atol=2e-7 rtol=0
            response = predict(shared; opts..., type="response", format=:table)
            @test keys(response) == (:unit, :response, :est)
            @test response.response == r[:, 1]
            @test response.est ≈ Float64.(r[:, 4]) atol=2e-7 rtol=0
            @test predict(shared, Y; rule=:gllvmtmb) == reshape(conditional.est, p, n)
            @test fitted(shared; opts..., format=:r_vector) == response.est
            @test fitted(shared, Y; rule=:gllvmtmb) == reshape(response.est, p, n)

            fixed_link = predict(shared; opts..., re_form=:zero, format=:r_vector)
            fixed_response = predict(shared; opts..., re_form=:zero, type=:response, format=:r_vector)
            @test fixed_link ≈ Float64.(r[:, 5]) atol=2e-7 rtol=0
            @test fixed_response ≈ Float64.(r[:, 6]) atol=2e-7 rtol=0
            @test reshape(fixed_link,p,n) == repeat(shared.β,1,n)

            native = predict(shared, Y)
            @test native == predict(shared, Y; type=:response)
            @test native == fitted(shared, Y)
            if N === nothing
                @test vec(native) == response.est
            else
                @test vec(native) ≈ vec(N) .* response.est atol=2e-14 rtol=0
                @test maximum(abs, vec(native) - response.est) > 4
            end
            @test predict(shared, Y; type=:zeroinfl) == repeat(shared.zi,1,n)
            @test (1 .- shared.zi) .* predict(shared, Y; type=:mean) == native

            # Compare independent fits separately from the same-parameter scale check.
            trials = N === nothing ? (;) : (; trials=N)
            fitted_model = gllvm(@formula(value ~ 1), Y, (;); family, K=1, trials...)
            @test fitted_model.converged
            fit_response = predict(fitted_model; opts..., type=:response, format=:r_vector)
            @test all(isapprox.(fit_response, Float64.(r[:, 4]); atol=2e-5, rtol=1e-4))

            new_r, _ = read_oracle(name * "-newdata")
            newdata = (; unit=string.(new_r[:, 1]), response=String.(new_r[:, 2]))
            wide = (; unit=unit_names, a=vec(Y[1, :]), b=vec(Y[2, :]), c=vec(Y[3, :]))
            if N === nothing
                form = :(responses(a, b, c) ~ 1 + latent(1 | unit, d=1, unique=false))
            else
                wide = merge(wide, (; af=N[1, :] - Y[1, :], bf=N[2, :] - Y[2, :], cf=N[3, :] - Y[3, :]))
                form = :(responses(a=cbind(a, af), b=cbind(b, bf), c=cbind(c, cf)) ~
                         1 + latent(1 | unit, d=1, unique=false))
            end
            wide_fit = gllvm(form, wide; unit=:unit, family)
            @test wide_fit.converged
            new_opts = (; newdata, rule=:gllvmtmb)
            fresh_link = predict(wide_fit; new_opts...)
            fresh_response = predict(wide_fit; new_opts..., type=:response)
            fresh_fixed = predict(wide_fit; new_opts..., type="response", re_form=:zero)
            @test keys(fresh_link) == (:unit, :response, :est)
            @test fresh_link.unit == newdata.unit
            @test fresh_link.response == newdata.response
            @test all(isapprox.(fresh_link.est, Float64.(new_r[:, 3]); atol=2e-5, rtol=1e-4))
            @test all(isapprox.(fresh_response.est, Float64.(new_r[:, 4]); atol=2e-5, rtol=1e-4))
            @test all(isapprox.(fresh_fixed.est, Float64.(new_r[:, 5]); atol=2e-5, rtol=1e-4))
            @test fresh_response.est[2] == fresh_fixed.est[2]
            @test fresh_response.est[1] == fresh_response.est[end]
            seen_rows = [1, 3, 4, 5]
            ids = parse.(Int, newdata.unit[seen_rows])
            ri = [findfirst(==(label), response_names) for label in newdata.response[seen_rows]]
            wide_training = predict(wide_fit, Y; rule=:gllvmtmb, type=:response)
            @test fresh_response.est[seen_rows] == [wide_training[i, j] for (i, j) in zip(ri, ids)]
            old_newdata = (; newdata.unit, trait=newdata.response)
            old_table = predict(wide_fit; newdata=old_newdata, rule=:gllvmtmb, type=:response, format=:r_table)
            @test old_table == (; fresh_response.unit, trait=fresh_response.response, fresh_response.est)
            @test predict(wide_fit; new_opts..., type=:response, format=:r_vector) == fresh_response.est
            unknown = merge(newdata, (; response=["unknown"; newdata.response[2:end]]))
            @test_throws ArgumentError predict(wide_fit; newdata=unknown, rule=:gllvmtmb)
            @test_throws ArgumentError predict(wide_fit; newdata, type=:response)
            @test_throws ArgumentError predict(fitted_model; new_opts...)
            @test_throws ArgumentError predict(wide_fit; new_opts..., format=:r_matrix)
            @test_throws ArgumentError predict(wide_fit; newdata=(; newdata.unit), rule=:gllvmtmb)
            @test_throws ArgumentError fitted(wide_fit; new_opts...)
            @test_throws UndefKeywordError predict(wide_fit)
            @test isempty(predict(wide_fit; newdata=(unit=String[], response=String[]), rule=:gllvmtmb).est)
            wide.a[1] += 1
            @test predict(wide_fit; new_opts..., type=:response) == fresh_response
            if N !== nothing
                rlong, _ = read_oracle("zi_binomial-long")
                perm = [LinearIndices(Y)[findfirst(==(label), response_names), Int(unit)]
                        for (label, unit) in eachrow(rlong[:, 1:2])]
                @test isperm(perm)
                long_table = predict(fitted_model; opts..., row_order=perm, type=:response, format=:table)
                @test long_table.response == rlong[:, 1]
                @test long_table.unit == string.(rlong[:, 2])
                @test all(isapprox.(long_table.est, Float64.(rlong[:, 4]); atol=2e-5, rtol=1e-4))
                @test fitted(fitted_model; opts..., row_order=perm, format=:r_vector) == long_table.est

                source = (; unit=Int.(rlong[:, 2]), response=String.(rlong[:, 1]),
                          value=vec(Y)[perm])
                from_long = gllvm(@formula(value ~ 1), source; K=1, family,
                                  response=:response, unit=:unit, trials=N)
                @test predict(from_long; new_opts..., type=:response) == fresh_response
                @test predict(from_long; new_opts..., type=:response, re_form=:zero) == fresh_fixed
                @test predict(from_long; newdata=old_newdata, rule=:gllvmtmb,
                              type=:response, format=:r_table) == old_table
                @test_throws ArgumentError predict(from_long; newdata=unknown, rule=:gllvmtmb)
                by_position = diagnostic_table(residuals(from_long; y=Y, seed=928))
                by_name = diagnostic_table(residuals(from_long; seed=928))
                @test by_position.trait == repeat(["trait1", "trait2", "trait3"], n)
                @test by_name.trait == repeat(response_names, n)
                @test by_position.residual == by_name.residual

                # One measured zero-trial cell: R wide tables omit it.
                # Julia's native grid and explicit probability matrix retain it.
                rzero, _ = read_oracle("zi_binomial-zero-row")
                @test rzero[1, 1] == 0
                zero_trials = copy(N); zero_trials[1, 1] = 0
                zero_counts = copy(Y); zero_counts[1, 1] = 0
                zero_fit = GL.ZiFit(shared.family, shared.β, shared.Λ, shared.logit_zi, shared.zi,
                    shared.phi, zero_trials, NaN, true, 0, NaN)
                zero_r = predict(zero_fit, zero_counts; rule=:gllvmtmb, type=:response, re_form=:zero)
                @test zero_r[1, 1] ≈ (1 - shared.zi[1]) / (1 + exp(-shared.β[1])) atol=1e-14
                @test predict(zero_fit, zero_counts; re_form=:zero)[1, 1] == 0
                zero_table = predict(zero_fit; y=zero_counts, rule=:gllvmtmb, format=:table,
                                     response_names, unit_names, row_order=reverse(1:length(Y)))
                @test length(zero_table.est) == length(Y) - 1
                @test !any(key -> key == ("a", "1"), zip(zero_table.response, zero_table.unit))
                @test length(fitted(zero_fit; y=zero_counts, rule=:gllvmtmb, format=:r_vector)) == length(Y) - 1
                @test length(fitted(zero_fit; y=zero_counts, format=:r_vector)) == length(Y)
            end

            @test_throws ArgumentError predict(shared, Y; rule=:unknown)
            @test_throws ArgumentError predict(shared, Y; rule=:gllvmtmb, type=:mean)
            @test_throws ArgumentError predict(shared, Y; re_form=:unknown)
            @test_throws ArgumentError predict(shared; opts..., newdata=Y)
            @test_throws ArgumentError predict(shared; opts..., format=:table, row_order=fill(1,length(Y)))
            @test_throws ArgumentError predict(shared; opts..., format=:native, row_order=1:length(Y))
            @test_throws ArgumentError predict(shared; opts..., format=:unknown)
        end
    end
end
