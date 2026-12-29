using DelimitedFiles, GLLVModels, Random, Test
const StatsAPI = GLLVModels.StatsAPI

function inputs()
    rng = MersenneTwister(48297)
    p, n = 4, 100
    unit = ["u$i" for i in n:-1:1]
    responses = ["r3", "r1", "r4", "r2"]
    z = [0.65, 0.55, -0.45, 0.32] * randn(rng, n)'
    gaussian = z .+ 0.38 * randn(rng, p, n)
    poisson = rand.(Ref(rng), GLLVModels.Poisson.(exp.(1.5 .+ z)))
    return unit, responses, gaussian, poisson
end

function checked_mask(y)
    mask = trues(size(y))
    mask[1, 2] = mask[3, 7] = false
    mask[:, 9] .= false
    return mask
end

function emit(out)
    units, responses, gaussian, poisson = inputs()
    for (tag, family, y, mask) in (("gaussian", "gaussian", gaussian, nothing),
                                   ("poisson", "poisson", poisson, nothing),
                                   ("poisson-masked", "poisson", poisson, checked_mask(poisson)))
        payload = bridge_fit(; y, family, d = 1, trait_names = responses, unit_names = units, mask)
        @assert payload.converged
        for field in (:alpha, :loadings, :dispersion, :df, :nobs, :loglik, :n_traits, :n_units,
                      :scores, :sigma_eps)
            value = getproperty(payload, field)
            writedlm(joinpath(out, "$tag-payload-$field.tsv"), value isa Number ? [value] : value, '\t')
        end
        writedlm(joinpath(out, "$tag-payload-labels.tsv"), payload.trait_names)
        writedlm(joinpath(out, "$tag-payload-units.tsv"), payload.unit_names)
        writedlm(joinpath(out, "$tag-payload-y.tsv"), y, '\t')
        mask === nothing || writedlm(joinpath(out, "$tag-payload-mask.tsv"), Int.(mask), '\t')
    end
end

function check_prediction(out, tag, fit, y, responses, units; mask = nothing)
    is_count = fit isa GLLVModels.PoissonFit
    labels = is_count ? (; y, mask, response_names = responses, unit_names = units) : (;)
    @testset "$tag predictions, fitted values and residuals" begin
        prediction_gaps = Float64[]
        for type in (:link, :response)
            expected = readdlm(joinpath(out, "$tag-r-predict-$type.tsv"), '\t', Any)
            frame = predict(fit; type = String(type), format = :r_table, labels...)
            matrix = fitted(fit; type, format = :r_matrix, labels...)
            @test keys(frame) == (:trait, :unit, :est)
            @test frame.trait == expected[:, 1] == repeat(responses, length(units))
            @test frame.unit == expected[:, 2] == repeat(units; inner = length(responses))
            expected_values = Float64.(expected[:, 3])
            @test frame.est ≈ expected_values atol=1e-10
            push!(prediction_gaps, maximum(abs.(frame.est .- expected_values)))
            @test matrix.rownames == responses && matrix.colnames == Tuple(units)
            @test vec(Matrix(matrix)) == frame.est
            @test matrix["r1", units[2]] == frame.est[length(responses) + 2]
        end
        native = is_count ? predict(fit, y; mask) : predict(fit)
        @test fitted(fit; labels...) == native
        @test_throws ArgumentError predict(fit; newdata = (; unit = ["new"]), labels...)
        @test_throws ArgumentError predict(fit; type = :class, labels...)
        @test_throws ArgumentError predict(fit; format = :unknown, labels...)
        residual_mask = is_count ? mask : checked_mask(y)
        residual_args = is_count ? (; y, mask) : (; mask = residual_mask)
        residual_gaps = Float64[]
        for type in (:response, :pearson)
            raw = readdlm(joinpath(out, "$tag-r-residual-$type.tsv"), '\t', Any)
            observed = raw .!= "NA"
            actual = residuals(fit; rule = :gllvmtmb_julia, type, residual_args...)
            @test .!ismissing.(actual) == observed
            expected_values = Float64.(raw[observed])
            actual_values = Float64.(actual[observed])
            @test actual_values ≈ expected_values atol=1e-10
            push!(residual_gaps, maximum(abs.(actual_values .- expected_values)))
        end
        println(tag, " maximum prediction/residual absolute differences ",
                (maximum(prediction_gaps), maximum(residual_gaps)))
        if is_count
            numeric_units = collect(size(y, 2):-1:1)
            indexed = fitted(fit; y, mask, format = :r_matrix, unit_names = numeric_units)
            @test indexed.colnames == Tuple(string.(numeric_units))
            @test indexed["trait1", "100"] == native[1, 1]
            @test_throws ArgumentError fitted(fit; y, mask, format = :r_matrix,
                                              unit_names = ones(Int, size(y, 2)))
            default_report = diagnostic_table(residuals(fit; y, mask, seed = 13))
            explicit_report = diagnostic_table(residuals(fit; y, mask, seed = 13, type = :randomized_quantile))
            @test isequal(default_report, explicit_report)
            @test isequal(residuals(fit; y, mask, rule = :gllvmtmb_julia),
                          residuals(fit; y, mask, rule = :gllvmtmb_julia, type = :response))
        else
            @test residuals(fit) == residuals(fit; type = :dunnsmyth)
            @test isequal(residuals(fit; rule = :gllvmtmb_julia, residual_args...),
                          residuals(fit; rule = :gllvmtmb_julia, type = :response, residual_args...))
        end
        if is_count
            @test_throws ArgumentError residuals(fit; rule = :gllvmtmb_julia,
                                                 type = :simulation_rank, condition_on_RE = false,
                                                 residual_args...)
        end
    end
end

function verify(out)
    units, responses, gaussian, poisson = inputs()
    formula = :(responses(r3, r1, r4, r2) ~ 1 + latent(1 | unit, d = 1, unique = false))
    @testset "Ordinary extraction and prediction versus pinned R Julia-engine accessors" begin
        for (family, marker, y) in (("gaussian", GLLVModels.Normal(), gaussian),
                                    ("poisson", GLLVModels.Poisson(), poisson))
            data = (; unit = units, r3 = y[1,:], r1 = y[2,:], r4 = y[3,:], r2 = y[4,:])
            fit = gllvm(formula, data; unit = :unit, family = marker)
            is_count = marker isa GLLVModels.Poisson
            values = is_count ? coef(fit; format = :r_list, response_names = responses) :
                                coef(fit; format = :r_list)
            report = is_count ? loglikelihood(fit; format = :report, y) :
                                loglikelihood(fit; format = :report)
            expected = readdlm(joinpath(out, "$family-r-likelihood.tsv"), '\t', Float64)
            coefficients = readdlm(joinpath(out, "$family-r-coefficient.tsv"), '\t', Any)
            @test keys(values) == (:alpha, :loadings)
            @test values.alpha.names == values.loadings.rownames == coefficients[:,1] == responses
            @test values.alpha["r1"] == coef(fit)[2]
            @test values.alpha ≈ Float64.(coefficients[:,2]) atol=1e-9
            L, Lr = Matrix(values.loadings), Float64.(coefficients[:,3:end])
            @test L * L' ≈ Lr * Lr' atol=1e-8
            @test report.loglikelihood ≈ expected[1] atol=1e-9
            @test report.df == expected[2] == dof(fit)
            @test report.nobs == expected[3] == length(y)
            @test loglikelihood(fit) === report.loglikelihood
            @test coef(fit) isa Vector{Float64}
            @test StatsAPI.coef(fit) == coef(fit; format = :native)
            @test StatsAPI.loglikelihood(fit) === loglikelihood(fit; format = :native)
            @test_throws ArgumentError coef(fit; format = :unknown)
            @test_throws ArgumentError loglikelihood(fit; format = :unknown)
            if is_count
                @test_throws ArgumentError loglikelihood(fit; format = :report)
                @test_throws ArgumentError loglikelihood(fit; format = :report, y = y[1:3,:])
                @test_throws ArgumentError coef(fit; format = :r_list, response_names = ["wrong"])
                @test coef(fit; format = :r_list).alpha.names == ["trait$i" for i in 1:4]
                @test_throws ArgumentError nobs(fit)
                @test nobs(fit, y) == report.nobs
                fields = (; (field => getproperty(fit, field) for field in fieldnames(typeof(fit)))...)
                failed = typeof(fit)(Base.values(merge(fields, (; converged = false)))...)
                @test_logs (:warn, r"converg") loglikelihood(failed)
                @test_logs loglikelihood(failed; format = :report, y)
            end
            check_prediction(out, family, fit, y, responses, units)
        end
    end
    mask = checked_mask(poisson)
    intercept = GLLVModels.StatsModels.Term(:value) ~ GLLVModels.StatsModels.ConstantTerm(1)
    masked_fit = gllvm(intercept, poisson, (; unit = units); family = GLLVModels.Poisson(), K = 1, mask)
    check_prediction(out, "poisson-masked", masked_fit, poisson, responses, units; mask)
end

function check_training_accessors(out, tag, fit; count_model=false)
    errors, headers = readdlm(joinpath(out, "$tag-training-accessors.tsv"), '\t', String;
                             header=true)
    @test vec(headers) == ["accessor", "condition", "message"]
    @test errors[:, 1] == ["model.frame", "model.matrix", "terms"]
    @test all(==("gllvmTMB_training_frame_unavailable"), errors[:, 2])
    for (i, accessor) in enumerate((modelframe, modelmatrix, terms))
        @test_throws ArgumentError accessor(fit; rule=:unknown)
        failure = try
            accessor(fit; rule=:gllvmtmb_julia)
            nothing
        catch error
            error
        end
        @test failure isa ArgumentError
        @test startswith(failure.msg, errors[i, 3])
        @test occursin("stores no formula or training data", failure.msg)
        if count_model
            @test_throws MethodError accessor(fit)
        end
    end
end

function verify_live_residual_df(out)
    units, _, gaussian, poisson = inputs()
    formula = :(responses(r3, r1, r4, r2) ~ 1 + latent(1 | unit, d = 1, unique = false))
    intercept = GLLVModels.StatsModels.Term(:value) ~ GLLVModels.StatsModels.ConstantTerm(1)
    @testset "Training accessors against actual pinned JuliaCall fits" begin
        for (tag, family, y) in (("gaussian", GLLVModels.Normal(), gaussian),
                                 ("poisson", GLLVModels.Poisson(), poisson),
                                 ("poisson-masked", GLLVModels.Poisson(), poisson))
            mask = tag == "poisson-masked" ? checked_mask(poisson) : nothing
            fit = if mask === nothing
                data = (; unit=units, r3=y[1, :], r1=y[2, :], r4=y[3, :], r2=y[4, :])
                gllvm(formula, data; unit=:unit, family)
            else
                gllvm(intercept, y, (; unit=units); family, K=1, mask)
            end
            expected, _ = readdlm(joinpath(out, "$tag-training.tsv"), '\t', Float64; header=true)
            observation_count = family isa GLLVModels.Normal ? nobs(fit) : nobs(fit, y; mask)
            residual_df = family isa GLLVModels.Normal ? dof_residual(fit) : dof_residual(fit, y; mask)
            @test observation_count == expected[1, 1] == (mask === nothing ? length(y) : count(mask))
            @test dof(fit) == expected[1, 2]
            @test residual_df == expected[1, 3] == observation_count - dof(fit)
            @test loglikelihood(fit) ≈ expected[1, 4] atol=1e-8 rtol=0

            check_training_accessors(out, tag, fit; count_model=family isa GLLVModels.Poisson)

            if family isa GLLVModels.Normal
                frame = modelframe(fit)
                matrix = modelmatrix(fit)
                @test frame == modelframe(fit; rule=:native)
                @test frame.value == vec(y)
                @test frame.response == repeat(["r3", "r1", "r4", "r2"], length(units))
                @test matrix == modelmatrix(fit; rule=:native)
                @test size(matrix) == (length(y), size(y, 1))
                @test vec(sum(matrix; dims=2)) == ones(length(y))
                @test sprint(show, terms(fit)) == sprint(show, terms(fit; rule=:native))
                labels = ["r3", "r1", "r4", "r2"]
                long = (; unit=repeat(units; inner=length(labels)),
                         response=repeat(labels,length(units)), value=vec(y))
                refit = gllvm(@formula(value ~ 1),long;
                              unit=:unit,response=:response,K=1,keep_data=true)
                @test length(modelframe(refit).value) == nobs(refit) == length(y)
                @test modelframe(refit; rule=:native) == modelframe(refit)
                @test size(modelmatrix(refit; rule=:native)) == (length(y),length(labels))
                @test sprint(show, terms(refit; rule=:native)) == sprint(show, terms(refit))
                expected_long, _ = readdlm(joinpath(out,"gaussian-long-training.tsv"), '\t',
                                            Float64; header=true)
                @test loglikelihood(refit) ≈ expected_long[1,4] atol=1e-8 rtol=0
                check_training_accessors(out,"gaussian-long",refit)
            end
        end
    end
end

mode, out = ARGS
if mode == "training"
    verify_live_residual_df(out)
elseif mode == "emit"
    emit(out)
else
    verify(out)
end
