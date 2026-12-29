using DelimitedFiles, GLLVModels, Test

root = only(ARGS)
read_data(file) = readdlm(joinpath(root, "pin", file), ',', Any; header=true)
function assert_oracle_identity(root, file)
    @test read(joinpath(root,"pin",file)) == read(joinpath(root,"naming",file))
end

for (link, family, rank) in (("probit", ordinal_probit(), 1), ("logit", ordinal_logit(), 2)),
    policy in ("complete", "masked")
    key = "$link-$policy"
    @testset "Ordinal Laplace from both layouts: $key" begin
        datafile = "$key-data.csv"
        assert_oracle_identity(root, datafile)
        tab, head = read_data(datafile)
        labels = String.(vec(head)[2:end])
        units = Int.(tab[:, 1])
        Y = permutedims(map(value -> value == "NA" ? missing : Int(value), tab[:, 2:end]))
        wide = NamedTuple{Tuple(Symbol.(vec(head)))}(
            (units, (collect(values) for values in eachrow(Y))...))
        rhs = Expr(:call, :+, 1, Expr(:call, :latent, :(1 | unit),
                                      Expr(:kw, :d, rank), Expr(:kw, :unique, false)))
        formula = Expr(:call, :~, Expr(:call, :responses, Symbol.(labels)...), rhs)
        wide_fit = gllvm(formula, wide; unit=:unit, family, integration=:laplace)
        sorted = sortperm(labels)
        sorted_labels = labels[sorted]
        Y_long = Y[sorted, :]
        long = (; unit=reverse(repeat(units; inner=length(labels))),
                  response=reverse(repeat(sorted_labels, length(units))),
                  value=reverse(vec(Y_long)))
        long_fit = gllvm(@formula(value ~ 1), long; unit=:unit, response=:response, K=rank, family)
        @test wide_fit isa OrdinalPerTraitFit && long_fit isa OrdinalPerTraitFit
        @test wide_fit.converged && long_fit.converged
        @test size(wide_fit.Λ, 2) == size(long_fit.Λ, 2) == rank
        @test wide_fit.C[sorted] == long_fit.C
        for (layout, fit, grid, fit_labels) in (("wide", wide_fit,Y,labels),
                                                ("long",long_fit,Y_long,sorted_labels))
            for category in ("lik","pred","cuts","cov")
                assert_oracle_identity(root,"$key-$layout-$category.csv")
            end
            counts, _ = read_data("$key-$layout-lik.csv")
            @test counts[1, 1] == count(!ismissing, grid)
            likelihood_error = abs(loglikelihood(fit) - Float64(counts[1, 2]))
            covariance, _ = read_data("$key-$layout-cov.csv")
            L = fit.Λ[sortperm(fit_labels), :]
            covariance_error = maximum(abs, L * L' - Float64.(covariance))
            predictions, _ = read_data("$key-$layout-pred.csv")
            @test size(predictions, 1) == length(grid)
            index = Dict(label => i for (i,label) in enumerate(fit_labels))
            predicted = predict(fit, grid; type=:link)
            changes = Float64[]
            mask_ok = true
            for (unit, label, measured, eta) in eachrow(predictions)
                pos = CartesianIndex(index[label], Int(unit))
                supplied = grid[pos]
                if measured == "NA"
                    mask_ok &= ismissing(supplied)
                else
                    mask_ok &= isequal(supplied, Int(measured))
                end
                push!(changes, abs(predicted[pos] - eta))
            end
            @test mask_ok
            table = extract_cutpoints(fit, grid; format=:r, response_names=fit_labels)
            order = sortperm(collect(zip(table.trait, table.cutpoint_index)))
            ref, _ = read_data("$key-$layout-cuts.csv")
            @test table.trait[order] == ref[:, 1]
            @test table.cutpoint_index[order] == ref[:, 2]
            @test all(!ismissing, table.tau_se)
            cutpoint_error = maximum(abs, table.tau_estimate[order] - Float64.(ref[:, 4]))
            se_error = maximum(abs, table.tau_se[order] - Float64.(ref[:, 5]))
            prediction_error = maximum(changes)
            @info "Ordinal fitted quantities" key layout likelihood_error covariance_error prediction_error cutpoint_error se_error
            @test likelihood_error < 2e-5
            @test covariance_error < 8e-4
            @test prediction_error < 2e-3
            @test cutpoint_error < 3e-4
            @test se_error < 3e-4
        end
    end
end
