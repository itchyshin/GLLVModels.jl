using GLLVModels, DelimitedFiles, LinearAlgebra, Test
using Distributions: Binomial

out = only(ARGS)
fixture(name, part; type = Any) =
    readdlm(joinpath(out, "va-grouped-$name-$part.csv"), ',', type; header = true)
function wide_data(name)
    raw, labels = fixture(name, "data")
    keys = Tuple(Symbol.(vec(labels)))
    columns = ([cell == "missing" ? missing : Int(cell) for cell in raw[:, j]]
               for j in 2:size(raw, 2))
    return NamedTuple{keys}((String.(raw[:, 1]), columns...))
end
options = (; unit = :unit, family = Binomial(), integration = :va)
grouped = :(responses(r1 = cbind(s1, f1), r2 = cbind(s2, f2),
                       r3 = cbind(s3, f3), r4 = cbind(s4, t4 - s4)) ~
            1 + latent(1 | unit, d = 1, unique = false))
mixed = :(responses(r1 = cbind(s1, f1), r2 = cbind(s2, f2), r3 = cbind(s3, f3), binary) ~
          1 + latent(1 | unit, d = 1, unique = false))
binary = :(responses(b1, b2, b3, b4) ~ 1 + latent(1 | unit, d = 1, unique = false))
keep = miss_control(response = "include")

function check_fit(name, formula, measured; include = false)
    data = wide_data(name)
    fit = include ? gllvm(formula, data; options..., missing = keep) : gllvm(formula, data; options...)
    counts, _ = fixture(name, "objective"; type = Float64)
    scores, _ = fixture(name, "scores")
    loadings, _ = fixture(name, "loadings")
    ord = extract_ordination(fit; format = :r_matrix)
    post = getLV(fit; se = true)
    header = summary(fit; format = :table).header
    direction = sign(dot(vec(ord.loadings), Float64.(loadings[:, 2])))
    @test direction in (-1, 1)
    @test header.converged && !header.calibrated
    @test fit.gh_nodes == 7
    retained_units = name == "all_missing_drop" ? filter(!=("u008"), data.unit) : data.unit
    @test size(ord.scores) == (length(retained_units), 1)
    @test size(ord.loadings) == (4, 1)
    @test nobs(fit) == Int(counts[1, 1]) == 4length(retained_units)
    @test header.measured == measured
    objective_error = abs(fit.elbo - counts[1, 2])
    score_error = maximum(abs, direction * vec(ord.scores) - Float64.(scores[:, 2]))
    loading_error = maximum(abs, direction * vec(ord.loadings) - Float64.(loadings[:, 2]))
    sd_error = maximum(abs, vec(post.se) - Float64.(scores[:, 3]))
    @test objective_error < 1e-7
    @test max(score_error, loading_error, sd_error) < 5e-5
    @test ord.row_id == scores[:, 1]
    @test ord.loadings.rownames == loadings[:, 1]
    @test post.scores.rownames == post.se.rownames == retained_units
    @test occursin("Measured responses", sprint(show, MIME"text/plain"(), fit)) == (measured != nobs(fit))
    if name == "all_missing"
        @test iszero(post.scores["u008", "LV1"])
        @test post.se["u008", "LV1"] == 1
    end
    if include && name != "all_missing"
        error = try
            gllvm(formula, data; options...)
            nothing
        catch error
            error
        end
        @test error isa ArgumentError
        @test occursin("grid is incomplete", sprint(showerror, error))
        @test_throws ArgumentError gllvm(formula, data; options..., missing = miss_control())
    end
    println(name, " objective, score, loading and SD errors: ",
            (objective_error, score_error, loading_error, sd_error))
    return fit
end

@testset "Wide binomial variational fits" begin
    fit = check_fit("wide", grouped, 480)
    check_fit("masked", grouped, 478; include = true)
    check_fit("zero", grouped, 479; include = true)
    check_fit("all_missing", grouped, 476; include = true)
    check_fit("all_missing_drop", grouped, 476)
    check_fit("mix", mixed, 480)
    check_fit("single", binary, 479; include = true)

    data = wide_data("wide")
    old_name = copy(grouped)
    old_name.args[2] = Expr(:call, :traits, grouped.args[2].args[2:end]...)
    old = gllvm(old_name, data; unit = "unit", family = Binomial(), integration = "va")
    @test old.elbo == fit.elbo
    @test extract_latent_scores(old) == extract_latent_scores(fit)
    likelihood = gllvm(grouped, data; unit = :unit, family = Binomial())
    @test likelihood isa BinomialFit
    @test isfinite(loglikelihood(likelihood))
    @test_throws ArgumentError gllvm(grouped, data; options..., missing = nothing)
    @test_throws ArgumentError gllvm(grouped, data; options..., missing = miss_control(predictor = "model"))
    @test_throws ArgumentError gllvm(grouped, data; options..., offset = zeros(size(data.unit)))
    @test_throws ArgumentError gllvm(grouped, merge(data, (; s4 = data.t4 .+ 1000)); options...)
end
