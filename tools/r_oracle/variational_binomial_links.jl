using GLLVModels, DelimitedFiles, LinearAlgebra, Test

const GL = GLLVModels
const OUT = only(ARGS)
const ONE = :(responses(r1 = cbind(s1, f1), r2 = cbind(s2, f2), r3 = cbind(s3, f3),
                         r4 = cbind(s4, f4), r5 = cbind(s5, f5)) ~
              1 + latent(1 | unit, d = 1, unique = false))
const TWO = :(responses(r1 = cbind(s1, f1), r2 = cbind(s2, f2), r3 = cbind(s3, f3),
                         r4 = cbind(s4, f4), r5 = cbind(s5, f5), r6 = cbind(s6, f6),
                         r7 = cbind(s7, f7)) ~ 1 + latent(1 | unit, d = 2, unique = false))
const INCLUDE = miss_control(response = "include")

load(rank, link, key; type = Any) =
    first(readdlm(joinpath(OUT, "va-binomial-links-fit-$rank-$link-$key.csv"), ',', type; header = true))

function wide(rank, link)
    raw, header = readdlm(joinpath(OUT, "va-binomial-links-fit-$rank-$link-data.csv"), ',', Any; header = true)
    columns = ([v == "missing" ? missing : Int(v) for v in raw[:, j]] for j in 2:size(raw, 2))
    return NamedTuple{Tuple(Symbol.(vec(header)))}((String.(raw[:, 1]), columns...))
end

function verify(rank, link, link_marker, tier)
    data = wide(rank, link)
    form = rank == 1 ? ONE : TWO
    fit = gllvm(form, data; unit = :unit, family = GL.Binomial(), integration = :va,
                link = link_marker, va_eval_method = tier, missing = INCLUDE)
    s = summary(fit; format = :table)
    gh = tier == :gh
    post = gh ? getLV(fit; se = true) : nothing
    ord = extract_ordination(fit; format = :r_matrix)
    params, scores, Lr = load(rank, link, "parameters"), load(rank, link, "scores"), load(rank, link, "loadings")
    reference = load(rank, link, "objective"; type = Float64)
    μr = Float64.(scores[:, 2:rank+1])
    sd_error = gh ? maximum(abs, Matrix(post.se) - Float64.(scores[:, rank+2:end])) : 0.0
    L, mu = Matrix(ord.loadings), Matrix(ord.scores)
    rL = Float64.(Lr[:, 2:end])
    alignment = Diagonal(sign.(vec(sum(L .* rL; dims = 1))))
    errors = (abs(fit.elbo - reference[1, 2]), maximum(abs, L*L' - rL*rL'),
              maximum(abs, mu*alignment - μr), sd_error)
    println(rank, " ", link, " ELBO, covariance, score and SD differences ", errors)
    @test s.header.family == "binomial" && s.header.link == link && s.header.converged
    @test s.header.eval_method == string(tier)
    @test s.header.objective_type == "ELBO_" * uppercase(string(tier))
    @test occursin(tier == :jj ? "Jaakkola–Jordan bound" : "Gauss–Hermite order = 7",
                   sprint(show, MIME"text/plain"(), fit))
    @test nobs(fit) == reference[1, 1]
    @test s.header.measured == nobs(fit) - (rank == 1 ? 2 : 17)
    @test errors[1] < 1e-6
    @test max(errors[2:end]...) < 5e-4
    @test maximum(abs, mu*L' - μr*rL') < 3e-4
    @test s.estimates.parameter == params[:, 1]
    @test isempty(fit.fit.logshape)
    @test ord.row_id == scores[:, 1] && ord.loadings.rownames == Lr[:, 1]
    @test getLV(fit) == extract_latent_scores(fit)
    @test getLoadings(fit) == ord.loadings
    if gh
        @test post.scores.rownames == post.se.rownames == data.unit
        @test post.scores == getLV(fit)
        @test !post.calibrated
    else
        @test size(scores, 2) == rank + 1
        @test_throws ArgumentError getLV(fit; se = true)
    end
    for accessor in (loglikelihood, predict, sigma, weights)
        @test_throws ArgumentError accessor(fit)
    end
    if rank == 2
        for id in ("u045", "u139"), axis in ("LV1", "LV2")
            @test post.scores[id, axis] == 0 && post.se[id, axis] == 1
        end
    end

    specs, group, _, _ = GL._wide_latent_terms(form, GL.Binomial())
    Y, N, keep, _ = GL._wide_binomial_data(specs, data, group, :unit)
    nodes, ws = GL._gauss_hermite(7)
    observations = map(tuple, Y, N)
    values(name) = Float64.(params[params[:, 1] .== name, 2])
    beta = values("beta")
    phi = hcat(reshape(values("m"), :, rank), reshape(values("log_L_diag"), :, rank),
               rank == 2 ? values("L_off") : zeros(size(Y, 2), 0))
    function cell(_, counts, m, v)
        a, b, c = GL._va_link_cell(fit.family.link, counts..., m, v, nodes, ws)
        return a, b, c, 0.0
    end
    site(G, x, i) = GL._va_response_scale_site!(cell, G, x, view(observations,:,i), view(keep,:,i),
                                                 beta, rL, Float64[])
    @test -sum(site(nothing, view(phi,i,:), i) for i in axes(Y,2)) ≈ reference[1,2] atol=1e-8 rtol=0
    i = 10
    x = phi[i,:] .+ 0.04
    grad = zeros(length(x))
    site(grad, x, i)
    expected = [begin
        step = zeros(length(x))
        step[j] = 1e-5
        (site(nothing, x+step, i) - site(nothing, x-step, i)) / 2e-5
    end for j in eachindex(x)]
    @test grad ≈ expected atol=2e-7
end

@testset "Wide binomial probit and cloglog, and explicit logit JJ" begin
    for rank in (1,2)
        verify(rank, "probit", rank == 1 ? "probit" : GL.ProbitLink(), :gh)
        verify(rank, "cloglog", rank == 1 ? :cloglog : GL.CLogLogLink(), :gh)
    end
    verify(1, "logit", GL.LogitLink(), :jj)
    data = wide(1, "probit")
    @test_throws ArgumentError gllvm(ONE, data; unit = :unit, family = GL.Binomial(), integration = :va, link = :probit)
    for extra in ((link = :probit, va_eval_method = :jj), (link = :identity,), (link = missing,),
                  (va_eval_method = :ac,), (va_eval_method = :ac2,))
        @test_throws ArgumentError gllvm(ONE, data; unit = :unit, family = GL.Binomial(),
                                         integration = :va, missing = INCLUDE, extra...)
    end
end
