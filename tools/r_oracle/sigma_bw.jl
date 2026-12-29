using DelimitedFiles, GLLVModels, LinearAlgebra, Test
const GL = GLLVModels
pin, candidate, runtime = ARGS

fixture(path, tag) = joinpath(path, tag * ".tsv")
function read_table(path, tag)
    vals, names = readdlm(fixture(path,tag), '\t', Any; header=true)
    return NamedTuple{Tuple(Symbol.(vec(names)))}(Tuple(eachcol(vals)))
end

function compare_payload(actual, where, tag, suffix; labels=nothing, atol=1e-4)
    keys_wanted = (Symbol("Sigma_",suffix), Symbol("R_",suffix))
    @test keys(actual) == keys_wanted
    for (name, value) in zip(("Sigma", "R"), actual)
        @test maximum(abs, Matrix(value) - readdlm(fixture(where,"$tag-$suffix-$name"), Float64)) < atol
    end
    if labels !== nothing
        @test labels == vec(readdlm(fixture(where,"$tag-$suffix-labels"), String))
        @test actual[1].rownames == actual[2].rownames == labels
    end
end

const beta_data = joinpath(runtime,"response-kernel-coefficients","bridge-beta","pin","beta-masked-input.tsv")

@testset "Legacy between- and within-unit covariance" begin
    for tag in ("fixed", "shared", "unique")
        file = joinpath(runtime, tag == "unique" ? "matched-vp.csv" : "matched-gaussian.csv")
        raw, header = readdlm(file, ',', Float64; header=true)
        names = (:unit, Tuple(Symbol.(vec(header)[2:end]))...)
        data = NamedTuple{names}(Tuple(eachcol(raw)))
        formula = if tag == "fixed"
            :(responses(a,b,c) ~ 1)
        elseif tag == "shared"
            :(responses(a,b,c) ~ 1 + latent(1 | unit,d=1,unique=false))
        else
            :(responses(a,b,c,d) ~ 1 + latent(1 | unit,d=1,unique=true))
        end
        fit = gllvm(formula,data; unit=:unit)
        labels = collect(String.(names[2:end]))
        for path in (pin, candidate)
            info = read_table(path, "$tag-fit")
            @test loglikelihood(fit) ≈ only(info.ll) atol=1e-7 rtol=0
            @test nobs(fit) == only(info.nobs)
            @test extract_Sigma_W(fit) === nothing
            @test extract_Sigma_W(fit; rule=:gllvmtmb) === nothing
            if tag == "fixed"
                @test only(info.B) == "FALSE"
                @test extract_Sigma_B(fit; rule=:gllvmtmb) === nothing
                @test extract_Sigma(fit; level=:unit, rule=:gllvmtmb) === nothing
                @test all(iszero, extract_Sigma_B(fit).Sigma_B)
            else
                @test only(info.B) == "TRUE"
                B = extract_Sigma_B(fit)
                compare_payload(B, path, tag, "B"; labels)
                @test B.Sigma_B == extract_Sigma(fit; level=:unit, link_residual=:none).Sigma
            end
            @test only(info.W) == "FALSE"
        end
        if tag == "shared"
            bare = fit.fit
            @test bare isa GL.GllvmFit
            W = extract_Sigma_W(bare)
            @test W.Sigma_W == extract_Sigma(bare; level=:unit_obs).Sigma
            @test all(>(0), diag(W.Sigma_W))
            @test extract_Sigma_W(bare; rule=:gllvmtmb) === nothing
            @test extract_Sigma(bare; level=:unit_obs, rule=:gllvmtmb) === nothing
            compare_payload(extract_Sigma_B(bare; rule=:gllvmtmb), pin, tag, "B")
        end
    end

    repeated = read_table(pin, "repeated-data")
    y = permutedims(hcat(repeated.a,repeated.b,repeated.c))
    fit = fit_twolevel_gaussian(y,repeated.unit; K_B=1,K_W=1)
    @test fit.converged
    for path in (pin, candidate)
        info = read_table(path, "repeated-fit")
        @test fit.loglik ≈ only(info.ll) atol=2e-6 rtol=0
        @test length(y) == only(info.nobs)
        @test only(info.B) == only(info.W) == "TRUE"
        for (suffix, level, legacy) in (("B",:unit,extract_Sigma_B),("W",:unit_obs,extract_Sigma_W))
            payload = legacy(fit)
            compare_payload(payload, path, "repeated", suffix; atol=1e-5)
            canonical = extract_Sigma(fit; level)
            @test payload[1] == canonical.Sigma
            @test payload[2] == canonical.R
            if suffix == "W"
                sigma_eps = only(readdlm(fixture(path,"repeated-residual-sd"),Float64))
                r_W = readdlm(fixture(path,"repeated-W-Sigma"),Float64)
                @test maximum(abs, Matrix(payload.Sigma_W) - sigma_eps^2*I - r_W) < 2e-7
            end
        end
    end

    raw = readdlm(beta_data, '\t', Any)
    y_beta = permutedims(map(x -> x == "NA" ? missing : Float64(x), raw[:,2:end]))
    labels = ["r1","r2","r3","r4"]
    data_beta = (; unit=String.(raw[:,1]), r1=y_beta[1,:], r2=y_beta[2,:],
                   r3=y_beta[3,:], r4=y_beta[4,:])
    beta = gllvm(:(responses(r1,r2,r3,r4) ~ 1 + latent(1|unit,d=1,unique=false)),
                 data_beta; unit=:unit, family=GL.Beta(), missing=miss_control(response="include"))
    @test beta.converged
    @test_throws "Supply the training response matrix" extract_Sigma_B(beta)
    @test extract_Sigma_W(beta) === nothing
    B = extract_Sigma_B(beta; link_residual=:none, response_names=labels)
    auto = extract_Sigma_B(beta; y=y_beta, response_names=labels)
    @test B.Sigma_B == extract_Sigma(beta; level=:unit, link_residual=:none, response_names=labels).Sigma
    @test maximum(abs, diag(auto.Sigma_B)-diag(B.Sigma_B)) > 0.1
    for path in (pin, candidate)
        info = read_table(path, "beta-fit")
        @test GL.loglikelihood(beta) ≈ only(info.ll) atol=1e-8 rtol=0
        @test count(!ismissing, y_beta) == only(info.nobs)
        @test only(info.B) == "TRUE"
        @test only(info.W) == "FALSE"
        compare_payload(B, path, "beta", "B"; labels, atol=1e-10)
        @test maximum(abs, Matrix(auto.Sigma_B)-readdlm(fixture(path,"beta-auto"),Float64)) < 1e-10
        native_beta = read_table(path, "beta-tmb-fit")
        @test GL.loglikelihood(beta) ≈ only(native_beta.ll) atol=1e-8 rtol=0
        @test count(!ismissing, y_beta) == only(native_beta.nobs)
        @test only(native_beta.B) == "TRUE"
        @test only(native_beta.W) == "FALSE"
        compare_payload(B, path, "beta-tmb", "B"; labels)
    end
end
