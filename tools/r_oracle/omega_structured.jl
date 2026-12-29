using DelimitedFiles, GLLVModels, Test

data_dir, oracle = ARGS
read_table(path) = readdlm(path, ',', Any; header=true)
read_numeric(path) = readdlm(path, ',', Float64; skipstart=1)

function check_report(fit, name, scenarios, labels)
    for (case, tiers) in scenarios
        link_residual = case == "none" ? "none" : "auto"
        obtained = extract_Omega(fit; tiers, link_residual, response_names=labels)
        base = joinpath(oracle, "$name-$case")
        target = first(readdlm(base * ".tsv", '\t', Any; header=true))
        notes = readlines(base * ".txt")
        @test join(obtained.tiers_used, ",") == first(notes)
        @test obtained.note == notes[2:end]
        @test obtained.Omega.rownames == labels == target[1:length(labels), 1]
        @test collect(obtained.Omega.colnames) == labels == target[1:length(labels):end, 2]
        @test maximum(abs, vec(Matrix(obtained.Omega)) - Float64.(target[:, 3])) < 3e-5
        for (actual, expected) in zip(obtained.R_Omega, target[:, 4])
            if expected == "NA"
                @test ismissing(actual)
            else
                @test actual ≈ Float64(expected) atol=3e-5 rtol=0
            end
        end
        if case == "none"
            @test !hasproperty(obtained, :residual_split)
        else
            @test obtained.residual_split.trait == labels
            @test all(iszero, obtained.residual_split.sigma2_total)
        end
    end
end

@testset "Pinned R structured response covariance" begin
    raw, head = read_table(joinpath(data_dir, "wide.csv"))
    wide = NamedTuple{Tuple(Symbol.(vec(head)))}((
        Int.(raw[:,1]), String.(raw[:,2]), Float64.(raw[:,3]),
        (Float64.(raw[:,j]) for j in 4:size(raw,2))...,
    ))
    K, header = readdlm(joinpath(data_dir, "kernel.csv"), ',', Float64; header=true)
    kernel_labels = String.(vec(header))
    scenarios = ["auto"=>nothing, "phy"=>"phy", "cross"=>"cross", "B"=>"B", "W"=>"W",
                 "repeat"=>["cross", "phy", "cross"], "none"=>"cross"]
    for (name, term) in (
        "latent"=>:(kernel_latent(cluster,K,d=2,name="cross")),
        "dependent"=>:(kernel_dep(cluster,K,name="cross")),
        "independent"=>:(kernel_indep(cluster,K,name="cross",rho=0.55)),
    )
        fit = gllvm(:(responses(a,b,c,d) ~ 1+shared(x)+$term), wide;
                    unit=:unit, kernel_env=(; K), kernel_labels, g_tol=1e-8, iterations=2000)
        @test fit.converged
        expected_loglik = readdlm(joinpath(oracle, "$name-fit.tsv"), Float64; skipstart=1)[1]
        @test fit.loglik ≈ expected_loglik atol=1e-6 rtol=0
        check_report(fit, name, scenarios, ["a","b","c","d"])
        @test_throws ArgumentError extract_Omega(fit; tiers="absent")
    end

    Y = read_numeric(joinpath(oracle, "phy-y.csv"))
    provider = read_numeric(joinpath(oracle, "phy-K.csv"))
    units = ["u" * lpad(string(i), 2, '0') for i in axes(Y, 2)]
    phy = fit_phylo_latent_gllvm(Y, units; vcv=provider, tip_labels=units, g_tol=1e-7)
    @test phy.converged
    expected_loglik = readdlm(joinpath(oracle, "phy-fit.tsv"), Float64; skipstart=1)[1]
    @test phy.loglik ≈ expected_loglik atol=1e-6 rtol=0
    check_report(phy, "phy",
        ["auto"=>nothing, "phy"=>"phy", "B"=>"B", "W"=>"W", "repeat"=>["phy","W","phy"]],
        ["c","a","b"])
end
