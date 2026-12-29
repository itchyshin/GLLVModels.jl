using GLLVModels, DelimitedFiles, Random, Test

path = only(ARGS)
read_case(name; header=false) = readdlm(joinpath(path, name * ".tsv"), '\t', Any; header)
K = Float64.(read_case("kernel"))
formula = :(value ~ 0 + response + phylo_latent(cluster, d=1, vcv=K, unique=true) +
            indep(0 + response | cluster))

@testset "Ordinary Gaussian two-Psi diagnostics" begin
    for (mode, compare) in (("indep", compare_indep_vs_two_psi), ("dep", compare_dep_vs_two_psi))
        rows = read_case(mode * "-data")
        data = (; unit=String.(rows[:,1]), response=String.(rows[:,2]),
                  cluster=String.(rows[:,3]), value=Float64.(rows[:,4]))
        diagonal = mode == "indep"
        fit = gllvm(formula,data; unit=diagonal ? :unit : :cluster,
                    kernel_env=(; K),sigma_eps_fixed=diagonal ? nothing : .3)
        result = compare(fit)
        @test fit.converged && result.alt_fit.converged
        @test result.flag && result.threshold == .1
        p = length(fit.prediction_frame.responses)
        q = length(fit.beta)
        loading_count = p
        sds = exp.(fit.parameters[q + loading_count .+ (1:p)])
        r_sds = Float64.(read_case(mode * "-joint-phy-sd"))
        @test minimum(sds) / maximum(sds) < 1e-3
        @test minimum(r_sds) / maximum(r_sds) >= 1e-3
        @test result.boundary.joint == ["near_zero_sd_phy_diag"]
        @test isempty(result.boundary.alt)
        @test all(result.agreement.flag)
        @test GLLVModels.Tables.istable(typeof(result.agreement))
        agreement, headings = read_case(mode * "-agreement"; header=true)
        @test string.(collect(keys(result.agreement))) == vec(headings)
        @test result.agreement.component == agreement[:,1]
        for (i, key) in enumerate(Symbol.(headings[1,2:4]))
            @test result.agreement[key] ≈ Float64.(agreement[:,i+1]) atol=1e-5 rtol=0
        end
        lrt, fields = read_case(mode * "-lrt"; header=true)
        @test string.(collect(keys(result.lrt))) == vec(fields)
        @test collect(only.(values(result.lrt))) ≈ Float64.(vec(lrt)) atol=1e-5 rtol=0
        covariance, _ = read_case(mode * "-covariance"; header=true)
        for (row, column, value, side, component) in eachrow(covariance)
            part = side == "joint" ? result.joint : result[Symbol(mode)]
            vector_or_matrix = part[Symbol(component)]
            estimate = diagonal ? vector_or_matrix[row] : vector_or_matrix[row,column]
            @test estimate ≈ value atol=1e-5 rtol=0
        end
        if diagonal
            @test_throws ArgumentError compare_dep_vs_two_psi(fit)
            @test_throws ArgumentError compare(fit; threshold=-1)
            for source_metadata in ((; kind=:animal, rho=1.), (; kind=:phylo, rho=.5))
                frame = (; fit.prediction_frame..., source_metadata)
                other = GLLVModels._with_source_prediction_frame(fit,frame)
                @test_throws ArgumentError compare(other)
            end
        else
            @test fit.sigma_eps == result.alt_fit.sigma_eps == .3
            @test result.joint.trait_names == ["first", "second", "third"]
        end
        @test result.alt_fit.mean_design == fit.mean_design
        @test result.alt_fit.prediction_frame.responses == ["first", "second", "third"]
    end
    y = reshape([0.7, 0.5, 0.4], :, 1) * randn(MersenneTwister(71), 1, 100) +
        0.4 * randn(MersenneTwister(72), 3, 100)
    native = fit_gaussian_gllvm(y; K=1)
    old_diagonal = @test_deprecated compare_indep_vs_two_psi(native,native,100)
    old_full = @test_deprecated compare_dep_vs_two_psi(native,native,100)
    @test old_diagonal == compare_fits_indep_vs_two_psi(native,native,100)
    @test old_full == compare_fits_dep_vs_two_psi(native,native,100)
end
