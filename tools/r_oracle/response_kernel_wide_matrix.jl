using GLLVModels, DelimitedFiles, LinearAlgebra, Test

out = only(ARGS)
read_matrix(file) = first(readdlm(file, ',', Float64; header = true))
K, supplied = readdlm(joinpath(out, "kernel.csv"), ',', Float64; header = true)
labels = String.(vec(supplied))

@testset "Pinned R response metadata design into Julia likelihood" begin
    for layout in ("interleaved", "contiguous")
        source = joinpath(out, "wide-reference-" * layout)
        wide, heading = readdlm(joinpath(source, "wide.csv"), ',', Float64; header = true)
        metadata = first(readdlm(joinpath(source, "metadata.csv"), ',', String; header = true))
        @test labels == String.(vec(heading))[3:end] == metadata[:, 1]
        x = wide[:, 2]
        Y = wide[:, 3:end]
        n, p = size(Y)
        pathways = metadata[:, 2]
        groups = sort(unique(pathways))
        groups_long = repeat(pathways; inner = n)
        basis = [Float64(pathway == g) for pathway in groups_long, g in groups]
        X = hcat(basis, basis .* repeat(x, p))
        Z = hcat(ones(n), x)
        names = ["pathway" .* groups; "pathway" .* groups .* ":x"]
        for diagonal in (false, true), estimate in (false, true)
            key = (diagonal ? "diagonal" : "full") * (estimate ? "-estimated" : "-fixed")
            design, reference_names = readdlm(joinpath(source, key * "-design.csv"), ',', Float64; header = true)
            @test X == design
            @test names == vec(reference_names)
            formula = diagonal ? :(1 + x || response) : :(1 + x | response)
            term = kernel_coef(formula, K; rho = estimate ? nothing : 0.58)
            fit = GLLVModels._fit_response_kernel(Y, X, names, Z, K, labels, term;
                                                  g_tol = 1e-7, iterations = 500)
            oracle = vec(read_matrix(joinpath(source, key * "-fit.csv")))
            reference = read_matrix(joinpath(source, key * "-basis-covariance.csv"))
            @test loglikelihood(fit) ≈ oracle[1] atol = 1e-6
            @test fit.rho ≈ oracle[2] atol = 2e-5
            @test fit.Sigma ≈ reference atol = 2e-5
            println(layout, " ", key, " likelihood delta=", abs(loglikelihood(fit) - oracle[1]),
                    " rho=", fit.rho, " gradient=", fit.gradient_norm)
        end
    end
end
