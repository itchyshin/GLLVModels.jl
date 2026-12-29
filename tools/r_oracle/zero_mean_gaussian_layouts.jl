using GLLVModels, Test, DelimitedFiles

output = only(ARGS)
path = joinpath(pkgdir(GLLVModels), "docs", "src", "working-with-a-fit.md")
blocks = collect(eachmatch(r"(?ms)^```julia\n(.*?)^```[ \t]*$", read(path, String)))
for block in blocks[1:2]
    include_string(Main, only(block.captures), path)
end

@testset "Working with a fitted model: exact introductory code" begin
    for table_fit in (fit_wide, fit_long)
        @test nobs(table_fit) == length(Y)
        @test isempty(coef(table_fit))
        @test loglikelihood(table_fit) ≈ loglikelihood(fit) atol=1e-9 rtol=0
        @test fitted(table_fit) ≈ fitted(fit, Y) atol=1e-9 rtol=0
        @test residuals(table_fit; type=:pearson) ≈ residuals(fit, Y; type=:pearson) atol=1e-9 rtol=0
    end
end
writedlm(joinpath(output, "Y.tsv"), permutedims(Y), '\t')
writedlm(joinpath(output, "Julia.tsv"),
         [loglikelihood(fit); vec(sigma_y_site(fit)); vec(fitted(fit, Y))], '\t')
