using DelimitedFiles, GLLVModels, Test
root, out = ARGS
raw = readdlm(joinpath(root, "rendered", "matched-gaussian.csv"), ',', Float64; skipstart = 1)
wide = gllvm(:(responses(a, b, c) ~ 1 + latent(1 | id, d = 1, unique = false)),
              (; id = Int.(raw[:,1]), a = raw[:,2], b = raw[:,3], c = raw[:,4]); unit = :id)
cells = readdlm(joinpath(root, "gaussian-zero-rank-api", "pin", "masked-slope-data.csv"), ',', Any; skipstart = 1)
value = Union{Missing,Float64}[v == "NA" ? missing : Float64(v) for v in cells[:, 3]]
long = (; unit = Int.(cells[:,1]), response = String.(cells[:,2]), value, x = Float64.(cells[:,4]))
masked = gllvm(@formula(value ~ 1 + x), long; K = 0, unit = :unit, response = :response, keep_data = true)

pinned, _ = readdlm(joinpath(out, "r-sanity.csv"), ',', Any; header = true)
@testset "Overlap of pinned R and Julia numerical sanity checks" begin
    for (name, fit, y, X) in (("wide", wide.fit, wide.responses, wide.design),
        ("masked", masked, masked.integration.data.responses, masked.integration.data.design))
        index = only(findall(==(name), pinned[:, 1]))
        report = sanity_multi(fit; y, X)
        diagnose = gllvmTMB_diagnose(fit; y, X)
        @test report == diagnose.sanity
        @test diagnose.pass && isempty(diagnose.boundary_flags)
        @test report.converged && uppercase(string(pinned[index, 2])) == "TRUE"
        @test report.pd_hessian && uppercase(string(pinned[index, 3])) == "TRUE"
        @test report.sdreport_ok && uppercase(string(pinned[index, 4])) == "TRUE"
        @test report.max_gradient < 0.01 && Float64(pinned[index, 5]) < 0.01
        @test abs(report.max_se - Float64(pinned[index, 6])) < 5e-7
        println(name, ": maximum fixed-effect standard error difference = ",
                abs(report.max_se - Float64(pinned[index, 6])))
    end
end
