using Test, GLLVModels, DelimitedFiles
fixture, reference = ARGS
raw, header = readdlm(fixture, ',', Any; header = true)
num(x) = x == "NA" ? missing : Float64(x)
integer(x) = x == "NA" ? missing : Int(x)
note(x) = x == "NA" ? missing : String(x)
path = GllvmRidgePath(Float64.(raw[:, 1]), String.(raw[:, 2]), num.(raw[:, 3]),
                     num.(raw[:, 4]), num.(raw[:, 5]), integer.(raw[:, 6]), note.(raw[:, 7]))
rendered = sprint(show, MIME"text/plain"(), path)
lines(text) = split(chomp(text), '\n')
classifications(text) = begin
    rows = lines(text)
    i = findfirst(r -> startswith(r, "Per-trait classification"), rows)
    strip.(rows[i+1:end])
end
expected = read(reference, String)
@testset "Actual loaded Julia ridge display against native R" begin
    @test split(lines(rendered)[2]) == split(lines(expected)[2]) == vec(header)
    @test classifications(rendered) == classifications(expected)
    @test occursin("Controlled failure", rendered)
    @test sprint(show, path) == "GllvmRidgePath(9 rows, 3 traits)"
    @test getproperty.(GLLVModels.ridge_path_verdict(path), :mode) == ["boundary", "elasticity", "none"]
end
