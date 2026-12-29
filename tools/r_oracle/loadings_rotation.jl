using GLLVModels, DelimitedFiles, LinearAlgebra, Test

wide_path, gaussian_path, oracle = ARGS
raw, header = readdlm(wide_path, ',', Any; header=true)
wide = NamedTuple{Tuple(Symbol.(vec(header)))}((
    Int.(raw[:,1]), String.(raw[:,2]), (Float64.(raw[:,j]) for j in 3:size(raw,2))...,
))
raw, header = readdlm(gaussian_path, ',', Float64; header=true)
parsed_gaussian = NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(eachcol(raw)))
gaussian = merge(parsed_gaussian,(; id=Int.(parsed_gaussian.id)))
scenarios = (
    "none"=>(;method="none"),
    "varimax"=>(;method="varimax"),
    "promax"=>(;method="promax"),
    "partial"=>(;method="varimax",anchor_traits=["c"]),
    "missing"=>(;method="promax",anchor_traits=[missing,"d"]),
    "unordered"=>(;method="varimax",order_axes=false,sign_anchor="none"),
)

function check_rotation(fit, name, cases)
    ll = parse(Float64,only(readlines(joinpath(oracle,"$name-ll.txt"))))
    @test fit.fit.converged
    @test loglikelihood(fit) ≈ ll atol=1e-6 rtol=0
    raw = rotate_loadings(fit;method="none")
    for (key, options) in cases
        rotated = rotate_loadings(fit; options...)
        @test Matrix(rotated.Lambda) * Matrix(rotated.scores)' ≈ Matrix(raw.Lambda) * Matrix(raw.scores)' atol=1e-10
        @test rotated.Lambda.rownames == fit.traits
        @test rotated.scores.rownames == string.(fit.units)
        score_reference, score_header = readdlm(joinpath(oracle, "$name-$key-scores.tsv"),'\t',Any;header=true)
        idx = Int.(indexin(string.(fit.units),string.(score_reference[:,1])))
        @test collect(rotated.scores.colnames) == vec(score_header)[2:end]
        @test Matrix(rotated.scores) ≈ Float64.(score_reference[idx,2:end]) atol=3e-5 rtol=0
        for scale in ("raw","standardized")
            table = extract_rotated_loadings_table(fit; options..., loading_scale=scale)
            reference, columns = readdlm(joinpath(oracle,"$name-$key-$scale.tsv"),'\t',Any;header=true)
            @test collect(keys(table)) == Symbol.(vec(columns))
            for (j, column) in enumerate(keys(table))
                expected = reference[:,j]
                actual = table[j]
                if column in (:loading, :abs_loading, :axis_variance, :axis_share)
                    @test actual ≈ Float64.(expected) atol=3e-5 rtol=0
                elseif column === :order_axes
                    @test actual == (expected .== "TRUE")
                elseif column === :anchor_trait
                    @test isequal(actual, [x == "NA" ? missing : x for x in expected])
                else
                    @test actual == expected
                end
            end
        end
    end
end

@testset "Pinned R named Gaussian loadings rotation" begin
    fit = gllvm(:(responses(d,b,a,c) ~ 1+latent(1|unit,d=2,unique=false)),wide;unit=:unit)
    check_rotation(fit,"rank2",scenarios)
    rank_one = gllvm(:(responses(c,a,b) ~ 1+latent(1|id,d=1,unique=true)),gaussian;unit=:id)
    check_rotation(rank_one,"rank1",(
        "none"=>(;method="none"),"named"=>(;method="varimax",anchor_traits=["a"]),
    ))
    native = rotate_loadings(fit.fit,fit.responses; X=fit.design,method=:none)
    @test native.anchor_traits isa Vector{Int}
    @test_throws ArgumentError rotate_loadings(fit.fit,fit.responses; X=fit.design,anchor_traits=[1])
    @test_throws ArgumentError rotate_loadings(fit;anchor_traits=["unknown"],method="none")
    @test_throws ArgumentError rotate_loadings(fit;anchor_traits=["a","b","c"])
    @test_throws ArgumentError rotate_loadings(fit;level="unit_obs")
end
