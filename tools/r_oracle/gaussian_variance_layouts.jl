# Run after the paired Gaussian variance guide. ARGS[3:4] are the pinned
# R communality and residual tables printed by the matching guide.
@testset "Named variance reports on a retained long Gaussian fit" begin
    rs, _ = readdlm(ARGS[4], '\t', Any; header=true)
    @test split.trait == ["c", "a", "b"] == rs[1:3,2]
    @test split_long.trait == ["a", "b", "c"]
    @test sort(split_long.trait) == sort(rs[4:6,2])
    for report in (split, split_long)
        @test all(iszero, report.sigma2_d)
        @test all(iszero, report.sigma2_e)
        @test all(iszero, report.sigma2_total)
    end
    @test all(iszero, rs[:,3:5])
    oracle, _ = readdlm(ARGS[3], '\t', Any; header=true)
    @test communalities_long.names == communalities.names == oracle[:,1]
    @test collect(communalities_long) ≈ collect(communalities) atol=5e-6 rtol=0
    @test collect(communalities_long) ≈ Float64.(oracle[:,3]) atol=5e-5 rtol=0

    shared = extract_Sigma(long_fit; part=:shared).Sigma
    total = extract_Sigma(long_fit; part=:total).Sigma
    @test collect(communalities_long) ≈ diag(shared) ./ diag(total) atol=1e-12 rtol=0
    @test maximum(communalities_long) - minimum(communalities_long) > 0.1
    @test extract_communality(long_fit; level=:unit_obs) === nothing
    @test extract_communality(long_fit; level=:phy) === nothing
    @test_throws ArgumentError extract_communality(long_fit; ci=true)
    @test_throws ArgumentError extract_communality(long_fit; link_residual=:unsupported)
    @test_throws ArgumentError extract_residual_split(long_fit; rule=:unsupported)
    @test_throws ArgumentError extract_residual_split(long_fit; response_names=["a"])
    labels = ["first", "second", "third", "fourth"]
    @test extract_residual_split(long_fit; response_names=labels).trait == labels
    @test extract_communality(long_fit; response_names=labels).names == labels

    @test_throws ArgumentError gllvm(
        @formula(value ~ 1), long; unit=:unit, response=:response,
        K=0, pervar=true, fixed_residual_sd, keep_data=true,
    )
end
