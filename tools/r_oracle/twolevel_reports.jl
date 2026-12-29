include("twolevel_ordination.jl")
table_matrix(table) = hcat((Float64.(col) for col in values(table))...)
column(rows,key) = map(row -> getproperty(row,key),rows)

@testset "Replicated Gaussian variance and score covariance reports" begin
    for dir in ARGS, scenario in ("interior","boundary","rank2")
        data = read_table(joinpath(dir,"$scenario-data.tsv"))
        labels = collect(filter(k -> !(k in (:unit,:unit_obs)),keys(data)))
        rank = scenario=="rank2" ? 2 : 1
        report(layout, name) = read_table(joinpath(dir,"$scenario-$layout-$name.tsv"))
        sd = only(report(:wide,"fit").sd)
        fits = formula_fits(data,labels,rank,sd)
        for (layout,fit) in pairs(fits)
            @testset "$scenario $layout $dir" begin
                B = read_scores(report(layout,"unit-loadings"),rank)
                W = read_scores(report(layout,"unit_obs-loadings"),rank)
                ps = report(layout,"unique")
                fixed = report(layout,"fixed")
                ref = reference_point(fit,B,W,Float64.(ps.Bsd).^2,Float64.(ps.Wsd).^2,sd,fixed)
                named = GL.VP(ref)
                vp = report(layout,"vp")
                @test Symbol.(named.colnames) == keys(vp)
                @test named.rownames == string.(labels)
                @test maximum(abs,Matrix(named)-table_matrix(vp)) < 1e-12
                @test maximum(abs,Matrix(GL.VP(fit))-table_matrix(vp)) < 2e-4
                @test maximum(abs,extract_ICC_site(fit)-Float64.(report(layout,"icc").R)) < 3e-4
                @test maximum(abs,Matrix(extract_Omega(fit).Omega)-table_matrix(report(layout,"omega"))) < 8e-4
                @test maximum(abs,extract_residual_split(fit).sigma2_e-Float64.(report(layout,"residual").sigma2_e)) < 8e-4

                prop = extract_proportions(ref)
                rp = report(layout,"proportions-long")
                @test prop.trait == rp.trait
                @test prop.component == rp.component
                @test maximum(abs,prop.variance-Float64.(rp.variance)) < 1e-12
                @test maximum(abs,prop.proportion-Float64.(rp.proportion)) < 1e-12
                wp = extract_proportions(ref;format=:wide,link_residual=:none)
                wr = report(layout,"proportions-wide")
                @test keys(wp) == keys(wr)
                @test wp.trait == wr.trait
                for key in keys(wp)[2:end]
                    @test maximum(abs,wp[key]-Float64.(wr[key])) < 1e-12
                end
                split = extract_residual_split(ref)
                expected = report(layout,"residual")
                @test split.trait == expected.trait
                @test split.sigma2_d == expected.sigma2_d
                @test maximum(abs,split.sigma2_e-Float64.(expected.sigma2_e)) < 1e-12
                @test split.sigma2_total == split.sigma2_e

                omega = extract_Omega(ref)
                @test Matrix(omega.Omega) ≈ table_matrix(report(layout,"omega")) atol=1e-12 rtol=0
                @test omega.Omega.rownames == named.rownames
                @test omega.residual_split == split
                one = extract_Omega(ref;tiers=:W,link_residual=:none)
                @test Matrix(one.Omega) ≈ table_matrix(report(layout,"omega-within")) atol=1e-12 rtol=0
                @test !haskey(one,:residual_split)
                @test maximum(abs,extract_ICC_site(ref)-Float64.(report(layout,"icc").R)) < 1e-12
                for (tier,loading) in ((:unit,B),(:unit_obs,W))
                    @test maximum(abs,extract_communality(ref;level=tier)-
                                      Float64.(report(layout,"$tier-communality").c2)) < 1e-12
                    if scenario=="interior"
                        estimates = extract_communality(ref;level=tier,ci=true)
                        interval = report(layout,"$tier-ci")
                        @test column(estimates,:trait) == interval.trait
                        for key in (:c2,:lower,:upper)
                            @test maximum(abs,column(estimates,key)-Float64.(interval[key])) < 2e-6
                        end
                    elseif scenario=="rank2"
                        expected_cov = report(layout,"$tier-score-covariance")
                        options = (; level=tier,level_order=expected_cov.key,loading_signs=sign.(diag(loading)))
                        ord = ordination_uncertainty(ref;options...)
                        wanted = reshape(permutedims(table_matrix(NamedTuple{keys(expected_cov)[2:end]}(
                                         values(expected_cov)[2:end]))),rank,rank,:)
                        @test ord.scores.rownames == expected_cov.key
                        @test maximum(abs,ord.cov-wanted) < 8e-6
                        @test ord.se ≈ getLV(ref;se=true,options...).se atol=1e-12 rtol=0
                        conditional = ordination_uncertainty(ref;options...,parm_uncertainty=false)
                        @test maximum(abs,conditional.cov-ord.cov) > 1e-3
                        @test all(i -> issymmetric(view(ord.cov,:,:,i)),axes(ord.cov,3))
                    end
                end
                if scenario=="interior"
                    intervals = extract_repeatability(ref)
                    target = report(layout,"repeatability")
                    @test column(intervals,:trait) == target.trait
                    for key in (:R,:lower,:upper)
                        @test maximum(abs,column(intervals,key)-Float64.(target[key])) < 2e-6
                    end
                end
            end
        end
    end
end
