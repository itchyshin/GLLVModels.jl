using DelimitedFiles, GLLVModels, LinearAlgebra, Test
const GL = GLLVModels

function read_table(path,delimiter='\t')
    data, head = readdlm(path,delimiter,Any;header=true)
    return NamedTuple{Tuple(Symbol.(vec(head)))}(Tuple(collect.(eachcol(data))))
end
read_scores(table,rank) = hcat((Float64.(table[Symbol("LV",j)]) for j in 1:rank)...)

function reference_point(fit, B, W, vb, vw, sd, fixed)
    vw = vw .+ sd^2
    core = GL.TwoLevelFit(B,vb,W,vw,B*B'+Diagonal(vb),W*W'+Diagonal(vw),
                         fit.fit.nindiv,loglikelihood(fit),true,0)
    Y, units, groups, _ = GL._twolevel_formula_cells(
        fit.frame,fit.measured_key,fit.unit_key,fit.record_key,fit.response_key,fit.response_names)
    means = Float64.(fixed.mean)
    conditional = copy(Y)
    between = Dict{eltype(units),Vector{Float64}}()
    for ids in groups
        residuals = view(Y,:,ids) .- means
        parent = core.Σ_B * ((core.Σ_B+core.Σ_W/length(ids)) \ (sum(residuals;dims=2)[:]/length(ids)))
        between[units[first(ids)]] = parent
        conditional[:,ids] .-= sd^2 .* (core.Σ_W \ (residuals .- parent))
    end
    return GL._FormulaTwoLevelFit(core,fit.formula,fit.frame,fit.response_names,
        fit.unit_key,fit.record_key,fit.response_key,fit.measured_key,fit.cells,
        means,vec(conditional),between,sd^2)
end

function formula_fits(data, labels, rank, sd)
    term(x,key) = Expr(:call,:latent,Expr(:parameters,Expr(:kw,:d,rank),
                 Expr(:kw,:unique,true)),Expr(:call,:|,x,key))
    lhs = Expr(:call,:responses,labels...)
    wf = Expr(:call,:~,lhs,Expr(:call,:+,1,term(1,:unit),term(1,:unit_obs)))
    x = :(0+response)
    lf = Expr(:call,:~,:value,Expr(:call,:+,0,:response,term(x,:unit),term(x,:unit_obs)))
    n = length(data.unit)
    long = (; unit=repeat(data.unit,length(labels)),unit_obs=repeat(data.unit_obs,length(labels)),
            response=repeat(collect(string.(labels));inner=n),value=vcat((data[k] for k in labels)...))
    args = (; unit=:unit,unit_obs=:unit_obs,known_sigma_eps=sd)
    return (wide=gllvm(wf,data;args...),long=gllvm(lf,long;args...,response=:response))
end

if abspath(PROGRAM_FILE) == abspath(@__FILE__)
    pin, candidates... = ARGS
    @testset "Replicated Gaussian ordination through the ordinary API" begin
        for dir in (pin,candidates...), rank in 1:2
            fixture = "$rank-data.tsv"
            @test read(joinpath(pin,fixture)) == read(joinpath(dir,fixture))
            data = read_table(joinpath(dir,fixture))
            labels = collect(filter(k -> !(k in (:unit,:unit_obs)),keys(data)))
            load(layout,name) = read_table(joinpath(dir,"$rank-$layout-$name.tsv"))
            sd = only(load(:wide,"fit").sd)
            fits = formula_fits(data,labels,rank,sd)
            for (layout,fit) in pairs(fits)
                @testset "$rank axes $layout $dir" begin
                    B = read_scores(load(layout,"unit-loadings"),rank)
                    W = read_scores(load(layout,"unit_obs-loadings"),rank)
                    unique_sd = load(layout,"unique")
                    vb = Float64.(unique_sd.Bsd).^2
                    vw = Float64.(unique_sd.Wsd).^2
                    rf = reference_point(fit,B,W,vb,vw,sd,load(layout,"fixed"))

                    @test abs(loglikelihood(fit)-only(load(layout,"fit").ll)) < 1e-6
                    for (tier,loading) in ((:unit,B),(:unit_obs,W))
                        score_ref = load(layout,"$tier-scores")
                        order = score_ref.key
                        opts = (; level=tier,level_order=order,loading_signs=sign.(diag(loading)))
                        expected = read_scores(score_ref,rank)
                        ord = extract_ordination(rf;opts...)
                        @test ord.row_id == string.(order)
                        @test ord.scores.colnames == Tuple("LV$j" for j in 1:rank)
                        @test ord.loadings.rownames == string.(labels)
                        @test Matrix(ord.loadings) ≈ loading atol=1e-14 rtol=0
                        @test maximum(abs, Matrix(ord.scores)-expected) < 2e-9
                        @test extract_loadings(rf;level=tier,loading_signs=opts.loading_signs) == ord.loadings
                        @test getLoadings(rf;level=tier,loading_signs=opts.loading_signs) == ord.loadings
                        @test Matrix(getLV(rf;opts...)) == Matrix(ord.scores)
                        @test extract_latent_scores(rf;opts...) == Matrix(ord.scores)
                        @test all(iszero,extract_ordination(rf;opts...,component=:mean).scores)
                        if rank == 1
                            fit_scores = getLV(fit;opts...,se=true)
                            se = read_scores(load(layout,"$tier-se"),rank)
                            @test maximum(abs,Matrix(getLV(rf;opts...,se=true).se)-se) < 2e-6
                            @test maximum(abs,Matrix(fit_scores.scores)-expected) < 1.2e-4
                            @test maximum(abs,Matrix(fit_scores.se)-se) < 8e-5
                        else
                            native = extract_ordination(fit;opts...)
                            @test size(native.scores) == size(expected)
                            @test size(native.loadings) == size(loading)
                            @test all(isfinite,native.scores)
                            covariance = Matrix(extract_Sigma(fit;level=tier).Sigma)
                            ref_covariance = Matrix(extract_Sigma(rf;level=tier).Sigma)
                            @test maximum(abs,covariance-ref_covariance) < 4e-5
                            @test maximum(abs,Matrix(native.scores)*Matrix(native.loadings)'-
                                              expected*loading') < 5e-5
                            for rotation in (:varimax,:promax)
                                S = Matrix(getLV(rf;opts...,rotate=rotation))
                                L = Matrix(getLoadings(rf;level=tier,loading_signs=opts.loading_signs,
                                                       rotate=rotation))
                                rS = read_scores(load(layout,"$tier-$rotation-scores"),rank)
                                rL = read_scores(load(layout,"$tier-$rotation-loadings"),rank)
                                @test maximum(abs,S*L'-rS*rL') < 3e-6
                                @test maximum(abs,L-rL) < 1e-6
                                @test maximum(abs,S-rS) < 3e-6
                                jS = Matrix(getLV(fit;opts...,rotate=rotation))
                                jL = Matrix(getLoadings(fit;level=tier,loading_signs=opts.loading_signs,
                                                        rotate=rotation))
                                @test jS*jL' ≈ Matrix(native.scores)*Matrix(native.loadings)' atol=1e-11 rtol=0
                            end
                            @test_throws ArgumentError getLV(rf;opts...,rotate=:varimax,se=true)
                        end
                    end
                end
            end
        end
    end
end
