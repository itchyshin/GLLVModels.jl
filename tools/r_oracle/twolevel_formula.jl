using DelimitedFiles, GLLVModels, LinearAlgebra, Test

pin, candidate, csv = ARGS
read_table(file, delimiter='	') = begin
    vals, header = readdlm(file,delimiter,Any; header=true)
    NamedTuple{Tuple(Symbol.(vec(header)))}(Tuple(eachcol(vals)))
end
wide = read_table(csv,',')
labels = ["a","b","c"]
n = length(wide.unit)
long = (unit=repeat(wide.unit,3),unit_obs=repeat(wide.unit_obs,3),
        response=repeat(labels; inner=n),value=vcat(wide.a,wide.b,wide.c))
wf = :(responses(a,b,c) ~ 1 + latent(1|unit,d=1,unique=true) +
       latent(1|unit_obs,d=1,unique=true))
lf = :(value ~ 0+response + latent(0+response|unit,d=1,unique=true) +
       latent(0+response|unit_obs,d=1,unique=true))
table(path, tag) = read_table(joinpath(path,tag*".tsv"))
sd = only(table(pin,"long-fit").sd)
kwargs = (; unit=:unit,unit_obs=:unit_obs,known_sigma_eps=sd)

function dense_ll(w, B, V)
    p = 3
    Y = Float64.(hcat(w.a,w.b,w.c))'
    masks = [findall(==(unit),w.unit) for unit in unique(w.unit)]
    C = [cholesky(Symmetric(kron(ones(length(idx),length(idx)),B) +
                            kron(Matrix{Float64}(I,length(idx),length(idx)),V))) for idx in masks]
    X = [repeat(Matrix{Float64}(I,p,p),length(idx)) for idx in masks]
    ys = [vec(Y[:,idx]) for idx in masks]
    mu = sum(x'*(c\x) for (x,c) in zip(X,C)) \ sum(x'*(c\y) for (x,c,y) in zip(X,C,ys))
    return sum(zip(X,C,ys)) do (x,c,y)
        e = y-x*mu
        -0.5*(length(y)*log(2pi)+logdet(c)+dot(e,c\e))
    end
end


function compare(fit, layout, data=wide)
    for path in (pin,candidate)
        ref = table(path, "$layout-fit")
        @test loglikelihood(fit) ≈ only(ref.ll) atol=2e-6 rtol=0
        s = only(ref.sd)
        R_B = readdlm(joinpath(path,"$layout-unit-cov.tsv"),Float64)
        R_W = readdlm(joinpath(path,"$layout-unit_obs-cov.tsv"),Float64)
        J_B = Matrix(extract_Sigma_B(fit).Sigma_B)
        J_W = Matrix(extract_Sigma_W(fit).Sigma_W)
        @test dense_ll(data,R_B,R_W+s^2*I) ≈ only(ref.ll) atol=1e-7 rtol=0
        @test dense_ll(data,J_B,J_W+s^2*I) ≈ loglikelihood(fit) atol=1e-9 rtol=0
        @test nobs(fit) == only(ref.nobs)
        @test dof(fit) == only(ref.dof)
        @test dof_residual(fit) == only(ref.nobs)-only(ref.dof)
        @test length(GL.modelframe(fit).unit_obs) == only(ref.nobs)
        X = readdlm(joinpath(path,"$layout-design.tsv"),Float64)
        @test GL.modelmatrix(fit) == X
        for tier in (:unit,:unit_obs)
            covariance = extract_Sigma(fit;level=tier)
            @test covariance.Sigma.rownames == labels
            for (key,matrix) in (("cov",covariance.Sigma),("cor",covariance.R))
                expected = readdlm(joinpath(path,"$layout-$tier-$key.tsv"),Float64)
                # The unbalanced between-unit estimates are from separate optimizers.
                # Their independently profiled objectives still agree within 2e-8.
                tolerance = endswith(layout,"-unbalanced") && tier === :unit ? 2e-5 : 2e-6
                @test maximum(abs, Matrix(matrix)-expected) < tolerance
            end
        end
        pred = predict(fit;format=:table)
        ref_pred = table(path,"$layout-prediction")
        @test pred.unit == ref_pred.unit
        @test pred.response == ref_pred.response
        @test maximum(abs,pred.est-Float64.(ref_pred.fit)) < 2e-6
        @test fitted(fit) == pred.est
        @test maximum(abs,predict(fit;re_form=:zero)-Float64.(ref_pred.fixed)) < 2e-6
    end
end

const GL = GLLVModels
@testset "Replicated Gaussian fits through ordinary gllvm" begin
    w = gllvm(wf,wide;kwargs...)
    l = gllvm(lf,long;kwargs...,response=:response)
    compare(w,"wide")
    compare(l,"long")
    @test nobs(w) == nobs(l) == 432
    @test predict(w;format=:table).unit_obs == repeat(wide.unit_obs;inner=3)
    @test predict(l;format=:table).unit_obs == long.unit_obs
    @test loglikelihood(w) ≈ loglikelihood(l) atol=1e-10 rtol=0
    @test coef(w) == coef(l) == GL.fixef(l)
    @test extract_Sigma_B(w).Sigma_B == extract_Sigma_B(l).Sigma_B
    @test extract_Sigma_W(w).Sigma_W == extract_Sigma_W(l).Sigma_W
    W = Matrix(extract_Sigma_W(w).Sigma_W)
    combined = Matrix(extract_Sigma_W(w;include_observation=true).Sigma_W)
    @test combined ≈ W + sd^2*I atol=1e-12 rtol=0

    reversed = map(reverse,long)
    flipped = gllvm(lf,reversed;kwargs...,response=:response)
    @test predict(flipped;format=:table).unit_obs == reversed.unit_obs
    @test fitted(flipped) == reverse(fitted(l))
    @test Matrix(extract_Sigma_B(flipped).Sigma_B) == Matrix(extract_Sigma_B(l).Sigma_B)
    @test predict(l,(response=["c","b"],);re_form=:zero) == coef(l)[[3,2]]
    @test_throws "re_form = :zero" predict(l,(response=["c","b"],))
    @test_throws ArgumentError predict(l,(response=["absent"],);re_form=:zero)
    unreplicated = merge(wide,(unit=wide.unit_obs,))
    @test_throws "Replicate at least one unit" gllvm(wf,unreplicated;kwargs...)
    parent_mismatch = copy(long.unit)
    parent_mismatch[n+1] = parent_mismatch[end]
    @test_throws "must belong to one unit" gllvm(lf,merge(long,(unit=parent_mismatch,));
        kwargs...,response=:response)
    removed = Set(wide.unit_obs[[3,4,15,45]])
    uw = map(col -> col[findall(id -> !(id in removed),wide.unit_obs)], wide)
    ul = map(col -> col[findall(id -> !(id in removed),long.unit_obs)], long)
    fit_uw = gllvm(wf,uw;kwargs...)
    fit_ul = gllvm(lf,ul;kwargs...,response=:response)
    compare(fit_uw,"wide-unbalanced",uw)
    compare(fit_ul,"long-unbalanced",uw)
    @test nobs(fit_uw) == nobs(fit_ul) == 420
    @test coef(fit_uw) == coef(fit_ul)
    @test abs(loglikelihood(fit_uw)-only(table(pin,"wide-unbalanced-fit").ll)) < 2e-8

    @test_throws "finite positive" gllvm(wf,wide;unit=:unit,unit_obs=:unit_obs,known_sigma_eps=0)
    # This fixed SD exceeds at least one unconstrained unique variance.
    u = gllvm(wf,wide;unit=:unit,unit_obs=:unit_obs)
    @test minimum(u.fit.σ²_W) < .6^2
    hw = gllvm(wf,wide;unit=:unit,unit_obs=:unit_obs,known_sigma_eps=.6)
    hl = gllvm(lf,long;unit=:unit,unit_obs=:unit_obs,response=:response,known_sigma_eps=.6)
    @test hw.fit.converged && hl.fit.converged
    @test all(>=(.6^2),hw.fit.σ²_W)
    @test loglikelihood(hw) < loglikelihood(u)
    compare(hw,"wide-high-sd")
    compare(hl,"long-high-sd")

end

