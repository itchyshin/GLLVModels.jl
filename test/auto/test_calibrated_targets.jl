using Test, GLLVModels, LinearAlgebra

@testset "exact structured variance and repeatability nulls" begin
    d = (; q=1,m=4,noise=[0.,.1,.1,.1])
    W = reshape(collect(1.:24.) ./ 24,6,4)
    for target in (:variance,:repeatability), x in (0.,.25,1.), j in 1:2
        GLLVModels._target_check_candidate(target,x,d.noise[j]) || continue
        mapped = first(GLLVModels._target_map(d,W,target,x,j))
        P,Q = GLLVModels.GaussianQuartet._cc_blocks(d,mapped)
        @test GLLVModels._target_value(d,mapped,target,j) ≈ x atol=1e-13
        if x==0
            @test P[j,j] == 0
        end
        if target==:repeatability && x==1
            @test Q[j,j] == 0
        end
    end
    @test !GLLVModels._target_check_candidate(:repeatability,1.,.1)
end

@testset "zero denominators" begin
    d = (;q=1,m=4,noise=zeros(4))
    W = zeros(6,4)
    @test GLLVModels._target_value(d,W,:variance,1) == 0
    @test isnan(GLLVModels._target_value(d,W,:repeatability,1))
    @test isnan(GLLVModels._target_value(d,W,:correlation,1,2))
    @test_throws ArgumentError calibrated_confset(nothing,nothing,nothing,nothing,1;
                                                  ranks=(1,1),target=:variance)
end

@testset "exact structured correlation nulls" begin
    for rank in 1:3, rho in (-1.,-.47,0.,.47,1.)
        d = (;q=1,m=rank+2,noise=fill(.1,4))
        W = reshape(collect(1.:4(rank+4))./16,rank+4,4)
        mapped,pullback = GLLVModels._target_map(d,W,:correlation,rho,1,2)
        @test GLLVModels._target_value(d,mapped,:correlation,1,2) ≈ rho atol=1e-13
        G = reshape(sin.(1:length(W)),size(W))
        objective(w) = sum(first(GLLVModels._target_map(d,w,:correlation,rho,1,2)).*G)
        g = pullback(G)
        for k in eachindex(W)
            step = zero(W)
            step[k] = 1e-6
            @test (objective(W+step)-objective(W-step))/2e-6 ≈ g[k] atol=1e-8
        end
    end
end
