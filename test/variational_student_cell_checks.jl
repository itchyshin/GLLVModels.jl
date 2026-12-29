using GLLVModels, Test, ForwardDiff

student_node(y, η, logscale, logdf) =
    GLLVModels._va_student_node(y, η, logscale, GLLVModels._va_student_shape(logdf))

function va_student_reference(y, η, a, d)
    δ=exp(d)
    ν=1+δ
    σ=exp(a)
    r=(y-η)/σ
    r2=r^2
    u=log1p(r2/ν)
    lc=GLLVModels.loggamma((ν+1)/2)-GLLVModels.loggamma(ν/2)-log(ν*big(π))/2
    value=lc-a-(ν+1)*u/2
    m=(ν+1)*r/(σ*(ν+r2))
    s=-1+(ν+1)*r2/(ν+r2)
    f=δ/2*(GLLVModels.digamma((ν+1)/2)-GLLVModels.digamma(ν/2)-1/ν-u+(ν+1)*r2/(ν*(ν+r2)))
    return value,m,s,f
end
@testset "Student-t scale and degree-of-freedom scores near the Gaussian limit" begin
    setprecision(BigFloat,512) do
        for ν in (1.1,4.5,49.9,50.1,1e5,1e12,1e50), y in (0.1,1.0,1e-80,1e30), a in (-1.0,5.0)
            logdf=log(ν-1)
            observed=student_node(y,0.0,a,logdf)
            expected=Float64.(va_student_reference(BigFloat(y),big(0.0),BigFloat(a),BigFloat(logdf)))
            @test collect(observed[1:3]) ≈ collect(expected[1:3]) rtol=3e-12 atol=3e-12
            @test observed[4] ≈ expected[4] rtol=2e-8 atol=1e-12
            point=[0.0,a,logdf]
            if y != 1e-80
                ad=ForwardDiff.gradient(x -> first(student_node(y,x...)),point)
                @test collect(observed[2:4]) ≈ ad rtol=3e-10 atol=1e-10
            end
        end
    end
end
