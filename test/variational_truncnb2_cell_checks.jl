using GLLVModels, ForwardDiff, Test

function truncnb2_node_reference(y, a, η)
    r = exp(a)
    ratio = exp(η-a)
    sp = log1p(ratio)
    p = ratio/(1+ratio)
    c = r*sp
    rise = sum(k -> log1p(k/r),0:y-1)
    drise = sum(k -> -k/(r+k),0:y-1)
    correction = inv(expm1(c))
    return (rise - GLLVModels.loggamma(BigFloat(y)+1) + y*η - (y+r)*sp - log(-expm1(-c)),
            y - (y+r)*p - r*p*correction,
            drise + (y+r)*p - c - (c-r*p)*correction)
end

@testset "Zero-truncated NB2 scores across both mean limits" begin
    setprecision(BigFloat, 512) do
        for r in (0.2, 3.0, 50.1, 1e12, 1e20), η in (-1000.0, -35.0, -9.0, -1.0, 0.3, 3.5), y in (1, 5, 40)
            a = log(r)
            rise, drise = GLLVModels._va_nb2_logrise(a, exp(a), y)
            logfactorial = GLLVModels.loggamma(float(y)+1)
            fitted = GLLVModels._va_truncnb2_node(y, a, η, rise, drise, logfactorial)
            exact = truncnb2_node_reference(y, BigFloat(a), BigFloat(η))
            @test collect(fitted) ≈ Float64.(collect(exact)) rtol=3e-10 atol=3e-10
            function val(z)
                shift, slope = GLLVModels._va_nb2_logrise(z[1], exp(z[1]), y)
                return first(GLLVModels._va_truncnb2_node(y, z[1], z[2], shift, slope, logfactorial))
            end
            @test [fitted[3], fitted[2]] ≈ ForwardDiff.gradient(val, [a, η]) rtol=3e-10 atol=3e-10
        end
    end
end
