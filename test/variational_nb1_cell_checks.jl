using GLLVModels, Test
@testset "NB1 analytic scores against a 256-bit rising product" begin
    GL = GLLVModels
    nodes, weights = GL._gauss_hermite(7)

    function reference(logphi, y, mu, v)
        scale = sqrt(2max(v, big"1e-12"))
        lp = log1p(exp(logphi))
        value = zero(mu)
        for (x,w) in zip(nodes, weights)
            eta = mu + scale*x
            size = exp(eta-logphi)
            rise = sum(log(size+k) for k in 0:(y-1); init=zero(mu))
            node = rise - GL.loggamma(BigFloat(y+1)) + y*(logphi - lp) - size*lp
            value += w*node
        end
        return value/sqrt(big(pi))
    end

    function difference(f, p, i)
        h = big"1e-20"
        a,b = copy(p),copy(p)
        a[i] += h
        b[i] -= h
        return (f(a...) - f(b...))/(2h)
    end

    setprecision(256) do
        for (logphi,y,mu,v) in ((-37.0,0,0.2,0.4),(-31.0,1,0.6,0.22),(-22.0,19,1.8,0.15),
                              (-0.6,0,-30.0,0.1),(1.8,7,-30.0,0.2),(30.0,17,0.1,0.02),
                              (0.3,3,12.0,0.3), (0.2,4,2.3,1e-15), (-750.0,0,0.2,0.3),
                              (-720.0,12,1.1,0.4), (15.0,23,-45.0,0.2), (20.0,23,-700.0,0.2))
            got = GL._va_nb1_cell(logphi, y, mu, v, nodes, weights)
            params = BigFloat[logphi,mu,v]
            f(a,b,c) = reference(a,y,b,c)
            expected = [f(params...); [difference(f,params,i) for i in (2,3,1)]]
            for (a,b) in zip(got,expected)
                @test isapprox(a,b; atol=2e-10,rtol=1e-10)
            end
        end
    end
end
