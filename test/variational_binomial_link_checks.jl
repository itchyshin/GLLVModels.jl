using SpecialFunctions: erfc
@testset "Grouped probit, cloglog and JJ loss and scores" begin
    GL = GLLVModels
    GH = GL._gauss_hermite(7)

    function reference(link, obs, mu, v)
        y,n=obs
        n==0 && return zero(mu)
        f=n-y
        logchoose=GL.loggamma(big(n+1))-GL.loggamma(big(y+1))-GL.loggamma(big(f+1))
        Φ(x)=erfc(-x/sqrt(big(2)))/2
        function node(x)
            if link=="probit"
                a=y==0 ? zero(x) : y*log(Φ(x))
                b=f==0 ? zero(x) : f*log(Φ(-x))
                return a+b
            end
            return y==0 ? zero(x) : y*log(-expm1(-exp(x)))
        end
        scale=sqrt(2max(v,big"1e-12"))
        expected=sum(w*node(mu+scale*x) for (x,w) in zip(GH...))/sqrt(big(pi))
        return logchoose+expected-(link=="cloglog" ? f*exp(mu+v/2) : 0)
    end
    function dp(f, mu, v, i)
        h=big"1e-18"
        d,e=i==1 ? (h,0) : (0,h)
        return (f(mu+d,v+e)-f(mu-d,v-e))/(2h)
    end
    setprecision(256) do
        for link in ("probit","cloglog"),
            (obs,mu,v) in (((0,0),1.0,.2),((0,7),-.2,.2),((7,7),.4,.04),
                           ((2,7),.6,.13),((2,7),.6,9e-7),((3,7),-42.0,.31),
                           ((0,5),8.1,.42),((3,7),-60.0,4e-7))
            f(a,b)=reference(link,obs,a,b)
            m,u=big(mu),big(v)
            marker = link == "probit" ? GL.ProbitLink() : GL.CLogLogLink()
            got = collect(GL._va_link_cell(marker, obs..., mu, v, GH...))
            expected=[f(m,u),dp(f,m,u,1),dp(f,m,u,2)]
            # The pinned probit branch uses a first-order expansion in v.
            atol=link=="probit" && v<=1e-6 ? 2e-6 : 3e-9
            @test isapprox(got,expected;rtol=2e-10,atol)
        end
        for (y,n,μ,v) in ((0,0,0.,0.),(4,7,0.,0.),(0,7,-2.,0.8),(7,7,0.002,8e-8),(3,7,2.4,.29))
            function bound(m,s)
                h = sqrt(m*m + s) / 2
                logchoose = GL.loggamma(big(n+1)) - GL.loggamma(big(y+1)) - GL.loggamma(big(n-y+1))
                return logchoose + (y - n/2)*m - n*log(exp(h) + exp(-h))
            end
            m, d = big(μ), big(v)
            # At xi=0 use a one-sided variance derivative to avoid sqrt of a
            # negative argument in the independent high-precision reference.
            dvar = iszero(μ) && iszero(v) ? -big(n)/8 : dp(bound,m,d,2)
            @test collect(GL._va_jj_cell(y,n,μ,v)) ≈ [bound(m,d),dp(bound,m,d,1),dvar] atol=2e-10
        end
    end
    @test GL._va_cloglog_success(-750.0) == (log(1e-300),0.0)
    @test GL._va_evaluation_family(GL.Binomial(), GL.LogitLink(), :gh) === GL.Binomial()
    for choice in (:auto, "auto", :gh, "gh")
        @test GL._va_evaluation_option(choice) === :gh
    end
end
