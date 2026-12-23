using Test
using GLLVModels

# add_utm_columns implements the WGS84 UTM projection only (EPSG 32601 to 32660
# north, 32701 to 32760 south). Any other `utm_crs` was read as zone
# `epsg % 100` in the southern hemisphere: NAD83 UTM 10N (26910) came back with
# the northing 10 000 km off, and 3857, 4326 or 110 gave coordinates in an
# unrelated zone, all without an error. R's add_utm_columns() passes the code to
# sf::st_transform(), which projects to the requested system.
@testset "add_utm_columns refuses a utm_crs it does not implement" begin
    ll = (longitude = [-123.1], latitude = [49.2])
    for bad in (26910, 3857, 4326, 110, 32600, 32661, 32700, 32761, 32810, -32610)
        err = try
            add_utm_columns(ll; utm_crs = bad)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test err !== nothing && occursin("WGS84 UTM EPSG code", sprint(showerror, err))
    end
    # The message names the code to use: the WGS84 code of the same zone for the national
    # UTM grids, and `nothing` for a code that carries no zone.
    sydney = (longitude = [151.2], latitude = [-33.9])
    refusal(code) = try
        add_utm_columns(sydney; utm_crs = code)
        ""
    catch e
        sprint(showerror, e)
    end
    for (bad, good) in ((28356, 32756), (7856, 32756), (26910, 32610), (25833, 32633))
        @test occursin("Pass utm_crs = $good,", refusal(bad))
    end
    for bad in (3857, 4326)
        @test occursin("utm_crs = nothing", refusal(bad))
        @test !occursin("Pass utm_crs =", refusal(bad))
    end
    @test add_utm_columns(sydney; utm_crs = 32756).X == add_utm_columns(sydney).X
    for bad in (32610.5, "EPSG:32610", true)
        @test_throws ArgumentError add_utm_columns(ll; utm_crs = bad)
    end

    # The implemented codes are unchanged.
    auto = add_utm_columns(ll)
    north = add_utm_columns(ll; utm_crs = 32610)
    @test north.X == auto.X && north.Y == auto.Y
    @test add_utm_columns(ll; utm_crs = 32610.0).Y == north.Y      # get_crs returns a Float64
    @test isapprox(north.X[1], 492.7150787; atol = 1e-6)
    @test isapprox(north.Y[1], 5449.6940321; atol = 1e-6)
    south = add_utm_columns(ll; utm_crs = 32710)
    @test south.X == north.X
    @test isapprox(south.Y[1] - north.Y[1], 10_000.0; atol = 1e-9)
    @test add_utm_columns((longitude = [3.0], latitude = [-10.0])).Y[1] > 8_000   # southern auto zone
end
