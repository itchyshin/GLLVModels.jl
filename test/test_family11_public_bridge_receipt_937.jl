# PR/issue #937 (rec A): canonical cases receipt matches fail-closed FAMILY-11 boundary.
using Test

const RECEIPT = joinpath(@__DIR__, "..", "docs", "dev-log", "core070",
    "true-parity-latest", "receipts", "family", "cases",
    "CORE070-FAMILY-11-LOG-PUBLIC-R-BRIDGE.json")

@testset "#937 FAMILY-11 public R bridge cases receipt" begin
    text = read(RECEIPT, String)
    @test occursin("\"case_id\": \"CORE070-FAMILY-11-LOG-PUBLIC-R-BRIDGE\"", text)
    @test occursin("\"verdict\": \"R_BOUNDARY_UNCHANGED\"", text)
    @test occursin("\"evidence_kind\": \"r_public_bridge_boundary\"", text)
    @test occursin("\"refused\": true", text)
    @test occursin("GJL-GATE-FAMILY", text)
end