using SHA

# One-time waiver of the on-disk frozen-DLL check for the Julia-only renewal of
# 2027-01-02. The frozen gllvmTMB 0.7.0 library can be neither found nor
# rebuilt with its recorded hash. Pass the token where the tree and pedigree
# tools expect the DLL path. The waiver is bound to the three Julia sources
# below: once any of them changes it is refused, and the next renewal must
# supply the real DLL or obtain a new decision.
const _DB_DLL_WAIVER_TOKEN = "WAIVE-RETAINED-DLL-20270102"
const _DB_DLL_WAIVER_SOURCES = (
    "precision_multivariate_fit.jl" => "f9a097438b2155411f6e002db38f391ebc06288f10fdc104f44bf1ab47e3389d",
    "precision_multivariate.jl" => "3a0eecb500bd9540b752430aeb6de5d57d7b814da2a8fbf1f695bf151176a634",
    "marginal_target_intervals.jl" => "a63b1f21df1362494c165967926d3d152fd1048ec38c49e44e6bf7eb400541eb")

"""
Check the frozen DLL on disk, or record exactly what the waiver leaves unchecked.
`recorded_path` is the DLL path emitted in the R record.
"""
function _db_dll_verification(dll_path, expected_sha256, recorded_path;
        source_hash = _db_gllvm_source_hash)
    if dll_path != _DB_DLL_WAIVER_TOKEN
        bytes2hex(sha256(read(dll_path))) == expected_sha256 || throw(ArgumentError("wrong DLL file"))
        abspath(recorded_path) == abspath(dll_path) || throw(ArgumentError("DLL path mismatch"))
        return Dict{String,Any}("status"=>"verified", "expected_dll_sha256"=>expected_sha256)
    end
    for (name, hash) in _DB_DLL_WAIVER_SOURCES
        source_hash(name) == hash || throw(ArgumentError(
            "the 2027-01-02 DLL waiver does not cover the current `$name`; supply the frozen DLL"))
    end
    return Dict{String,Any}("status"=>"not_verified", "waiver"=>_DB_DLL_WAIVER_TOKEN,
        "expected_dll_sha256"=>expected_sha256,
        "not_verified"=>["the frozen gllvmTMB DLL exists on disk",
            "its bytes match the recorded SHA256", "its path matches the path in the R record"],
        "reason"=>"the frozen gllvmTMB 0.7.0 DLL could not be found or rebuilt with the recorded SHA256",
        "approval"=>"owner decision of 2027-01-02: Julia-only renewal against the retained R results",
        "covered_source_sha256"=>Dict(_DB_DLL_WAIVER_SOURCES))
end
