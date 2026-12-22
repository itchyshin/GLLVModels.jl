- **`confint(...; method = :wald)` and `vcov` refuse a fit that did not converge (refs #780, #1608).**
  They now raise an `ArgumentError` that contains "did not converge". Before, they returned
  intervals or a covariance matrix taken at a point that is not a maximum. Profile and
  bootstrap intervals stay available, also through `bridge_fit(...; options = Dict("ci_method"
  => "profile"))`. Results for a converged fit do not change.
