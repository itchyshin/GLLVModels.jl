- **`tmbprofile_wrapper`: `estimate` is on the same scale as `lower` and `upper` (refs #1649).**
  For a log-SD term such as `"sigma_eps"` the estimate is now `exp` of the packed value,
  matching the back-transformed bounds; it was on the log scale. `theta` (the profile
  curve) stays on the working scale. Other terms are unchanged.
