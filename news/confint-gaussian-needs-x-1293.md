- **`confint`, `vcov`, `profile_ci`, `tmbprofile_wrapper` and `profile_ci_derived` ask for `X` on a Gaussian fit made with a design (refs #1293).**
  Leaving `X` out gave intervals that could not be used, with no message. It is now an `ArgumentError`. Fits
  whose coefficients are all held at zero, trait-intercept fits and fits that kept their data (with a `mask`)
  still need no `X`.
