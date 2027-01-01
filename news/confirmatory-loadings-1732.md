- **Confirmatory loadings: a species with all-zero loadings and a group with no species are handled (refs #1732).**
  The varimax rotation divided by zero for a species with no loading and gave `NaN`. The automatic choice of
  anchor species no longer counts a group that is in the loading table but has no species in the data.
