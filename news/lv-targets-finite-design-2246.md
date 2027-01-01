- **LV predictor targets refuse an empty or non-finite design (refs #2246).** A design with no predictor column,
  or with a missing or non-finite value, is now an `ArgumentError` that names the predictor matrix.
