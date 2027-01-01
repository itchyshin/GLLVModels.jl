- **`block_V` is exactly symmetric, and the Poisson known-covariance fit copes with large counts (refs #1729).**
  The two halves of each block could differ in the last digit, and the fitter then refused the matrix.
  With large counts, the search for the row effects could step so far that the Poisson mean was no longer
  finite. It now takes a shorter step there.
