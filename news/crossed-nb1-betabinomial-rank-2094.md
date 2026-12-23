- **`select_lv`: NB1 and beta-binomial rank selection for two crossed sources (#2094).**
  Complete NB1 counts with crossed sources now build the random-effect loading
  from the source factors, and held scores tolerate round-off in a singular
  covariance. NB1 fits with shared or nested groups keep their previous
  numerical route. In NB1 blocked cross-validation, a held log score that is
  positive or not finite now stops that fold with a message. Complete NB1
  fold tables also report the training and held cell and group counts. The
  rank-selection guide adds one NB1 and one beta-binomial example with two
  fixed crossed kernels and ranks zero and one.
