- **Beta response with a missing predictor: the site mode search no longer stops at a saddle (refs #1717).**
  Beta's observed weight can be negative, and plain Newton could then end at a stationary
  point that is no maximum, or not settle at all. Such a site scored `-Inf`, or a value at a
  point that is not the mode. A second search with halved, always ascending steps now takes
  over for those sites only. Sites the first search solves keep their value to the last bit,
  and the other families are unaffected. The search is still local: where a site has two
  modes it may return the lower one.
