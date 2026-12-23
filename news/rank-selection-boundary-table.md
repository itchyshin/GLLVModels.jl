- **`select_lv`: one table of accepted and refused combinations, shared with R.**
  The rank-selection guide lists the response families, source layouts and scores
  that named-source selection accepts in Julia and in the R package gllvmTMB, and
  marks each combination that is available in only one language. It states that the
  optional restarts (`gaussian_restarts`, `count_restarts`, `nb1_restarts`) are off
  by default, that the default can pick a different rank from R on the shared count
  examples and can withhold a winner on simulated Gaussian data, and how far
  the second-mask comparisons reach. The table also records that R takes
  COM-Poisson blocked CV for two fixed kernels at one
  grouping, while Julia needs a kernel source plus an identity group source. No
  selector behaviour changed. Two new test files pin the table: one checks six listed
  limits, the other re-runs one family from each row of the table for every column
  and score, plus each distinct refusal message. The test file now also runs the
  slower accepted cells, the other two information scores and the refused families
  (about seven minutes on a busy shared machine).
