- **`screen_control`, `screen_gllvmtmb`, `screen_table`: names as symbols or strings (refs #2189).**
  Module, separation and table names also take a unique prefix, and `screen_table` takes
  `table` as a keyword. `screen_control` now refuses a Boolean used as a count
  (`rare_warn_n`, `rare_strong_n`, `discordant_warn_n`, `discordant_strong_n`), as a threshold
  or probability (`prevalence_warn`, `prevalence_strong`, `phi_warn`, `phi_strong`,
  `hamming_rate_warn`) or as `separation_tolerance`. Before, these were read as 0 or 1
  (only `true` for the tolerance) and gave a result. Other invalid controls raise
  `ArgumentError`. Warning and strong thresholds are still not ordered against each other.
