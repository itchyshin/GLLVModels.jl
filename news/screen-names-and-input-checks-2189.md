- **`screen_control`, `screen_gllvmtmb`, `screen_table`: names as symbols or strings (refs #2189).**
  Module, separation and table names also take a unique prefix, and `screen_table` takes
  `table` as a keyword. Boolean thresholds and counts are now refused, and other invalid
  controls raise `ArgumentError`. Warning and strong thresholds are still not ordered
  against each other.
