- **`bootstrap_ci`: Ctrl-C stops the bootstrap.** Each replicate refit ran in a
  `try` whose `catch` logged and skipped any error, including
  `InterruptException`, so an interrupted bootstrap kept refitting. It now rethrows
  `InterruptException`; other refit errors still leave that replicate as `NaN`.
