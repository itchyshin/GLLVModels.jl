# R-only study printers

Shinichi approved keeping `print.gllvmTMB_coverage_study` and
`print.gllvmTMB_identifiability` in R on 2026-12-29. He accepted the
recommendation to keep the nine keys assigned to existing work open.

The exception concerns the two registered print methods on
objects produced by the private R study constructors. The
pinned R oracle checks the registration, source identity and
printed fields on controlled objects. The Julia API owes no
matching constructors or printers for these two classes. The
exception does not apply to public fits, diagnostics or other study
interfaces.

| R method | Evidence |
| --- | --- |
| `print.gllvmTMB_coverage_study` | `tools/r_oracle/private_coverage_study_print.R` checks complete, unavailable and empty reports. |
| `print.gllvmTMB_identifiability` | `tools/r_oracle/private_identifiability_print.R` checks fitted-status flags and optional report sections. |

R oracle commit `217a2e6b3408e050da44018af4387ef4a8a3dc96`.
