- **`column_coef`: Gaussian IID response-column coefficients (refs #1649).**
  `column_coef`, `phylo_coef`, `animal_coef`, `kernel_coef`, and `spatial_coef` parse the gllvmTMB bar markers. `fit_gaussian_column_coef` fits the IID Gaussian source, and `column_coef` on that fit returns the `term` / `Estimate` / `Std.Err` / `status` table. The other four sources parse and are refused at fit time.
