- **`pedigree_to_A` and `pedigree_to_Ainv_sparse` accept a table given as rows (refs #1731).**
  A vector of named tuples works like a table given as columns. `pedigree_to_Ainv_sparse` now stops with
  an `ArgumentError` when an `id` is `missing`; it used to treat it as an animal called "missing".
