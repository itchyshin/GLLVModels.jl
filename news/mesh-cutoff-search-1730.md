- **`make_mesh(type = :cutoff_search)` builds only the mesh it returns (refs #1730).** Candidate meshes
  are compared by their size first, so the search no longer asks for very large meshes that it then
  drops. The chosen mesh is the same.
