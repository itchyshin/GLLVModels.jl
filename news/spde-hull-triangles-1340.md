- **`spde_mesh_delaunay`: the mesh keeps the triangles along its outer edge, so spatial fits can change (refs #1221, #1340).**
  The helper triangle that starts the construction was too small, and some triangles on the convex hull of the
  points were lost. In a check on 36 simulated spatial data sets, the fit moved in 13, healthy fits included: the
  log-likelihood changed by between 9.8 units down and 1.5 units up. The two values belong to different meshes, so a
  lower one is not a worse fit. Very thin point sets (hull far longer than wide) can still lose or overlap triangles.
