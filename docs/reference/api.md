---
title: Python API
description: Automatically generated public AgentFEM Python API index.
hide:
  - toc
---

# Python API

This index is generated from the public workflow modules declared by
AgentFEM. It is a discovery surface: detailed scientific meaning, maturity,
and evidence remain in the linked guides and scientific function reference.

!!! info "Generated reference"
    Run `python build_docs.py` to refresh this page after public API changes.

## `agentfem.studies`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `Study` | Early analysis context for a finite-element workflow. |
| function | `define(*, analysis: str, physics: str, dimension: int, assumption: str \| None = None, name: str \| None = None, preferred_procedure: str \| None = None) -> Study` | Define a general finite-element study context. |
| function | `linear_static(*, physics: str, dimension: int, assumption: str \| None = None, name: str \| None = None) -> Study` | Define a linear static study. |
| function | `nonlinear_static(*, physics: str, dimension: int, assumption: str \| None = None, name: str \| None = None) -> Study` | Define a nonlinear static study. |
| function | `static_solid(*, dimension: int, assumption: str \| None = None, nonlinear: bool = False, name: str \| None = None) -> Study` | Define a static solid-mechanics study with concise engineering syntax. |
| function | `static_membrane(*, name: str \| None = None) -> Study` | Define a two-dimensional finite-kinematics membrane study. |
| function | `steady_heat_transfer(*, dimension: int, assumption: str \| None = None, nonlinear: bool = False, name: str \| None = None) -> Study` | Steady conduction, optionally on a full 2π (r,z) meridian or with k(T). |
| function | `first_order_transient(*, physics: str, dimension: int, assumption: str \| None = None, name: str \| None = None, procedure: str \| None = None) -> Study` | Define a first-order transient study. |
| function | `transient(*, physics: str, dimension: int, assumption: str \| None = None, name: str \| None = None, procedure: str \| None = None) -> Study` | Compatibility alias for ``first_order_transient``. |
| function | `transient_heat_transfer(*, dimension: int, assumption: str \| None = None, name: str \| None = None) -> Study` | Implicit heat transfer; axisymmetric uses a full revolution and constant heat properties. |
| function | `coupled_thermoelastic(*, dimension: int = 3, name: str \| None = None) -> Study` | Experimental shared-mesh, small-strain, quasi-static thermoelasticity. |
| function | `viscoelastic_solid(*, dimension: int = 3, assumption: str \| None = None, name: str \| None = None) -> Study` | Define quasi-static small-strain generalized-Maxwell evolution. |
| function | `harmonic_solid(*, dimension: int = 3, assumption: str \| None = None, name: str \| None = None) -> Study` | Define a direct steady-state harmonic solid-mechanics study. |
| function | `nonlinear_transient(*, physics: str, dimension: int, assumption: str \| None = None, name: str \| None = None, procedure: str \| None = None) -> Study` | Define a nonlinear time-domain study. |
| function | `creep_solid(*, dimension: int = 3, assumption: str \| None = None, name: str \| None = None) -> Study` | Define an implicit quasi-static creep study. |
| function | `second_order_dynamics(*, physics: str, dimension: int, assumption: str \| None = None, name: str \| None = None, procedure: str \| None = None) -> Study` | Define a second-order dynamics study. |
| function | `implicit_dynamics(*, physics: str, dimension: int, assumption: str \| None = None, method: str = 'newmark', name: str \| None = None) -> Study` | Define second-order dynamics with a Standard/implicit preference. |
| function | `explicit_dynamics(*, physics: str, dimension: int, assumption: str \| None = None, name: str \| None = None) -> Study` | Define second-order dynamics with an Explicit preference. |
| function | `dynamic_solid(*, dimension: int, assumption: str \| None = None, method: str = 'explicit', name: str \| None = None) -> Study` | Define structural dynamics without repeating the physics name. |
| function | `modal_solid(*, dimension: int, assumption: str \| None = None, name: str \| None = None) -> Study` | Define a linear structural modal analysis. |
| function | `buckling_solid(*, dimension: int, assumption: str \| None = None, name: str \| None = None) -> Study` | Linear initial-stress buckling of conservative elastic solid structures. |

## `agentfem.mesh`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `FEMMesh` | DOLFINx mesh plus optional cell and facet tags. |
| class | `TagSummary` | Summary of integer mesh tags on one topological entity dimension. |
| class | `MeshSummary` | Human- and agent-readable mesh summary. |
| class | `BoundaryRegion` | Named exterior boundary region on a mesh. |
| class | `CellRegion` | Named cell/material region on a mesh. |
| class | `NodeRegion` | Named source-node region, including high-order geometry nodes. |
| function | `import_gmsh_model(model, comm: MPI.Comm = MPI.COMM_WORLD, *, model_rank: int = 0, gdim: int = 3) -> FEMMesh` | Convert an in-memory Gmsh model to a DOLFINx mesh. |
| function | `rectangle(lower, upper, cells, comm: MPI.Comm = MPI.COMM_WORLD, *, cell_type: str \| mesh.CellType = 'quadrilateral', end_spacing = None)` | Create a structured 2D rectangular mesh. |
| function | `cuboid(lower, upper, cells, comm: MPI.Comm = MPI.COMM_WORLD, *, cell_type: str \| mesh.CellType = 'hexahedron', end_spacing = None)` | Create a structured 3D cuboid mesh. |
| function | `read_gmsh_mesh(path: str \| Path, comm: MPI.Comm = MPI.COMM_WORLD, *, model_rank: int = 0, gdim: int = 3) -> FEMMesh` | Read a ``.msh`` file with Gmsh and convert it to a DOLFINx mesh. |
| function | `require_gmsh()` | Return the optional Gmsh Python API used only for direct Gmsh import. |
| function | `optional_mesh_capabilities() -> tuple[dependencies.DependencyStatus, ...]` | Return availability of optional mesh-format integrations. |
| function | `read_xdmf_mesh(path: str \| Path, comm: MPI.Comm = MPI.COMM_WORLD, *, mesh_name: str = 'mesh', cell_tags_name: str \| None = None, facet_tags_name: str \| None = None) -> FEMMesh` | Read a DOLFINx XDMF mesh and optional cell/facet meshtags. |
| function | `write_xdmf_mesh(path: str \| Path, domain, comm: MPI.Comm \| None = None, *, mode: str = 'w') -> None` | Write a DOLFINx mesh to XDMF. |
| function | `convert_external_mesh_to_xdmf(*args, **kwargs)` | Convert Abaqus/NASTRAN/COMSOL-like external meshes to XDMF. |
| function | `convert_external_mesh_bundle(*args, **kwargs)` | Convert selected source topologies into explicit solver-domain files. |
| function | `inspect_external_mesh(path, *, input_format: str \| None = None)` | Inventory external element blocks and named sets before conversion. |
| function | `inspect_abaqus_input(path: str \| Path) -> abaqus.AbaqusMigrationReport` | Inventory Abaqus engineering semantics before conversion or solving. |
| function | `inspect_abaqus_source_graph(path: str \| Path) -> abaqus.AbaqusSourceGraph` | Resolve and fingerprint nested Abaqus input sources without flattening. |
| function | `plan_abaqus_migration(path: str \| Path) -> 'AbaqusMigrationPlan'` | Build a scope-aware Abaqus migration plan without solving. |
| function | `create_abaqus_migration_project(source: str \| Path, destination: str \| Path, *, name: str \| None = None, created_with: str = 'unknown', user_material_sources: dict[str, str \| Path] \| None = None) -> dict[str, object]` | Create a fail-closed AgentFEM project from inspected Abaqus sources. |
| function | `assess_abaqus_native_lowering(path: str \| Path)` | Assess whether an Abaqus source fits the reviewed native subset. |
| function | `lower_abaqus_migration_project(project: str \| Path, *, reviewed_by: str, unit_system: str, activate: bool = False, force: bool = False) -> dict[str, object]` | Emit an explicitly reviewed native draft from a migration project. |
| function | `supported_abaqus_element_types(*, family: str \| None = None) -> tuple[str, ...]` | Return Abaqus declarations with explicit AgentFEM import semantics. |
| function | `split_gmsh_physical_interface(*args, **kwargs)` | Lower named Gmsh physical cell/surface groups to a split interface. |
| function | `read_abaqus_mesh(path: str \| Path, converted_path: str \| Path, comm: MPI.Comm = MPI.COMM_WORLD, *, cell_type: str \| None = None, reuse_conversion: bool = True) -> abaqus.AbaqusMeshImport` | Convert and read an Abaqus mesh while retaining source node labels. |
| function | `external_mesh_formats() -> dict[str, str]` | Return common external formats supported through optional ``meshio``. |
| function | `read_converted_xdmf(conversion, comm: MPI.Comm = MPI.COMM_WORLD, *, mesh_name: str = 'Grid', tag_grid_name: str = 'Grid') -> FEMMesh` | Read a :class:`mesh.formats.MeshConversionResult` into DOLFINx. |
| function | `summarize_tags(tags) -> TagSummary \| None` | Summarize a DOLFINx meshtags object. |
| function | `summarize_mesh(domain, cell_tags = None, facet_tags = None) -> MeshSummary` | Return local/global mesh size and tag summaries. |
| function | `require_tags(tags, required: int \| tuple[int, ...] \| list[int], *, name: str = 'tags', comm = None) -> None` | Raise if required tags are absent globally. |
| function | `require_cell_tags(cell_tags, required: int \| tuple[int, ...] \| list[int], *, comm = None) -> None` | Require cell/material region tags. |
| function | `require_facet_tags(facet_tags, required: int \| tuple[int, ...] \| list[int], *, comm = None) -> None` | Require boundary/facet tags. |
| function | `boundary(domain, marker, *, name: str = 'boundary', tag: int = 1) -> BoundaryRegion` | Create a named exterior boundary region from a geometric marker. |
| function | `tagged_boundary_region(domain, facet_tags, *, tag: int, name: str = 'tagged_boundary', marker = None) -> BoundaryRegion` | Create a boundary whose canonical selection is an imported facet tag. |
| function | `audit_boundary_region(region: BoundaryRegion, *, strict: bool = False, measure = None, traction = None) -> dict[str, object]` | Inspect a boundary's identity, size, orientation, and tag/marker agreement. |
| function | `face(domain, *, axis: str \| int, value: float, name: str \| None = None, tag: int = 1, tolerance: float \| None = None) -> BoundaryRegion` | Create a planar exterior boundary region such as ``x = 0``. |
| function | `boundary_region(domain, marker, *, name: str = 'boundary', tag: int = 1) -> BoundaryRegion` | Alias for ``boundary`` when a more explicit name reads better. |
| function | `cell_region(domain, cell_tags = None, *, tag: int, name: str = 'cell_region', marker = None) -> CellRegion` | Create a named cell/material region. |
| function | `region_measure(location)` | Return a region's restricted measure or pass through a measure. |
| function | `region_marker(location)` | Return a region's marker or pass through a marker callable. |
| function | `cells(domain, *, name: str, where, tag: int = 1) -> CellRegion` | Create a named cell region from a selector. |
| function | `partition_cells(domain, **regions) -> RegionSet` | Partition mesh cells into named cell regions. |
| function | `partition_boundaries(domain, **regions) -> RegionSet` | Create disjoint named exterior regions sharing one facet-tag table. |
| function | `locate_cells(domain, marker, *, by = 'vertices')` | Locate cells by all vertices (default) or by owned-cell centroids. |
| function | `mark_cells(domain, cells, tag: int)` | Create cell meshtags for a set of cells. |
| function | `mark_cell_regions(domain, tag_to_marker: dict[int, object])` | Create cell meshtags from several geometric cell markers. |
| function | `tag_field(domain, tags, *, name: str = 'Tag')` | Create a DG0 visualization field from cell tags. |
| function | `locate_boundary_facets(domain, marker)` | Locate exterior facets using a geometrical marker. |
| function | `mark_facets(domain, facets, tag: int)` | Create a meshtags object for a set of facets. |
| function | `mark_boundary_facets(domain, marker, tag: int)` | Locate and tag exterior facets in one step. |
| function | `boundary_measure(domain, facet_tags = None)` | Create a boundary integration measure. |
| function | `cell_measure(domain, cell_tags = None)` | Create a domain integration measure. |
| function | `facet_normal(domain)` | Return the outward facet normal for boundary models. |
| function | `tagged_boundary_measure(domain, marker, tag: int)` | Locate/tag exterior facets and return ``(ds, facet_tags)``. |
| function | `from_arrays(*, cells, coordinates, coordinate_element = None, cell_type = None, geometry_degree = 1, comm = None, partitioner = None, ghost_mode = None)` | Create a DOLFINx mesh through explicit topology/geometry keywords. |
| function | `nodal_selection(**kwargs)` | Select unique physical nodes by source labels or exact coordinates. |
| function | `split_tetrahedral_seam(*args, **kwargs)` | Split a complete matching Tet4/Tet10 interface without a finite gap. |
| function | `mapped_grid(*, axes, mapping = None, cell_type = 'hexahedron', geometry_degree = 1, diagonal = '00-11', include = None, triangle_order = 'oriented', periodic_axis = None, comm = MPI.COMM_WORLD)` | Map a structured parameter grid into a 2D/3D physical domain. |
| function | `mapped_grid_arrays(*, axes, mapping = None, cell_type = 'hexahedron', geometry_degree = 1, diagonal = '00-11', include = None, triangle_order = 'oriented', periodic_axis = None)` | Return (coordinates, cells) in serial input order, before mesh distribution. |
| function | `polyline(coordinates, *, comm = MPI.COMM_WORLD)` | Connect consecutive XY or XYZ stations with straight interval cells. |
| function | `rectangular_surface(lower, upper, cells, *, diagonal = '00-11', cell_type = 'triangle', comm = MPI.COMM_WORLD)` | Mesh an XY rectangle at constant Z, normal +Z. |
| function | `spherical_patches(*, center, radius, directions, faces, divisions, comm = MPI.COMM_WORLD)` | Mesh spherical Q1 panels defined by cyclic corner indices into 3D rays. |
| function | `triangle_grid_connectivity(shape, *, diagonal = '00-11')` | Connect a structured vertex array [i,j] in its NumPy (C) order. |
| function | `quarter_cylinder_grid(*, core_width, sectors, radii, heights, geometry_degree = 1, comm = MPI.COMM_WORLD)` | Solid first-quadrant cylinder with a square core and concentric hexahedra. |
| function | `split_rectangle(*, x_bounds, y_stations, start, end, fractions, comm = MPI.COMM_WORLD)` | Two conforming Q1 blocks with duplicate nodes inside a straight slit. |
| class | `PlanarPatch` | Conforming planar mesh in perimeter order, using zero-based corner IDs. |
| class | `PolygonPatch(coordinates, cells)` | Serial matching mesh of strictly convex cells with straight sides. |
| class | `QuadraticPatch` | Physical nodal coordinates, per-cell node maps, and true exterior edges. |
| function | `circular_arc(start, end, *, center, divisions, center_tolerance = 0.0)` | Coordinates on a minor arc, both ends included, in the given order. |
| function | `quadratic_nodes(coordinates, corners)` | Elevate VTK corner blocks to quadratic nodes, sharing IDs on common edges. |
| function | `reentrant_honeycomb(*, angle = -30.0, ligament = 1.0, vertical = 1.5, thickness = 0.12, repeats = (1, 1), mesh_size = 0.06, comm = MPI.COMM_WORLD, connected_specimen = False)` | Mesh a rectangular cut of a periodic rounded-joint honeycomb. |
| function | `generate_graded_gmsh(*, point_tags, size_min, size_max, distance_max, distance_min = 0.0, dimension = 2)` | Generate a mesh graded by distance to synchronized CAD point tags. |
| function | `geometric_axis(start, stop, divisions, *, spacing)` | Grade an axis by nominal spacing at each end, with a fixed cell count. |
| function | `graded_axis(stations, divisions = None, *, bias = None, power = None, intervals = None, arctan = None, uniform = 'direct')` | Grade each span of a structured coordinate axis. Choose one rule. |
| class | `CellCompatibility` | One meshio-style source cell mapped to an AgentFEM solver topology. |
| class | `TopologyCapability` | One narrowly scoped, evidence-bearing runtime topology capability. |
| class | `TopologyCompatibility` | Runtime solver-topology support independent of source element names. |
| function | `compatibility_matrix() -> tuple[CellCompatibility, ...]` | Return the complete, deterministic neutral-geometry matrix. |
| function | `describe_cell(source_cell_type: str) -> CellCompatibility` | Describe a meshio-style cell name without guessing equivalence. |
| function | `describe_topology(topology: str) -> TopologyCompatibility` | Describe one runtime cell topology without inferring formulation. |
| function | `from_geometry_spec(specification: Mapping[str, object], *, resolution: int = 32, comm: MPI.Comm = MPI.COMM_WORLD)` | Create an :class:`agentfem.mesh.FEMMesh` from a public geometry spec. |
| class | `RegionSet` | Named collection of regions sharing one mesh tag object. |
| class | `ArrayMesh` | Ordinary mesh, immutable input arrays and detached provenance metadata. |
| function | `read_array_mesh(path, *, manifest = None, comm = None)` | Read a checksummed NPZ and ``agentfem.array-mesh.v1`` JSON manifest. |
| function | `exterior_regions(domain, *, input_cell_tags, names)` | Select global exterior facets by the owning cell's input-order tag. |
| function | `exterior_boundary(domain, *, name = 'exterior')` | Return all exterior facets as an ordinary named BoundaryRegion (serial). |
| class | `CellGradientOperator` | Reusable local sparse operator from cell values to owned-cell gradients. |
| class | `CellGradientReconstruction` | Owned-cell gradients and conditioning evidence for one reconstruction. |
| class | `CellGradientStencil` | One owned cell's compact linear gradient stencil. |
| function | `cell_gradient_operator(domain, *, rings: int = 2, weight_power: float = 1.0, condition_limit: float = 10000000000.0) -> CellGradientOperator` | Precompute a reusable, compact cell-gradient operator from geometry. |
| function | `owned_cell_measures(domain) -> np.ndarray` | Integrate one physical measure for every owned mesh cell. |
| function | `reconstruct_cell_gradient(domain, cell_values, *, rings: int = 2, weight_power: float = 1.0, condition_limit: float = 10000000000.0) -> CellGradientReconstruction` | Build and apply a cell-gradient operator in one convenience call. |
| class | `CellNeighborhood` | Owned interior-facet adjacency plus explicit partition evidence. |
| class | `CellNeighborhoodGeometry` | Geometric evidence for every pair in a :class:`CellNeighborhood`. |
| class | `CellPairDifference` | Directional cell-value difference on every interior-facet pair. |
| class | `CellStencilNeighborhood` | All locally visible interior pairs touching an owned cell. |
| class | `InteriorFacetGeometry` | Geometric scale and direction for one interior-facet cell pair. |
| class | `InteriorFacetPair` | Two cells adjacent to one owned interior facet on the current partition. |
| function | `cell_neighborhood(domain) -> CellNeighborhood` | Return every owned interior facet and its two adjacent cells. |
| function | `cell_neighborhood_geometry(domain, neighborhood: CellNeighborhood \| CellStencilNeighborhood \| None = None) -> CellNeighborhoodGeometry` | Attach centroids, facet midpoints, and pair distances to a neighborhood. |
| function | `cell_pair_directional_difference(geometry: CellNeighborhoodGeometry, cell_values) -> CellPairDifference` | Difference local/ghost cell values along each center-to-center line. |
| function | `cell_stencil_neighborhood(domain) -> CellStencilNeighborhood` | Return all local interior pairs needed by owned-cell reconstruction. |
| class | `Selector` | Boolean selector evaluated on coordinate arrays. |
| function | `ball(center, radius: float) -> Selector` | Select points inside a 3D ball. |
| function | `box(lower, upper) -> Selector` | Select points inside an axis-aligned box. |
| function | `disk(center, radius: float) -> Selector` | Select points inside a 2D disk. |
| function | `everywhere() -> Selector` | Select all coordinates, including interior points. |
| function | `layer(axis: str \| int, lower = None, upper = None) -> Selector` | Select points inside a coordinate interval along one axis. |
| function | `plane(axis: str \| int, value: float, *, tolerance: float = 1e-12) -> Selector` | Select points near a coordinate plane such as ``x = 0``. |
| function | `where(predicate, *, name: str \| None = None) -> Selector` | Create a selector from a vectorized coordinate predicate. |
| function | `apply_mode_imperfection(domain, modes, *, amplitudes, minimum_quality = 0.001)` | Perturb geometry in place, retaining original coordinates in the receipt. |
| class | `GeometryImperfection` | Own the original coordinates; restore before reusing original forms/tags. |

## `agentfem.models`

| Kind | Public object | Purpose |
| --- | --- | --- |
| function | `model_api(level: str = 'core') -> tuple[str, ...]` | Return the recommended Model vocabulary at one discovery level. |
| function | `model_api_contract(level: str = 'all') -> tuple[dict[str, object], ...]` | Return machine-readable lifecycle metadata for Model methods. |
| class | `Model` | Finite-element model registry for humans and agents. |
| function | `create(*, study, mesh = None, name: str = 'model', units = None) -> Model` | Create a lightweight model registry. |

## `agentfem.fields`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `Field` | Tensor-like finite-element field with immediate-value algebra. |
| class | `UnknownField` | Finite-element unknown bundle for application-level workflows. |
| class | `DisplacementPressureUnknown` | Mixed displacement/pressure unknown for hybrid solid mechanics. |
| class | `VelocityPressureUnknown` | Taylor--Hood velocity/pressure unknown for incompressible flow. |
| function | `mixed_scalar_unknown(domain, *, degrees: dict[str, int]) -> UnknownField` | Create ordered continuous scalar fields for a monolithic system. |
| function | `mixed_unknown(domain, *, degrees: dict[str, int], vectors: tuple[str, ...] = ()) -> UnknownField` | Ordered continuous Lagrange blocks; vector blocks use the mesh dimension. |
| function | `scalar_unknown(domain, *, name: str = 'Unknown', degree: int = 1, value = 0.0, element = None) -> UnknownField` | Create a scalar finite-element unknown. |
| function | `vector_unknown(domain, *, name: str = 'Unknown', degree: int = 1, dim: int \| None = None, value = 0.0, element = None) -> UnknownField` | Create a vector unknown, optionally with a specified vector element. |
| function | `shell(domain, *, interpolation = None) -> UnknownField` | Create translation and axial rotation for a linear elastic shell. |
| function | `displacement(domain, *, degree: int = 1, dim: int \| None = None, value = 0.0, element = None, element_policy = None) -> UnknownField` | Create a displacement unknown for mechanics workflows. |
| function | `displacement_pressure(domain, *, displacement_degree: int = 2, pressure_degree: int = 0, pressure_family: str = 'DG', name: str = 'DisplacementPressure') -> DisplacementPressureUnknown` | Create a mixed displacement/pressure unknown. |
| function | `velocity_pressure(domain, *, velocity_degree: int = 2, pressure_degree: int = 1, name: str = 'VelocityPressure') -> VelocityPressureUnknown` | Create a Taylor--Hood incompressible-flow unknown. |
| function | `temperature(domain, *, degree: int = 1, value = 0.0, element = None) -> UnknownField` | Create a temperature unknown for heat-transfer workflows. |
| function | `wrap(function, *, name: str \| None = None) -> Field` | Wrap a DOLFINx function as an AgentFEM field. |
| function | `unwrap(field_or_function)` | Return the underlying DOLFINx function when given an AgentFEM field. |
| function | `empty_like(field_or_function, *, name: str \| None = None) -> Field` | Create a zero-valued field with the same function space. |
| function | `nodal_transfer(source, *, target)` | Prepare a checked pointwise transfer to a different nodal space. |
| function | `compute(expression, *, name: str \| None = None) -> Field` | Return a computed field. |
| function | `assign(target, source) -> None` | Assign a scalar, compatible field, or DOLFINx function into ``target``. |
| function | `dot(left, right) -> float` | Return the distributed algebraic dot product of two compatible fields. |
| function | `weighted_dot(left, weights, right = None) -> float` | Return ``left^T diag(weights) right`` for compatible fields. |
| function | `norm(field, *, weight = None) -> float` | Return the distributed algebraic norm of a field. |
| function | `require_same_space(left, right) -> None` | Raise if two fields/functions are not on the same function space. |
| function | `same_space(left, right) -> bool` | Return whether two fields/functions share the same function space. |
| class | `PrescribedField` | Sample a scalar/FE field or source(X, time) on declared physical knots. |
| function | `prescribed(source, *, name, unit, times, value_shape = (), coordinate = 'reference', time_unit = None)` | Declare a reference-coordinate input for quadrature mapping, without solving. |

## `agentfem.materials`

| Kind | Public object | Purpose |
| --- | --- | --- |
| function | `learned(specification)` | Bind a learned-constitutive specification to an active provider. |
| class | `MaterialAssetError` | A project material asset could not be loaded unambiguously. |
| function | `load(source: str \| Path, *, model: str \| None = None, symbol: str \| None = None, role: str = 'mechanical') -> MaterialDefinition` | Load a packaged card by name or an explicitly selected Python asset. |
| function | `load_python(path: str \| Path, *, symbol: str \| None = None, role: str = 'mechanical') -> MaterialDefinition` | Load one trusted project-owned Python material with source provenance. |
| function | `read_table(path: str \| Path, *columns: str) -> tuple[tuple[float, ...], ...]` | Read named numeric CSV columns in the requested order, without conversion. |
| class | `MaterialBehavior` | One named behavior carried by a physical material definition. |
| class | `MaterialCompatibility` | Pre-solve explanation of one material/Study pairing. |
| class | `MaterialDefinition` | Physical material identity plus independently reusable behaviors. |
| function | `define(name: str, behavior = None, *, mechanical = None, thermal = None, behaviors: Mapping[str, object] \| None = None, source: str = 'user_defined', reference_only: bool = False, metadata: Mapping[str, object] \| None = None) -> MaterialDefinition` | Define a named material without coupling it to one Study. |
| class | `MaterialRecord` | Material-library record before conversion to a constitutive law. |
| function | `list_material_models(name: str) -> tuple[str, ...]` | List model names available for one material. |
| function | `list_materials(*, model: str \| None = None) -> tuple[str, ...]` | List available material names, optionally filtered by model. |
| function | `load_material(name: str, model: str \| None = None)` | Load one material model and return a constitutive material object. |
| function | `load_definition(name: str, model: str \| None = None)` | Load a packaged reference card as a named material definition. |
| function | `material_record(name: str) -> MaterialRecord` | Return a validated material record without constructing a model object. |
| function | `register_material(name: str, data: dict, *, overwrite: bool = False) -> None` | Register or override a material record in memory. |
| class | `ElasticAnisotropic2DProperties` | 2D linear-elastic properties using engineering-strain Voigt notation. |
| class | `ElasticAnisotropic3DProperties` | 3D linear elasticity in engineering-strain Voigt notation. |
| class | `ElasticIsotropicProperties` | Isotropic linear-elastic material properties. |
| class | `ThermoElasticIsotropicProperties` | Isotropic thermoelastic and heat-conduction properties. |
| class | `TemperatureDependentThermoElasticProperties` | Isotropic thermoelastic properties containing constants or tables. |
| class | `TemperaturePropertyTable` | One material property tabulated against absolute temperature. |
| class | `ThermalConductivity` | Isotropic steady conduction without unrelated mechanical or capacity data. |
| function | `temperature_property(temperatures, values, **kwargs) -> TemperaturePropertyTable` | Create an inspectable temperature-dependent material property. |
| class | `FiberFrame` | Two independent structural directions for a woven reinforcement. |
| class | `MaterialFrame` | Right-handed orthonormal material frame in the reference configuration. |
| class | `OrientedMaterial` | One constitutive behavior combined with a separate material frame. |
| class | `OrientedSheetMaterial` | Flat sheet with a constant reference frame. Plastic history stays in material axes. |
| function | `fiber_frame(warp, weft, *, name: str = 'fiber_frame') -> FiberFrame` | Build two independent reference yarn directions. |
| function | `material_frame(primary, secondary = None, *, normal = None, name: str = 'material_frame', evolution: str = 'fixed') -> MaterialFrame` | Build a checked right-handed orthonormal material frame from axes. |
| function | `oriented(material, orientation: MaterialFrame, *, name: str \| None = None) -> OrientedMaterial \| OrientedSheetMaterial` | Assign elastic stiffness or a plane-stress sheet to a reference frame. |
| class | `LaminateResponse` | Classical-laminate generalized forces plus recoverable ply fields. |
| class | `LaminateSection` | Ordered composite plies evaluated by classical laminate theory. |
| class | `Ply` | One named lamina with a material, thickness, and section orientation. |
| class | `PlyPointResult` | Strain and stress at one stable laminate section point. |
| class | `SectionPoint` | Stable through-thickness integration-point identity. |
| function | `laminate(plies: Sequence[Ply], *, name: str = 'laminate', reference_surface_offset: float = 0.0, source: str = 'user_defined', metadata: Mapping[str, object] \| None = None) -> LaminateSection` | Create an ordered laminate section without coupling it to an element. |
| function | `laminate_from_abaqus_section(section, materials_by_name: Mapping[str, object], *, reviewed_by: str, name: str \| None = None) -> LaminateSection` | Lower one reviewed Abaqus composite-section inventory. |
| function | `ply(material, thickness: float, *, angle: float = 0.0, name: str = 'ply', integration_points: int = 3, transverse_shear: tuple[float, float] \| None = None) -> Ply` | Create a ply with angle in degrees and optional local moduli (G13, G23). |
| function | `transformed_reduced_stiffness(stiffness_voigt, angle_degrees: float) -> np.ndarray` | Rotate one planar engineering-Voigt stiffness into section axes. |
| function | `validate_material_record(name: str, record: dict) -> None` | Validate one material-centered library record. |

## `agentfem.constitutive`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `BarlatLianPlasticity(*, young, poisson, r0, r45, r90, exponent, plastic_strain, yield_stress)` | Plane-stress sheet in rolling (X) and transverse (Y) axes. |
| class | `Hill48Plasticity(*, young, poisson, ratios, plastic_strain, yield_stress)` | Tabulated finite-strain Hill plasticity; accepts material data, not a steel grade. |
| class | `ConstitutiveCapability` | What a material capability can truthfully do in this release. |
| function | `capabilities() -> tuple[ConstitutiveCapability, ...]` | Return all constitutive capabilities in stable name order. |
| function | `capability(name: str) -> ConstitutiveCapability` | Return one capability or raise with the available names. |
| class | `CreepPlasticityMaterial` | Compose one creep branch with existing isotropic J2 or Chaboche. |
| class | `CreepPlasticityState` | Public AgentFEM object. |
| class | `CreepPlasticityUpdate` | Public AgentFEM object. |
| class | `FirstPiolaTangentEnvelope` | Declared symmetric dP/dF envelope over a principal-stretch domain. |
| class | `VumatBatchInput` | Complete legacy VUMAT input; no missing channel is filled implicitly. |
| class | `VumatBatchOutput` | Uncommitted local response. Missing optional energy remains unavailable. |
| class | `CompiledVumat(path, *, state_schema, properties, material_name, identity)` | One loaded library; one native call per block, never per material point. |
| function | `compile_vumat(source, *, state_schema, properties, cache_directory, material_name = 'USER_MATERIAL', trusted = False, compiler = 'gfortran')` | Compile explicitly trusted legacy VUMAT source; no solve-time downloads. |
| class | `NativeLibraryBundle` | Public AgentFEM object. |
| function | `build_native_libraries(manifest, *, cache_directory, trusted = False, compiler = 'gfortran', timeout = 180)` | Build a reviewed GNU Fortran bundle on macOS/Linux/WSL2. |
| class | `CompiledCorotationalIncrement(bundle, target)` | Bind an explicitly built polar_increment C ABI, keeping its library alive. |
| class | `StrainHistoryRuntime(manifest, *, parameters, density, cache_directory, trusted = False, workers = 1, cell_workers = 1, compiler = 'gfortran', tile_size = None, fuse_viscosity = False, direct_stretch = False)` | Experimental 3D strain-history source and optional fused Hex execution. |
| class | `ExplicitUserMaterial` | A named, restart-identifiable batch response without synthetic tangent. |
| function | `explicit_user_material(*, state_schema, update, identity, name = 'user_explicit_material', increment_limit = None, increment_policy_identity = None, density = None)` | Public AgentFEM object. |
| class | `ArrheniusPowerLawCreep` | Temperature-dependent Mises power-law creep. |
| class | `CreepDamageState` | Local creep strain and scalar continuum-damage state. |
| class | `CreepDamageUpdate` | Accepted material-point increment from a creep-damage law. |
| class | `CreepHistory` | Integrated piecewise-constant stress history. |
| class | `ImplicitCreepBatchUpdate` | Vectorized backward-Euler updates for one homogeneous material region. |
| class | `ImplicitCreepState` | Committed small-strain creep state at one integration point. |
| class | `ImplicitCreepUpdate` | Backward-Euler material-point update and consistent tangent. |
| class | `IsotropicPowerLawCreepMaterial` | Backward-compatible power-law material identity and construction. |
| class | `IsotropicCreepMaterial` | Isotropic elasticity with a supported monotone Mises creep branch. |
| class | `KachanovRabotnovCreep` | Classical scalar Kachanov--Rabotnov creep-damage coupling. |
| class | `ModifiedThetaProjection` | Three-parameter modified-theta representation of a creep curve. |
| class | `PowerLawCreep` | Mises time-hardening creep law. |
| class | `SinhCreep` | Stress-sensitive hyperbolic-sine Mises creep law. |
| function | `integrate_stress_history(law: PowerLawCreep, times, interval_stresses) -> CreepHistory` | Integrate a piecewise-constant scalar or tensor stress history. |
| function | `isotropic_power_law(*, young: float \| None = None, poisson: float \| None = None, density: float \| None = None, elastic: ElasticIsotropicProperties \| ThermoElasticIsotropicProperties \| TemperatureDependentThermoElasticProperties \| None = None, coefficient: float, stress_exponent: float, time_exponent: float = 0.0, reference_stress: float = 1.0, reference_time: float = 1.0, activation_time: float = 0.0, time_integration: str = 'endpoint', name: str = 'isotropic power-law creep') -> IsotropicPowerLawCreepMaterial` | Create one Abaqus-style material record with elastic and creep data. |
| function | `isotropic_sinh(*, coefficient: float, stress_scale: float, exponent: float = 1.0, reference_time: float = 1.0, activation_time: float = 0.0, young: float \| None = None, poisson: float \| None = None, density: float \| None = None, elastic: ElasticIsotropicProperties \| ThermoElasticIsotropicProperties \| TemperatureDependentThermoElasticProperties \| None = None, name: str = 'isotropic hyperbolic-sine creep') -> IsotropicCreepMaterial` | Build a small-strain backward-Euler hyperbolic-sine creep material. |
| function | `isotropic_arrhenius_power_law(*, young: float \| None = None, poisson: float \| None = None, density: float \| None = None, elastic: ElasticIsotropicProperties \| ThermoElasticIsotropicProperties \| TemperatureDependentThermoElasticProperties \| None = None, coefficient: float, stress_exponent: float, activation_energy: float, reference_temperature: float, time_exponent: float = 0.0, reference_stress: float = 1.0, reference_time: float = 1.0, gas_constant: float = 8.31446261815324, activation_time: float = 0.0, time_integration: str = 'endpoint', name: str = 'isotropic Arrhenius power-law creep') -> IsotropicPowerLawCreepMaterial` | Create elasticity plus a globally consumable Arrhenius creep law. |
| function | `anisotropic_stress_2d(displacement, properties: ElasticAnisotropic2DProperties, *, study = None, orientation = None)` | 2D anisotropic stress from engineering-strain Voigt stiffness. |
| function | `anisotropic_stress_3d(displacement, properties: ElasticAnisotropic3DProperties, *, study = None, orientation = None)` | 3D anisotropic stress with an optional independent material frame. |
| function | `anisotropic_elastic_2d(*, stiffness_voigt, density: float, name: str = 'anisotropic elastic 2D') -> ElasticAnisotropic2DProperties` | Create 2D anisotropic linear-elastic properties. |
| function | `anisotropic_elastic_3d(*, stiffness_voigt, density: float, name: str = 'anisotropic elastic 3D') -> ElasticAnisotropic3DProperties` | Create 3D anisotropic elasticity in engineering Voigt notation. |
| function | `estimate_elastic_wave_speeds(material) -> tuple[float, float]` | Return approximate ``(pressure_speed, shear_speed)`` for a material. |
| function | `isotropic_stress(displacement, properties: ElasticIsotropicProperties, *, study = None, temperature = None)` | Small-strain isotropic stress, ``sigma(u)``. |
| function | `isotropic_elastic(*, young: float, density: float, poisson: float, name: str = 'isotropic elastic') -> ElasticIsotropicProperties` | Create isotropic linear-elastic properties. |
| function | `thermal_expansion_stress(temperature, properties, *, study = None, dimension = None)` | Return positive ``C:epsilon_thermal`` for an equivalent thermal load. |
| function | `thermal_strain(temperature, properties, *, dimension: int)` | Return isotropic free thermal strain ``alpha (T-T_ref) I``. |
| function | `thermoelastic(*, young: float, density: float, poisson: float, thermal_expansion: float, conductivity: float, specific_heat: float, reference_temperature: float = 293.15, name: str = 'isotropic thermoelastic') -> ThermoElasticIsotropicProperties` | Create one material record for sequential thermal-stress workflows. |
| function | `temperature_dependent_thermoelastic(*, young, density: float, poisson, thermal_expansion, conductivity, specific_heat, reference_temperature: float = 293.15, name: str = 'temperature-dependent isotropic thermoelastic') -> TemperatureDependentThermoElasticProperties` | Create tabulated properties for sequential thermo-mechanics. |
| function | `thermoelastic_stress(displacement, temperature, properties, *, study = None)` | Small-strain isotropic stress including thermal eigenstrain. |
| function | `orthotropic_plane_stress_2d(*, ex: float, ey: float, nuxy: float, gxy: float, density: float, name: str = 'orthotropic plane-stress elastic 2D') -> ElasticAnisotropic2DProperties` | Create 2D orthotropic plane-stress elastic properties. |
| function | `orthotropic_elastic_3d(*, ex: float, ey: float, ez: float, nuxy: float, nuxz: float, nuyz: float, gxy: float, gxz: float, gyz: float, density: float, name: str = 'orthotropic elastic 3D') -> ElasticAnisotropic3DProperties` | Create a reciprocal, positive-definite 3D orthotropic material. |
| function | `stress(displacement, properties, *, study = None, temperature = None)` | Dispatch to the matching elastic stress relation. |
| function | `stress_from_strain(strain_tensor, properties, *, study = None, temperature = None)` | Return elastic stress from an explicit strain tensor. |
| class | `DecoupledFabricSurface` | Independent yarn tension, trellising shear, and bending channels. |
| class | `DecoupledFibrousShell` | Provider-neutral local law for a fibre-specific shell layer. |
| class | `FabricFormingAssessment` | Dimensionless utilization report for declared forming limits. |
| class | `FabricFormingLimits` | User-declared forming limits, separate from constitutive calibration. |
| class | `FabricKinematics` | Non-orthogonal warp/weft surface deformation measures. |
| class | `FabricLayer` | One named computational layer in a shared-kinematics stack. |
| class | `FabricLayerResponse` | Stable identity and local response of one stack layer. |
| class | `FabricMembraneExpressions` | Symbolic observables used by the global woven-membrane provider. |
| class | `FabricStack` | Named layers sharing one surface deformation. |
| class | `FabricStackResponse` | Per-layer response without inventing one ambiguous aggregate frame. |
| class | `FabricSurfaceResponse` | Local generalized resultants, tangent, energy, and physical measures. |
| class | `FibrousShellExpressions` | Symbolic generalized shell energy and conjugate resultants. |
| class | `FibrousShellResponse` | Local shell channels without prescribing an element technology. |
| class | `SurfaceConstitutive` | Extension contract for a local surface constitutive response. |
| class | `TabulatedResponse` | Piecewise-linear scalar constitutive channel with an energy primitive. |
| function | `decoupled_fabric_surface(*, frame: FiberFrame, warp_tension: TabulatedResponse, weft_tension: TabulatedResponse, shear: TabulatedResponse, bending_stiffness, tension_only: bool = True, name: str = 'fabric_surface') -> DecoupledFabricSurface` | Public AgentFEM object. |
| function | `decoupled_fibrous_shell(membrane: DecoupledFabricSurface, *, transverse_shear_stiffness, in_plane_bending_stiffness, normal_bending_stiffness, name: str = 'fibrous_shell') -> DecoupledFibrousShell` | Create a local fibrous-shell law with four independent energy channels. |
| function | `fabric_forming_limits(*, warp_tensile_strain: float \| None = None, weft_tensile_strain: float \| None = None, trellising_angle: float \| None = None, angle_unit: str = 'degree', in_plane_curvature: float \| None = None, normal_curvature: float \| None = None) -> FabricFormingLimits` | Create forming-screening limits with an explicit angle unit. |
| function | `fabric_layer(material: DecoupledFabricSurface, *, name: str, physical_layer_ids = ()) -> FabricLayer` | Create one named layer for a shared-kinematics fabric stack. |
| function | `fabric_membrane_internal_virtual_work(displacement, test, material: DecoupledFabricSurface, *, measure = None)` | Return the in-plane fabric membrane residual from stored energy. |
| function | `fabric_stack(layers, *, name: str = 'fabric_stack') -> FabricStack` | Create a checked multilayer fabric asset with stable layer identities. |
| function | `tabulated_response(abscissa, ordinate, *, name: str = 'response', symmetry: str = 'none', extrapolation: str = 'error') -> TabulatedResponse` | Public AgentFEM object. |
| class | `CompositeStrengths2D` | Plane-stress unidirectional-ply strengths in material axes. |
| class | `Hashin2D` | Plane-stress Hashin fibre/matrix initiation indices. |
| class | `LaminateFailureAssessment` | Stable section-point assessments and the governing laminate location. |
| class | `MaximumStress2D` | Sign-aware maximum-stress screening for a plane-stress ply. |
| class | `PlyFailureAssessment` | Per-mode initiation indices and proportional first-failure factor. |
| class | `PlyFailureCriterion` | Extension contract for one material-axis ply failure surface. |
| class | `PlyPointFailureAssessment` | One laminate section point assessed in its ply material frame. |
| class | `TsaiWu2D` | Plane-stress Tsai--Wu surface with explicit normalized interaction. |
| function | `assess_laminate_failure(section, response, strengths: CompositeStrengths2D \| Mapping[str, CompositeStrengths2D], *, criterion: str \| PlyFailureCriterion = 'hashin_2d') -> LaminateFailureAssessment` | Assess all recovered section points in their named ply material axes. |
| function | `assess_ply_failure(material_stress, strengths: CompositeStrengths2D, *, criterion: str \| PlyFailureCriterion = 'hashin_2d') -> PlyFailureAssessment` | Assess one plane-stress material-axis state without evolving damage. |
| function | `composite_strengths_2d(*, xt: float, xc: float, yt: float, yc: float, s12: float, name: str = 'composite_strengths_2d') -> CompositeStrengths2D` | Create the common five-strength plane-stress ply contract. |
| class | `BasquinCurve` | Fully reversed stress-life curve ``sigma_a = sigma_f' (2N)^b``. |
| class | `FatigueAssessment` | Auditable stress-life assessment derived from one scalar history. |
| class | `FatigueBlock` | One constant-amplitude block for cumulative-damage assessment. |
| class | `StressCycle` | One rainflow-counted stress cycle or residual half-cycle. |
| class | `TabulatedSNCurve` | Log-log interpolated S-N data with explicit extrapolation policy. |
| function | `assess_history(history, curve, *, ultimate_strength: float \| None = None, source: str \| None = None) -> FatigueAssessment` | Return cycles, Miner damage, and repeated-history life together. |
| function | `assess_result_history(result, history_name: str, curve, *, ultimate_strength: float \| None = None) -> FatigueAssessment` | Assess one named ``SimulationResult`` history with provenance. |
| function | `damage_from_history(history, curve, *, ultimate_strength: float \| None = None) -> float` | Rainflow count a stress history and apply Palmgren-Miner damage. |
| function | `goodman_amplitude(stress_amplitude: float, mean_stress: float, ultimate_strength: float) -> float` | Return fully reversed amplitude using the linear Goodman correction. |
| function | `life_scale_factor(blocks: Iterable[FatigueBlock], curve) -> float` | Return the number of repeated block sequences to Miner damage one. |
| function | `miner_damage(blocks: Iterable[FatigueBlock], curve) -> float` | Return Palmgren-Miner cumulative damage ``sum(n_i / N_i)``. |
| function | `rainflow_cycles(history) -> tuple[StressCycle, ...]` | Count full and residual half-cycles from a scalar stress history. |
| function | `turning_points(history) -> np.ndarray` | Return endpoints and local reversals from a scalar stress history. |
| class | `CoffinMansonBasquinCurve` | Total mechanical strain amplitude versus full cycles to failure. |
| class | `StrainCycle` | Rainflow cycle of one signed mechanical strain component. |
| class | `StrainLifeAssessment` | Auditable uncorrected strain-life Miner sum, not an engineering approval. |
| function | `assess_strain_history(history, curve: CoffinMansonBasquinCurve, *, strain_measure: str, source: str, mean_stress_correction: str) -> StrainLifeAssessment` | Count signed scalar total-mechanical-strain cycles and assess life. |
| class | `FiniteStrainJ2Logarithmic` | Multiplicative finite-strain J2 plasticity with Hencky elasticity. |
| function | `finite_strain_j2_logarithmic(*, young: float, poisson: float, yield_stress: float, hardening_modulus: float = 0.0, tangent_relative_step: float = 2e-06, tangent_evaluation: str = 'analytic_spectral', density: float \| None = None) -> FiniteStrainJ2Logarithmic` | Create the logarithmic finite-strain J2 material provider. |
| class | `SaintVenantKirchhoffProperties` | Public AgentFEM object. |
| function | `saint_venant_kirchhoff(*, young: float, poisson: float, density: float \| None = None, plane_stress: bool = False, name: str = 'Saint-Venant--Kirchhoff') -> SaintVenantKirchhoffProperties` | Create explicit geometrically nonlinear elastic material parameters. |
| class | `FiniteStrainKinematics` | Standard total-Lagrangian kinematics derived from one displacement. |
| class | `MixedNeoHookeanProperties` | Isochoric Neo-Hookean solid with an independent pressure field. |
| class | `MooneyRivlinProperties` | Two-parameter isotropic Mooney-Rivlin finite-strain solid. |
| class | `NeoHookeanProperties` | Compressible Neo-Hookean parameters derived from ``E`` and ``nu``. |
| class | `PlaneStressNeoHookeanProperties` | Compressible Neo-Hookean membrane with locally relaxed thickness. |
| function | `kinematics(displacement) -> FiniteStrainKinematics` | Return the standard finite-strain kinematic measures for ``u``. |
| function | `mooney_rivlin(*, shear_modulus: float, first_invariant_fraction: float, bulk_modulus: float, density: float \| None = None, name: str = 'compressible Mooney-Rivlin') -> MooneyRivlinProperties` | Create a three-dimensional compressible Mooney-Rivlin solid. |
| function | `mooney_rivlin_plane_stress(*, shear_modulus: float, first_invariant_fraction: float, density: float \| None = None, name: str = 'incompressible plane-stress Mooney-Rivlin') -> MooneyRivlinProperties` | Create the exact incompressible sheet reduction of Eq. (17). |
| function | `mixed_condensed_energy_value(deformation_gradient, properties: MixedNeoHookeanProperties) -> float` | Evaluate the pressure-eliminated quadratic-volumetric energy. |
| function | `mixed_neo_hookean(*, young: float \| None = None, poisson: float \| None = None, shear_modulus: float \| None = None, bulk_modulus: float \| None = None, density: float \| None = None, name: str = 'mixed Neo-Hookean') -> MixedNeoHookeanProperties` | Create a quadratic-volumetric mixed Neo-Hookean material. |
| function | `neo_hookean(*, young: float, poisson: float, density: float \| None = None, name: str = 'compressible Neo-Hookean') -> NeoHookeanProperties` | Create a compressible Neo-Hookean material. |
| function | `neo_hookean_plane_stress(*, young: float, poisson: float, density: float \| None = None, name: str = 'plane-stress compressible Neo-Hookean') -> PlaneStressNeoHookeanProperties` | Create a finite-strain plane-stress Neo-Hookean membrane material. |
| function | `plane_stress_first_piola_value(deformation_gradient, properties: PlaneStressNeoHookeanProperties) -> np.ndarray` | Return the condensed numerical in-plane first Piola stress. |
| function | `plane_stress_out_of_plane_first_piola_from_gradient(F, properties: PlaneStressNeoHookeanProperties)` | Return the condensed ``P33`` residual for diagnostics and tests. |
| function | `plane_stress_thickness_stretch_value(deformation_gradient, properties: PlaneStressNeoHookeanProperties, *, tolerance: float = 1e-12, maximum_iterations: int = 30) -> float` | Solve the local ``P33=0`` condition for one numerical 2x2 ``F``. |
| function | `plane_stress_uniaxial_deformation_gradient(axial_stretch: float, properties: PlaneStressNeoHookeanProperties \| MooneyRivlinProperties, *, tolerance: float = 1e-12, maximum_iterations: int = 30) -> np.ndarray` | Return homogeneous uniaxial ``F2`` with traction-free lateral faces. |
| function | `supports_hyperelastic_study(properties, *, dimension: int, assumption) -> bool` | Return whether one material has a formulation for the declared Study. |
| class | `FiberDamageProperties` | Compressible Neo-Hookean matrix with independent tensile fibers. |
| class | `MatrixDamageProperties` | Isotropic degradation driven by the undamaged energy per reference volume. |
| function | `fiber_damage(*, matrix, directions, stiffness, onset_energy, failure_energy, name = 'tensile fiber damage') -> FiberDamageProperties` | Give one unit reference direction, modulus and two energy densities per family. |
| function | `matrix_damage(*, matrix, onset_energy, failure_energy, name = 'isotropic matrix damage') -> MatrixDamageProperties` | Specify the onset and total dissipated energy densities of the matrix. |
| class | `MaterialPointBatchResult` | Responses from one atomic integration-point constitutive update. |
| class | `MaterialQuadratureResponse` | Quadrature assembly fields sharing one typed state transaction. |
| class | `SmallStrainMaterialQuadratureResponse` | Rollback-safe local state and fields for a generic small-strain material. |
| function | `update_material_points(material: UserMaterial \| QuadratureMaterialMap, state: MaterialQuadratureState, *, deformation_gradient_old, deformation_gradient_new, time: float, time_increment: float, properties = (), temperature = None, temperature_increment = None, field_variables = None, commit: bool = False, max_batch_points: int = 1024, plane_stress: PlaneStressReduction \| None = None) -> MaterialPointBatchResult` | Update every local quadrature point as one rollback-safe transaction. |
| class | `PlaneStressDruckerPrager` | Cone q + a tr(sigma) <= k, tension positive, q = von Mises. |
| class | `AssociatedDruckerPrager` | Smooth cone a tr(sigma)+b q = intercept+hardening*p, p=integral sqrt(2/3 dPE:dPE). |
| class | `IsochoricDruckerPrager` | UFL perfect-plastic return at fixed effective mean stress. |
| class | `ModifiedCamClay` | Shifted Cam-Clay cap with constant shear and exponential volumetric elasticity. |
| class | `ThermalLemaitreDamage` | J2 plastic flow, linear hardening and scalar damage before rupture. |
| class | `FixedPlaneTension` | Linear tensile softening in series with isotropic elasticity. |
| class | `PressureScaledVoceJ2` | Radial return for a shared modulus and strength scaling. |
| class | `ChabocheCombinedHardening` | Small-strain J2 plasticity with nonlinear combined hardening. |
| class | `ChabocheState` | History for small-strain combined isotropic/kinematic hardening. |
| class | `J2LinearIsotropicHardening` | Rate-independent von Mises plasticity with linear isotropic hardening. |
| class | `J2TabulatedIsotropicHardening` | Small-strain J2 with an explicit monotone yield-stress/plastic-strain table. |
| class | `J2PlasticState` | History variables for small-strain isotropic J2 plasticity. |
| class | `J2Update` | Result of one radial-return material-point update. |
| class | `PlasticEnergyIncrement` | One accepted plastic substep written as an explicit energy ledger. |
| class | `TabulatedIsotropicHardening` | Piecewise-linear yield radius as a function of equivalent plastic strain. |
| class | `UniaxialPlasticState` | History variables for the exact one-dimensional counterpart. |
| function | `chaboche(*, young: float, poisson: float, yield_stress: float, backstresses: Iterable[tuple[float, float]], isotropic_saturation: float = 0.0, isotropic_rate: float = 0.0, isotropic_hardening: TabulatedIsotropicHardening \| None = None, name: str = 'Chaboche combined hardening') -> ChabocheCombinedHardening` | Create a combined-hardening material from ``(C, gamma)`` pairs. |
| function | `update_uniaxial(total_strain: float, material: _J2IsotropicHardening, state: UniaxialPlasticState \| None = None) -> tuple[float, UniaxialPlasticState]` | Return stress and state for a one-dimensional isotropic material test. |
| function | `von_mises(stress) -> float` | Return ``sqrt(3/2 s:s)`` for a symmetric Cauchy stress. |
| class | `ChabocheQuadratureState` | Committed/trial integration-point state for combined-hardening J2. |
| class | `CreepQuadratureState` | Committed/trial integration-point state for implicit 3D creep. |
| class | `J2QuadratureState` | Committed/trial integration-point state for 3D small-strain J2. |
| class | `MaterialQuadratureState` | Schema-lowered committed/trial state for one material provider. |
| class | `QuadratureField` | A DOLFINx quadrature function with an explicit NumPy point view. |
| class | `QuadratureMaterialMap` | Cell-region material dispatch shared by stateful solid procedures. |
| class | `QuadratureTransaction` | Shared trial/commit/rollback contract for integration-point state. |
| function | `j2_quadrature_state(domain, material, *, degree: int = 2, scheme: str = 'default')` | Create the quadrature state matching one homogeneous J2 family. |
| function | `load_portable_quadrature_state(path, state, *, material = None) -> None` | Collectively restore committed state under a changed MPI partition. |
| function | `save_portable_quadrature_state(path, state, *, material = None) -> Path` | Collectively save committed state by physical cell and point identity. |
| class | `AbaqusUserMaterialBridge` | Truthful capability description for an intended UMAT/UHYPER adapter. |
| class | `BatchedUserMaterial` | Optional vectorized extension of the scalar finite-strain contract. |
| class | `MaterialPointBatchInput` | Ordered finite-strain material-point updates for one atomic call. |
| class | `MaterialPointBatchOutput` | Ordered responses from one finite-strain provider batch call. |
| class | `MaterialPointInput` | Solver-neutral finite-strain input for one material-point update. |
| class | `MaterialPointOutput` | Constitutive response returned to a nonlinear finite-element driver. |
| class | `MaterialStateSchema` | Named layout for portable, auditable material internal variables. |
| class | `MaterialStateVariable` | One named entry in a solver-neutral material state vector. |
| class | `MaterialTangentCheck` | Numerical-differentiation evidence for one declared material tangent. |
| class | `MaterialTangentConvention` | Declared stress/kinematic pair represented by a material Jacobian. |
| class | `UserMaterial` | Protocol implemented by native or adapted material-point models. |
| function | `check_material_tangent(material: UserMaterial, point: MaterialPointInput, *, relative_step: float = 1e-07, tolerance: float = 1e-05) -> MaterialTangentCheck` | Compare a declared ``dP/dF`` against fixed-state finite differences. |
| function | `validated_material_batch_update(material: UserMaterial, request: MaterialPointBatchInput) -> MaterialPointBatchOutput` | Evaluate a provider batch, falling back to the scalar contract. |
| function | `validated_material_update(material: UserMaterial, point: MaterialPointInput) -> MaterialPointOutput` | Run one material update and verify the complete solver contract. |
| class | `MaterialPointArrayBatchInput` | Read-only finite-strain arrays sharing one schema, time and parameter set. |
| class | `MaterialPointArrayBatchOutput` | Stress, declared tangent and uncommitted state in matching point order. |
| function | `validated_material_array_batch_update(material: UserMaterial, request: MaterialPointArrayBatchInput) -> MaterialPointArrayBatchOutput` | Validate one columnar batch; failures never silently fall back. |
| class | `SmallStrainPlaneStress(material, *, reduction: PlaneStressReduction, embedded_axis = None)` | Adapt a full 3D update to xy plane stress (scalar thickness solve). |
| class | `PlaneStressReduction` | Explicit reflection-symmetric planar assumption and local solve policy. |
| class | `PlaneStressPointResponse` | Uncommitted original 3D material response plus its planar reduction. |
| class | `PlaneStressTangentCheck` | Fixed-old-state numerical evidence for the reduced 4-by-4 derivative. |
| function | `reduce_plane_stress(material, point: MaterialPointInput, *, reduction: PlaneStressReduction)` | Solve P33=0 with fixed old state/time and condense the discrete tangent. |
| function | `check_plane_stress_tangent(material, point: MaterialPointInput, *, reduction: PlaneStressReduction, relative_step: float = 1e-06, tolerance: float = 1e-05) -> PlaneStressTangentCheck` | Check the reduced derivative by independently resolving each perturbation. |
| class | `MaterialRotationCheck` | Measured covariance of one discrete update, not global objectivity proof. |
| function | `check_material_rotation(material, point: MaterialPointInput, rotation, *, state_frames: Mapping[str, str], old_rotation = None, tolerance: float = 1e-08, stress_scale: float \| None = None, state_scales: Mapping[str, float] \| None = None) -> MaterialRotationCheck` | Check stress, dP/dF and named history under declared observer rotations. |
| class | `MaterialApplicabilityError(status: str, message: str) -> None` | A material refused to extrapolate or accepted state was invalid. |
| class | `MaterialParameter` | One named, unit-aware constitutive parameter. |
| class | `MaterialParameterSchema` | Stable named parameter layout for native and external materials. |
| class | `SmallStrainMaterialPointBatchInput` | Vectorized request for all local points owned by one provider call. |
| class | `SmallStrainMaterialPointBatchOutput` | Validated vectorized constitutive response. |
| class | `SmallStrainMaterialPointInput` | One three-dimensional small-strain constitutive update request. |
| class | `SmallStrainMaterialPointOutput` | Stress, consistent tangent, state, energy and diagnostics for one point. |
| class | `SmallStrainMaterialTangentCheck` | Public AgentFEM object. |
| class | `SmallStrainUserMaterial` | Scalar update protocol implemented by native or external providers. |
| function | `check_small_strain_material_tangent(material: SmallStrainUserMaterial, point: SmallStrainMaterialPointInput, *, relative_step: float = 1e-07, tolerance: float = 1e-05) -> SmallStrainMaterialTangentCheck` | Check the discrete ``d sigma / d epsilon`` at fixed old state. |
| function | `small_strain_matrix_to_tensor(matrix, convention: MaterialTangentConvention) -> np.ndarray` | Expand a declared 6x6 small-strain tangent to a minor-symmetric tensor. |
| function | `small_strain_tangent_convention(*, shear_convention: str = 'tensor') -> MaterialTangentConvention` | Return the canonical 3D Cauchy/small-strain matrix convention. |
| function | `validated_small_strain_batch_update(material: SmallStrainUserMaterial, request: SmallStrainMaterialPointBatchInput, *, require_usable: bool = True) -> SmallStrainMaterialPointBatchOutput` | Use a provider batch kernel when available, otherwise a scalar fallback. |
| function | `validated_small_strain_update(material: SmallStrainUserMaterial, point: SmallStrainMaterialPointInput, *, require_usable: bool = True) -> SmallStrainMaterialPointOutput` | Run one update and fail closed on schema or convention drift. |
| class | `ArrheniusShift` | Arrhenius time-temperature shift factor. |
| class | `GeneralizedMaxwell` | Small-strain generalized-Maxwell relaxation spectrum. |
| class | `IsotropicGeneralizedMaxwell` | Small-strain isotropic generalized-Maxwell solid for global FEM. |
| class | `IsotropicHarmonicModuli` | Complex isotropic moduli at one angular frequency. |
| class | `IsotropicMaxwellUpdate` | One exact tensor-valued generalized-Maxwell trial update. |
| class | `MaxwellState` | Committed state for a generalized-Maxwell material point. |
| class | `PronyFit` | Deterministic fixed-spectrum relaxation fit with validation evidence. |
| class | `ViscoelasticUpdate` | One trial material-point update that can be committed atomically. |
| class | `WLFShift` | Williams--Landel--Ferry time-temperature shift factor. |
| function | `fit_relaxation_prony(time, modulus, relaxation_times, *, nonnegative: bool = True, name: str = 'fitted_prony_series') -> PronyFit` | Fit a relaxation spectrum for user-declared relaxation times. |
| function | `isotropic_generalized_maxwell(**kwargs) -> IsotropicGeneralizedMaxwell` | Create an isotropic tensor Prony solid from instantaneous properties. |
| function | `standard_linear_solid(*, equilibrium_modulus: float, relaxing_modulus: float, relaxation_time: float, shift: WLFShift \| ArrheniusShift \| None = None, name: str = 'standard_linear_solid') -> GeneralizedMaxwell` | Create a standard linear solid as one Maxwell branch in parallel. |
| class | `SmallStrainExplicitMaterial` | Provider plus density and an upper elastic tangent for stable time steps. |
| function | `explicit_small_strain_j2(material, *, density)` | Adapt the existing radial-return J2 model without duplicating its law. |

## `agentfem.eigenstrains`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `ThermalEigenstrain` | Isotropic free strain driven by an explicit temperature field. |
| class | `PrescribedEigenstrain` | Explicit stress-free strain tensor supplied by an expert workflow. |
| function | `thermal(temperature, *, name: str = 'thermal_eigenstrain', thermal_expansion = None, reference_temperature = None) -> ThermalEigenstrain` | Create isotropic free strain. For J2, supply constant α and T_ref here. |
| function | `prescribed(value, *, name: str = 'prescribed_eigenstrain', source: str = 'prescribed') -> PrescribedEigenstrain` | Create a checked expert-defined eigenstrain source. |

## `agentfem.constraints`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `ConstraintCapabilities` | Solver-facing capability contract for one kinematic constraint. |
| class | `ConstraintDualEvidence` | Provider-owned force and optional work-conjugate coordinate. |
| class | `ConstraintWorkEvidence` | Accepted-path work owned by one constraint provider. |
| function | `constraint_dual(constraint, *, force, coordinate = None, resultant = None, distribution = None, diagnostics = None, role = 'mpc_constraint', source = 'provider_dual', complete = True) -> ConstraintDualEvidence` | Create provider evidence tied to one named constraint asset. |
| function | `constraint_work(constraint, *, value, integration, sample_count, role = 'mpc_constraint', source = 'provider_accepted_path', complete = True, diagnostics = None) -> ConstraintWorkEvidence` | Create accepted-path work evidence tied to one named constraint. |
| function | `collect_provider_duals(constraints, problem, *, extra = ()) -> tuple[ConstraintDualEvidence, ...]` | Collect converged dual evidence from active constraint providers. |
| class | `DirichletConstraint` | Strong Dirichlet constraint and its optional mutable value object. |
| class | `RigidModeAudit` | Rank test of strong constraints against analytical rigid modes. |
| function | `rigid_mode_audit(target, constraints, *, tolerance: float = 1e-10) -> RigidModeAudit` | Report rigid translations/rotations removed by strong constraints. |
| class | `TimeDependentDirichlet` | Dirichlet constraint driven by an amplitude. |
| class | `RemoteDisplacementConstraint` | Rigid boundary motion prescribed about a named reference point. |
| class | `PrescribedValuePath` | Scale strong values or evaluate a normalized boundary history. |
| function | `prescribed_value_path(constraints) -> PrescribedValuePath` | Create a normalized load-factor driver from registered constraints. |
| function | `dirichlet_constraints(constraints) -> tuple[object, ...]` | Return concrete Dirichlet assets from nested model constraint sets. |
| function | `constraint_assets(constraints) -> tuple[object, ...]` | Return every concrete asset from nested constraint containers. |
| function | `scalar_dirichlet(V, marker = None, value = 0.0, *, location = None, on = None, name: str = 'dirichlet') -> DirichletConstraint` | Semantic wrapper for scalar essential boundary data. |
| function | `component_dirichlet(V, component: int, marker = None, value = 0.0, *, location = None, on = None, name: str = 'dirichlet') -> DirichletConstraint` | Semantic wrapper for vector-component essential boundary data. |
| function | `axisymmetric_plane_strain(displacement, *, value: float = 0.0, name: str = 'axisymmetric_plane_strain') -> DirichletConstraint` | Constrain ``u_z`` everywhere in an ``(r, z)`` meridian model. |
| function | `axisymmetric_axis(displacement, *, location = None, on = None, value: float = 0.0, name: str = 'axisymmetric_axis') -> DirichletConstraint` | Enforce radial regularity ``u_r=0`` on the revolution axis. |
| function | `dirichlet(V, marker = None, value = 0.0, *, component: int \| None = None, location = None, on = None, name: str = 'dirichlet') -> DirichletConstraint` | Create scalar or component-wise Dirichlet data from one entry point. |
| function | `time_dependent_component_dirichlet(target, component: int, marker = None, value = None, *, amplitude = None, location = None, on = None, name: str = 'time_dependent_dirichlet') -> TimeDependentDirichlet` | Create a component-wise Dirichlet constraint driven by an amplitude. |
| function | `time_dependent_scalar_dirichlet(target, marker = None, value = None, *, amplitude = None, location = None, on = None, name: str = 'time_dependent_dirichlet') -> TimeDependentDirichlet` | Create a scalar Dirichlet constraint driven by an amplitude. |
| function | `apply_dirichlet_bcs(function, bcs) -> None` | Apply strong Dirichlet boundary conditions to a function vector. |
| function | `fixed(target, *, location = None, on = None, value = 0.0, components: int \| tuple[int, ...] \| list[int] \| None = None, name: str \| None = None) -> 'ConstraintSet'` | Create fixed-value Dirichlet constraints for an application field. |
| function | `hold_current(target, *, on, components = None, name = 'hold_current')` | Capture the current nodal values on a support, for example at tool removal. |
| function | `fixed_component(target, component: int, *, location = None, on = None, value = 0.0, name: str \| None = None)` | Create a fixed-value constraint for one vector component. |
| function | `symmetry(target, *, on = None, location = None, normal_axis: int \| str, value = 0.0, name: str \| None = None) -> 'ConstraintSet'` | Apply an axis-aligned solid-mechanics symmetry condition. |
| function | `roller(target, *, on = None, location = None, normal_axis: int \| str, value = 0.0, name: str \| None = None) -> 'ConstraintSet'` | Alias for an axis-aligned frictionless roller/support condition. |
| function | `pin(target, *, at, components = None, value = 0.0, tolerance: float = 1e-10, name: str = 'pin')` | Point support or a single scalar reference, e.g. pin(vp.pressure, at=(x, y)). |
| function | `fixed_all(target, *, location = None, on = None, value = 0.0, name: str \| None = None)` | Create a scalar/all-dof fixed-value constraint. |
| function | `prescribed(target, *, on = None, location = None, value = 0.0, component = None, components = None, name: str \| None = None)` | Create prescribed scalar or vector-component values. |
| function | `clamped(target, *, on = None, location = None, value = 0.0, name: str \| None = None)` | Fix all translations and, for a shell pair, all rotations on a support. |
| function | `prescribed_temperature(target, value, *, on = None, location = None, name: str \| None = None)` | Prescribe temperature on a named boundary. |
| function | `remote_displacement(target, *, reference_point, on = None, location = None, translation = None, rotation = None, system = None, name: str = 'remote_displacement') -> RemoteDisplacementConstraint` | Prescribe rigid translation/rotation of a solid boundary. |
| class | `PeriodicProjectionConstraint` | Projection-style periodic constraint for explicit field updates. |
| function | `periodic(target, *, master, slave, match_axis: str \| int = 0, method: str = 'projection', tolerance: float = 1e-12, name: str = 'periodic')` | Create a periodic constraint with an explicit method choice. |
| function | `periodic_projection(target, *, master, slave, match_axis: str \| int = 0, tolerance: float = 1e-12, name: str = 'periodic_projection') -> PeriodicProjectionConstraint` | Create component-wise dof pairs for projection-style periodicity. |
| function | `constraint_capabilities(constraint) -> ConstraintCapabilities \| None` | Return the public capability contract of a known constraint asset. |
| function | `constraint_balance_contract(constraints, *, provider_duals = (), provider_work = ()) -> dict[str, object]` | Describe whether strong-reaction force/work diagnostics are complete. |
| function | `validate_solver_compatibility(*, constraints, analysis: str, procedure: str \| None = None, comm_size: int = 1)` | Validate constraint/procedure compatibility before assembly or solve. |
| class | `PeriodicConstraintSpec` | Geometric description of a periodic constraint. |
| class | `ConstraintSet` | Collection of constraints used by assembly or field updates. |
| class | `AbaqusPeriodicConstraint` | Periodic equations controlled by prescribed or free reference dofs. |
| class | `AffineMacroGradientLift` | Exact full-DOF lift for independent macroscopic gradient changes. |
| class | `AffineReduction` | Sparse serial representation of ``u = T q + offset``. |
| class | `DeformationGradientPath` | Piecewise-linear macroscopic deformation-gradient history. |
| class | `DistributedAffineReduction` | Homogeneous correction space for a distributed affine constraint. |
| function | `abaqus_periodic_cell(target, *, nodes: AbaqusNodeTable, equations: AbaqusEquationSet, anchor_node: int, reference_nodes, deformation_gradient = None, deformation_gradient_path: DeformationGradientPath \| None = None, control_displacements = None, tolerance: float = 1e-09, name: str = 'abaqus_periodic_cell') -> AbaqusPeriodicConstraint` | Create exact periodic equations and explicit macro-control semantics. |
| function | `deformation_gradient_path(coordinates: Iterable[float], gradients: Iterable[Iterable[Iterable[float]]], *, name: str = 'deformation_gradient_path') -> DeformationGradientPath` | Create an inspectable unload/reload or non-proportional macro path. |
| class | `RectangularPeriodicMPC` | Exact rectangular periodic relation and construction diagnostics. |
| function | `rectangular_periodic_mpc(target, *, axes = None, bcs = (), tolerance: float \| None = None, name: str = 'rectangular_periodic_mpc') -> RectangularPeriodicMPC` | Constrain maximum faces of a rectangular mesh to minimum faces. |
| class | `LinearKinematicControl` | One scalar generalized coordinate ``q = sum(a_i u_i)``. |
| class | `PointKinematicTerm` | One coefficient multiplying one displacement component at a point. |
| function | `linear_kinematic_control(target, terms, *, name: str = 'linear_kinematic_control', unit: str \| None = None, tolerance: float = 1e-10) -> LinearKinematicControl` | Create a scalar control with a provider-owned conjugate reaction. |
| function | `point_kinematic_term(point, *, component: int, coefficient: float, name: str = 'point_displacement') -> PointKinematicTerm` | Create one readable term of a generalized displacement coordinate. |
| class | `ConstraintDualHistory` | Restartable force--coordinate evidence from accepted nonlinear states. |

## `agentfem.amplitudes`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `Amplitude` | Named scalar history function. |
| class | `AmplitudeAudit` | Portable endpoint and range evidence for one amplitude. |
| function | `as_amplitude(value, *, name: str = 'amplitude') -> Amplitude` | Convert a scalar, callable, or ``Amplitude`` into an ``Amplitude``. |
| function | `constant(value: float, *, name: str = 'constant') -> Amplitude` | Create a constant amplitude. |
| function | `ramp(start_value: float = 0.0, end_value: float = 1.0, *, start_time: float = 0.0, end_time: float = 1.0, name: str = 'ramp') -> Amplitude` | Create a clipped linear ramp amplitude. |
| function | `smooth_step(start_value: float = 0.0, end_value: float = 1.0, *, start_time: float = 0.0, end_time: float = 1.0, name: str = 'smooth_step') -> Amplitude` | Create a clipped half-cosine transition with zero endpoint slopes. |
| function | `quintic_step(start_value: float = 0.0, end_value: float = 1.0, *, start_time: float = 0.0, end_time: float = 1.0, name: str = 'quintic_step') -> Amplitude` | Clamped quintic transition with zero endpoint velocity/acceleration. |
| function | `tabular(times, values, *, name: str = 'tabular', left: float \| None = None, right: float \| None = None) -> Amplitude` | Create a linearly interpolated tabular amplitude. |
| function | `sine(amplitude: float = 1.0, frequency: float = 1.0, *, phase: float = 0.0, offset: float = 0.0, name: str = 'sine') -> Amplitude` | Create a sinusoidal amplitude. |
| function | `half_sine(duration: float, *, amplitude: float = 1.0, start: float = 0.0, name: str = 'half_sine') -> Amplitude` | Finite-duration sine pulse, exactly zero outside its declared support. |
| function | `gaussian_modulated_sine(amplitude: float, frequency: float, width: float, *, center: float \| None = None, phase: float = 0.0, name: str = 'gaussian_modulated_sine') -> Amplitude` | Create a Gaussian-windowed sinusoidal pulse. |
| class | `AmplitudeBasis` | Named, serializable loading modes with a declared coefficient order. |
| function | `basis(*components: Amplitude, name: str = 'amplitude_basis', coefficient_names: Sequence[str] \| None = None, coordinate_name: str = 'time', coordinate_unit: str \| None = 's', value_unit: str \| None = None) -> AmplitudeBasis` | Create a named basis for control, inverse, and transient studies. |
| class | `UniformPath` | Positive travel measured from a stage origin, one path tick per increment. |

## `agentfem.loads`

| Kind | Public object | Purpose |
| --- | --- | --- |
| function | `time_dependent_component_dirichlet(V, component: int, marker, time_function)` | Compatibility wrapper for time-dependent component Dirichlet constraints. |
| function | `apply_dirichlet_bcs(function, bcs) -> None` | Apply strong Dirichlet boundary conditions to a function vector. |
| function | `constant_time_function(value: float, name: str = 'constant') -> amplitudes.Amplitude` | Represent a constant value with the same interface as transient data. |
| class | `BodyLoad` | Domain source/body-force term for a weak form. |
| class | `GravityLoad` | Gravity body force ``rho g`` over a material domain. |
| class | `CentrifugalLoad` | Rotating-frame body force ``rho omega x (omega x r)`` outward. |
| class | `BoundaryLoad` | Boundary flux/traction term for a weak form. |
| class | `ShellEdgeMoment` | Dead generalized moment per reference edge length, conjugate to shell rotation. |
| class | `ShellFaceTraction` | Dead global traction per unit reference area on an offset shell face. |
| function | `shell_face_traction(value, *, signed_offset, domain, measure = ufl.dx, name = 'face_traction', thickness_mode = 'fixed_nominal')` | Apply a dead force per reference area using the selected shell face kinematics. |
| function | `shell_edge_moment(value, *, on, name = 'edge_moment')` | Apply a reference-edge couple to the global shell rotation parameters. |
| class | `PressureLoad` | Pressure load pulled back to a reference boundary measure. |
| class | `HydrostaticPressureLoad` | Pressure varying with elevation from a reference free surface. |
| class | `SurfaceResultantLoad` | A requested total force uniformly distributed over a reference boundary. |
| class | `DistributedCouplingLoad` | Force and moment distributed over a continuum surface. |
| class | `NeumannLoad` | Natural boundary condition applied through the weak-form right hand side. |
| class | `AmplitudeLoad` | A spatial load multiplied by one reusable scalar amplitude. |
| class | `LoadSet` | Ordered collection of weak-form load terms. |
| function | `load_assets(loads, *, unwrap_amplitudes: bool = False) -> tuple[object, ...]` | Return concrete loads from nested public load containers. |
| function | `body_load(value, measure = ufl.dx, *, name: str = 'body_load', domain = None, target = None) -> BodyLoad` | Create a domain source/body-force load. |
| function | `body_force(value, *, domain = None, target = None, measure = ufl.dx, system = None, name: str = 'body_force') -> BodyLoad` | Create a mechanical body-force load in global or local components. |
| function | `gravity(acceleration, *, density, domain = None, target = None, region = None, measure = None, system = None, name: str = 'gravity') -> GravityLoad` | Create a gravity load from acceleration and material density. |
| function | `centrifugal(angular_velocity, *, density, center = None, domain = None, target = None, region = None, measure = None, name: str = 'centrifugal') -> CentrifugalLoad` | Create the outward body force caused by constant angular velocity. |
| function | `heat_source(value, *, domain = None, target = None, measure = ufl.dx, name: str = 'heat_source') -> BodyLoad` | Create a volumetric heat-source load. |
| function | `boundary_load(value, measure = None, *, location = None, on = None, name: str = 'boundary_load') -> BoundaryLoad` | Create a generic natural boundary load. |
| function | `neumann(value, measure, *, name: str = 'neumann_load') -> NeumannLoad` | Create a Neumann force/flux/traction term for the weak RHS. |
| function | `with_amplitude(load, amplitude, *, domain = None, name: str \| None = None) -> AmplitudeLoad` | Drive an existing load by a scalar amplitude multiplier. |
| function | `traction(value, *, location = None, on = None, system = None, name: str = 'traction') -> BoundaryLoad` | Create a traction in global or an explicit local coordinate system. |
| function | `surface_force(resultant, *, location = None, on = None, reference_measure: float \| None = None, study = None, system = None, name: str = 'surface_force') -> SurfaceResultantLoad` | Distribute a reference-configuration force resultant over a boundary. |
| function | `distributing_coupling(force, *, moment = None, reference_point = None, location = None, on = None, system = None, name: str = 'distributing_coupling') -> DistributedCouplingLoad` | Distribute force/moment over a surface with tributary-area weighting. |
| function | `remote_force(force, *, reference_point, moment = None, location = None, on = None, system = None, name: str = 'remote_force') -> DistributedCouplingLoad` | Apply a reference-point force/moment through a continuum surface. |
| function | `pressure(value, *, location = None, on = None, normal = None, configuration: str = 'reference', displacement = None, name: str = 'pressure') -> PressureLoad` | Create inward pressure on a reference or current boundary. |
| function | `hydrostatic_pressure(*, density, gravity, reference_point, reference_pressure = 0.0, on = None, location = None, clip_at_zero: bool = True, configuration: str = 'reference', displacement = None, name: str = 'hydrostatic_pressure') -> HydrostaticPressureLoad` | Create ``p = p_ref + rho g dot (x - x_ref)`` on a boundary. |
| function | `heat_flux(value, *, location = None, on = None, name: str = 'heat_flux') -> BoundaryLoad` | Create a prescribed heat flux applied on a boundary region. |
| function | `body_force_form(force, test_function)` | Create a body-force virtual-work form. |
| function | `boundary_traction_form(traction, test_function, ds_measure)` | Create a boundary-traction virtual-work form. |
| class | `NodalForce` | Global force per selected node; no surface-area approximation. |
| function | `nodal_force(value, *, nodes = None, labels = (), source = None, at = None, tolerance = 1e-10, amplitude = None, name = 'nodal_force')` | Public AgentFEM object. |

## `agentfem.project`

| Kind | Public object | Purpose |
| --- | --- | --- |
| function | `new_run_id(now: datetime \| None = None) -> str` | Return a sortable, collision-resistant identifier for one execution. |
| function | `recommended_workspace(path: str \| Path \| None = None) -> Path` | Return the cross-installation project root recommended on this host. |
| class | `WorkspaceReport` | Custody report for the conventional installed-use project directory. |
| function | `workspace_report(path: str \| Path \| None = None, *, link: str \| Path \| None = None) -> WorkspaceReport` | Inspect project custody without changing the filesystem. |
| function | `storage_custody(path: str \| Path) -> dict[str, object]` | Describe whether a project path survives removal of its runtime. |
| function | `protect_workspace(path: str \| Path \| None = None, *, link: str \| Path \| None = None) -> WorkspaceReport` | Create or migrate the conventional workspace to durable host storage. |
| class | `ProjectConfig` | Operational metadata for an AgentFEM case directory. |
| function | `discover(start: str \| Path \| None = None) -> ProjectConfig` | Find the nearest ``agentfem.toml`` from ``start`` upward. |
| class | `RunContext` | Filesystem and identity contract shared by scripts, CLIs, GUIs, and agents. |
| function | `current_run(*, project_root: str \| Path \| None = None, project_name: str \| None = None, comm = None) -> RunContext` | Return the CLI context or allocate one run for a direct Python launch. |
| function | `station_run(entrypoint, *, unit, description = None, until_help = None, argv = None)` | Open a project and parse optional --until and --resume for a path case. |

## `agentfem.results`

| Kind | Public object | Purpose |
| --- | --- | --- |
| function | `extrapolate_element_nodes(source, *, name = None, degree = 1)` | Extrapolate a QuadratureField or live quadrature FieldResult to element nodes. |
| class | `ElementNodeField` | Cell-local DG1 or DG2 field. Each node retains one value per incident cell. |
| function | `sample_cell_vertices(expression, *, at, cells = None, reduction = 'unique', expected_cells = None, atol = 1e-10, extrapolate_degree = None)` | Sample incident cell traces at one physical mesh vertex (serial). |
| function | `sample_cell_points(expression, *, reference_points, cells = None)` | Evaluate one expression or a named mapping at reference cell coordinates. |
| function | `sample_quadrature(expression, *, degree, cells = None, flat = False)` | Physical positions and raw cell values at default Basix integration points. |
| function | `nodal_values(field)` | Copy owned coordinates and values as (nodes, dimension) and (nodes, components). |
| function | `component(field, selector, *, study = None)` | Take a named component of a live field, UFL expression or quadrature state. |
| function | `stress_components(stress, *labels, study = None)` | Extract ordered true tensor components from sampled symmetric stresses. |
| function | `export_deformed_paths(displacement, path, *, paths, count, reference_axes, current_axes)` | Write ordered material paths to CSV, one block per polyline. |
| function | `contact_resultant(result, *, name)` | Read one named, complete contact dual in its reported sign convention. |
| function | `record_contact(result, step, names, *, work_unit, key = 'contact_resultants')` | Record accepted tool forces, moments about the origin and accumulated work. |
| class | `AcceptedFields(write_fields, *, section_fields = None)` | Callback for providers implementing write_accepted_fields and accepted_time. |
| function | `profile_orientation(points)` | Signed and unsigned line angles in degrees to horizontal, weighted by profile arc length. |
| class | `AcceptedMaterialFields(*, time, coordinate, coordinates, weights, cell_keys, fields, metadata, comm)` | Owned integration-point snapshot; arrays cannot mutate the live Step. |
| class | `GaugeMeasurement` | Two-point length strain and separately named axial projection. |
| function | `gauge(displacement, *, start, end, padding = 1e-10)` | Measure two reference material points using FE displacement interpolation. |
| class | `SectionSample` | Point samples on a parametric plane; not a cut-surface quadrature rule. |
| class | `FieldComparison` | Paired samples and candidate-minus-reference on common physical points. |
| class | `ReactionForceMoment` | Discrete residual force and moment about a reference-mesh point. |
| function | `sample_section(field, *, origin, axis_u, axis_v, u, v, missing = 'raise', padding = 1e-10)` | Sample x=origin+u*axis_u+v*axis_v on a three-dimensional mesh. |
| function | `compare_fields(reference, candidate, *, at, missing = 'raise', padding = 1e-10)` | Compare scalar/vector/tensor Functions on explicit physical points. |
| function | `reaction_force_moment(problem, *, on = None, about, name = 'RF')` | Sum residual nodal forces and (X-about) cross force, without smoothing. |
| function | `accepted_snapshot(step, *, index = None, at = None, coordinate = None, tolerance = 1e-10)` | Select one retained accepted frame by stored index or nearby coordinate. |
| function | `read_visualization_frame(path, *, frame = -1)` | Read one saved frame as a detached PyVista dataset, without solving. |
| function | `read_shell_scene(run, *, frame = -1, prefix = '')` | Read one accepted shell frame and the matching tool state from a trusted run. |
| function | `inspect_visualization(path, *, frame = -1)` | Describe saved times and selected-frame arrays without loading all frames. |
| function | `probe_visualization(path, *, field, node = None, cell = None, frame = -1)` | Read one saved array tuple. Indices belong to the display mesh of this frame. |
| function | `deform_visualization_frame(grid, displacement, *, scale = 1.0, reference_geometry = False)` | Explicit display-only warp from a declared reference-geometry frame. |
| class | `MaterialPointHistoryRequest` | One fixed reference integration point, not a mesh node or a probe. |
| function | `material_point(name, *, cell = None, point = None, at = None, tolerance = None, region = None)` | Select by original cell and point, or nearest reference site within tolerance. |
| function | `join_xdmf_segments(sources, destination, *, expected_times = None, overlap = 'boundary') -> Path` | Publish one temporal index without copying or modifying heavy data. |
| function | `consolidate_xdmf_fields(source, destination) -> Path` | Group synchronized fields on one grid per time, without copying HDF5. |
| function | `cell_field_from_values(domain, values, *, name, cell_keys = None)` | Create a detached DG0 field from one scalar/vector/tensor per cell. |
| function | `compare_records(reference: Mapping, candidate: Mapping, *, quantities: Sequence[str] = (), histories: Sequence[str] = (), stations: Sequence[float] \| None = None, sampling: str \| None = None, atol: float = 0.0, rtol: float = 0.0, include_samples: bool = False) -> dict` | Compare selected observables with explicit componentwise tolerances. |
| function | `audit_linear_solve(record, *, solver, source, retry_from_zero = False)` | Recheck a completed checked solve against independently declared policy. |
| function | `read_histories(manifest_path: str \| Path) -> tuple[HistoryResult, ...]` | Read complete histories from an inline or NPZ result manifest. |
| class | `VelocityTrace` | Public AgentFEM object. |
| function | `read_velocity_csv(path, *, time_column = 'time', velocity_columns = ('V1', 'V2', 'V3'), time_unit, velocity_unit, metadata = None)` | Public AgentFEM object. |
| function | `compare_dynamic_traces(candidate, reference, *, arrival_threshold, align = 'exact')` | No implicit smoothing, amplitude scaling, time shifting or extrapolation. |
| function | `write_dynamic_comparison(candidate, reference, directory, *, arrival_threshold, align = 'exact')` | Write raw traces, numerical JSON, concise Markdown and unsmoothed plots. |
| class | `DynamicHistoryRequest` | Public AgentFEM object. |
| function | `dynamic_history(name, *, nodes = None, at = None, variables = ('U', 'V', 'A'), dimension = 3, length_unit = None, time_unit = None)` | Return scalar requests consumed by Step.solve_result(history=...). |
| function | `dynamic_residual_history(name, *, on, component, initial = None, unit = None)` | Sum one signed component of the accepted explicit residual on a named boundary. |
| function | `write_dynamic_history(result, path, *, metadata = None, names = None)` | Write a CSV and JSON sidecar from identically sampled result histories. |
| class | `AcceptedResponseSeries(path, *, state_fields = None, velocity = False, acceleration = False, units = None, storage = 'single_file')` | Streaming accepted fields; fixed mesh stored once, never a restart archive. |
| function | `export_accepted_response(step, directory, *, state_fields = None, velocity = False, acceleration = False, units = None, visualization = True)` | Export one accepted response, raw state and cell keys. |
| function | `export_accepted_contact_points(step, directory, *, units = None, result = None, vtk_view = False) -> dict[str, Path]` | Archive accepted quadrature samples without smoothing or advancing State. |
| class | `CheckpointRecord` | One restart asset with an explicit portability boundary. |
| class | `FieldResult` | A named live field or an external field artifact. |
| class | `HistoryResult` | History with a fixed value shape. Only a time axis defaults to seconds. |
| class | `ResultQuantity` | One scalar or fixed-shape quantity of interest. |
| class | `SimulationResult` | Scientific results and artifacts from one simulation. |
| function | `dof_statistics(field) -> dict[str, float \| int]` | Return global finite dof statistics for a DOLFINx-like field. |
| function | `from_solution(solution, *, name: str = 'result', field_name: str \| None = None, unit: str \| None = None, metadata: Mapping[str, object] \| None = None, scientific_inputs: Mapping[str, object] \| None = None) -> SimulationResult` | Wrap one solved field in a :class:`SimulationResult`. |
| class | `ForceMomentResultant` | Integrated force and moment about an explicit physical point. |
| class | `PathSample` | Values sampled along a physical-space segment or polyline. |
| class | `PointSample` | Point values with distinct mesh coverage and numerical validity masks. |
| class | `RectilinearGridSample` | A finite-element field sampled on a Cartesian observation grid. |
| class | `StaticForceBalance` | Global algebraic force equilibrium for one linear static solid. |
| class | `StaticWorkBalance` | Energy closure including proportional prescribed boundary motion. |
| function | `average(expression, *, measure = ufl.dx, comm = None)` | Return the measure-weighted global average of an expression. |
| function | `boundary_resultant(traction, *, on, study = None)` | Integrate traction/flux over a named physical boundary. |
| function | `field_extrema(field, *, magnitude: bool = False, location: bool = False) -> dict[str, object]` | Return MPI-global field extrema, optionally with physical locations. |
| function | `free_body_resultant(*, boundary_tractions = (), body_forces = (), about) -> ForceMomentResultant` | Integrate boundary and volume forces into one free-body resultant. |
| function | `external_force_resultant(problem)` | Return the MPI-global resultant of a static problem's assembled load. |
| function | `nodal_actions(stiffness, field, *, at, load = None, tolerance = 1e-10)` | Ordered global nodal actions Ku (or Ku-F) including any rotation block. |
| function | `nodal_loads(load)` | Return the unconstrained load per owned node, in local DOF order. |
| function | `integral(expression, *, measure = ufl.dx, comm = None)` | Integrate a scalar, vector or tensor. By default use the field's mesh. |
| function | `l2_norm(expression, *, measure = ufl.dx, comm = None) -> float` | Return the global L² norm. Invalid data must not look like zero error. |
| function | `probe(field, *, at, padding: float = 1e-10)` | Return one scalar, vector, or tensor field value at a physical point. |
| function | `quadrature_extrema(expression, domain, *, degree: int = 4) -> tuple[float, float]` | Return global min/max sampled at Basix quadrature points. |
| function | `reaction_resultant(problem, *, on = None, component: int \| None = None, name: str = 'RF')` | Return an MPI-global strong-constraint reaction resultant. |
| function | `region_average(expression, *, on, study = None)` | Return a measure-weighted average over a named mesh region. |
| function | `region_integral(expression, *, on, study = None)` | Integrate over a named region using its declared physical measure. |
| function | `region_measure(*, on, study = None) -> float` | Return the global length, area, or volume of a named region. |
| function | `sample_path(field, *, start = None, end = None, vertices = None, count: int = 101, padding: float = 1e-10, missing: str = 'raise') -> PathSample` | Sample a segment or polyline, with uniform cumulative arc-length spacing. |
| function | `sample_points(field, points, *, padding: float = 1e-10, missing: str = 'raise', return_info: bool = False, component = None, study = None) -> np.ndarray \| PointSample \| dict[str, np.ndarray \| PointSample]` | Evaluate a finite-element field at common physical points under MPI. |
| function | `sample_rectilinear_grid(field, *, bbox, shape, reduction: str \| None = None, component: int \| None = None, padding: float = 1e-10) -> RectilinearGridSample` | Sample a scalar or vector field on a 2D/3D rectilinear grid. |
| function | `section_resultant(stress, *, on, normal = None, about = None) -> ForceMomentResultant` | Integrate section force and moment from a Cauchy/nominal stress field. |
| class | `LineShellSection` | Stress pairs in longitudinal and circumferential order (second zero on strips). |
| function | `line_shell_section(stiffness, field, *, at, toward, layer, load = None, tolerance = None)` | Sample a single incident segment without smoothing across a junction. |
| function | `static_force_balance(problem, *, constraints = (), provider_duals = (), cartesian_moment = False, axisymmetric = False) -> StaticForceBalance` | Evaluate ``R + F = 0`` for a converged static solid. |
| function | `static_work_balance(problem, *, constraints = (), provider_duals = (), provider_work = ()) -> StaticWorkBalance` | Evaluate linear-static work including nonzero strong Dirichlet data. |
| class | `PreparedProjection(problem, output) -> None` | A reusable L2 projection with one assembled mass matrix. |
| function | `fabric_membrane_cell_fields(displacement, material, *, variables = ('FABRIC_GENERALIZED_STRAIN', 'FABRIC_GENERALIZED_RESULTANT', 'FABRIC_WARP_DIRECTION', 'FABRIC_WEFT_DIRECTION', 'SENER'), degree: int = 0, scale: float = 1.0) -> tuple[object, ...]` | Project standard woven-membrane observables for inspection and export. |
| function | `fabric_stack_membrane_cell_fields(displacement, material, *, variables = ('FABRIC_GENERALIZED_STRAIN', 'FABRIC_GENERALIZED_RESULTANT', 'FABRIC_WARP_DIRECTION', 'FABRIC_WEFT_DIRECTION', 'SENER'), degree: int = 0) -> tuple[object, ...]` | Project unambiguous per-layer observables for a fabric stack. |
| function | `fabric_stack_result_manifest(material) -> tuple[dict[str, object], ...]` | Return the stable public mapping between layers and field prefixes. |
| function | `prepare_projection(expression, *, domain = None, family: str = 'DG', degree: int = 0, name: str = 'ProjectedField', weight = 1.0) -> PreparedProjection` | Prepare a reusable global L2 projection with a static mass operator. |
| function | `project(expression, *, domain = None, family: str = 'DG', degree: int = 0, name: str = 'ProjectedField', weight = 1.0)` | Return the global L2 projection of a UFL expression. |
| function | `project_piecewise(terms, *, domain = None, family: str = 'DG', degree: int = 0, name: str = 'ProjectedField', weight = 1.0)` | Project region-dependent expressions into one finite-element field. |
| function | `small_strain_cell_fields(displacement, properties, *, study = None, variables = ('S', 'E', 'MISES', 'SENER'), degree: int = 0) -> tuple[object, ...]` | Create standard projected fields for linear small-strain elasticity. |
| function | `small_strain_partition_fields(displacement, assignments, *, study = None, variables = ('S', 'E', 'MISES', 'SENER'), degree: int = 0, eigenstrains = ()) -> tuple[object, ...]` | Create standard fields for a complete regional material partition. |
| class | `FieldRecovery` | A reviewable conversion from constitutive evidence to a field. |
| function | `cell_average_recovery() -> FieldRecovery` | Return the standard scientific integration-point recovery policy. |
| function | `recover_integration_point_field(source, *, name: str \| None = None, policy: FieldRecovery \| None = None, unit: str \| None = None, description: str = '') -> FieldResult` | Recover one ``QuadratureField`` without hiding its processing history. |
| function | `add_execution_trace(result, events: Iterable[object], *, time_unit = 's', accepted_times = None) -> tuple[dict[str, object], ...]` | Attach the diagnostic trace and its standard histories. |
| function | `execution_records(events: Iterable[object]) -> tuple[dict[str, object], ...]` | Normalize solver events without depending on a particular procedure. |
| function | `complete_result(step, result, *, output = None, fields = (), strict_output: bool = False, deformation_scale: float = 0.0, time: float \| None = None, metadata: Mapping[str, object] \| None = None)` | Complete output and metadata through one compatibility-safe path. |
| function | `execution_context(step)` | Return the context bound by :meth:`Model.step`, when available. |
| class | `HarmonicAverageResponse` | Measure-weighted complex average with rank-local assembly. |
| class | `HarmonicProbeResponse` | Complex finite-element point probe with framework-owned MPI selection. |
| class | `HarmonicResponse` | One scalar response computed locally and reduced by AgentFEM. |
| function | `harmonic_average_response(name: str, evaluate, *, on, study = None, unit: str \| None = None, description: str = '') -> HarmonicAverageResponse` | Declare a complex region average safe for serial and MPI sweeps. |
| function | `harmonic_probe_response(name: str, evaluate, *, at, component: int \| None = None, padding: float = 1e-10, unit: str \| None = None, description: str = '') -> HarmonicProbeResponse` | Declare a complex point response safe for serial and MPI sweeps. |
| function | `harmonic_response(name: str, evaluate, *, unit: str \| None = None, description: str = '', reduction: str \| None = None) -> HarmonicResponse` | Declare a scalar response with an explicit rank-local reduction. |
| class | `HillMandelIncrement` | Finite-strain macrohomogeneity evidence over one accepted increment. |
| class | `HomogenizedFrame` | Macroscopic response reconstructed from one periodic-cell state. |
| class | `HomogenizedAlgorithmicTangent` | Condensed current-state tangent for a prescribed periodic cell. |
| class | `HomogenizedTangentFiniteDifferenceCheck` | Independent central-difference check of a homogenized tangent. |
| class | `LiveFiniteStrainCellFields` | Derived cell fields refreshed from active Explicit state at output time. |
| class | `MixedJ2ElasticEnergyDiagnostics` | Volume-normalized energy identity for mixed finite-strain J2 fields. |
| class | `StressStateInvariants` | Three-dimensional Cauchy-stress invariants with explicit validity. |
| function | `cauchy_stress_invariants(stress, *, relative_tolerance: float = 1e-12) -> StressStateInvariants` | Return triaxiality and normalized Lode state from a 3D Cauchy tensor. |
| function | `finite_strain_dynamic_cell_fields(displacement, velocity, properties, *, variables = ('SENER', 'KED', 'J'), pressure = None, density = None) -> LiveFiniteStrainCellFields` | Create reusable SED/KED/stress fields for Explicit saved frames. |
| function | `finite_strain_diagnostics(displacement, *, constraint = None, quadrature_degree: int = 4) -> dict[str, object]` | Evaluate reusable physical checks for a finite-deformation solution. |
| function | `finite_strain_cell_fields(displacement, properties, *, variables = ('F', 'E', 'GREEN', 'P', 'S', 'MISES', 'J', 'SENER', 'EVOL'), pressure = None, velocity = None, density = None) -> tuple[object, ...]` | Create requested standard P0 finite-strain cell fields. |
| function | `homogenize_periodic_cell(displacement, properties, *, pressure = None, accepted_fields = None, macro_deformation_gradient, cell_reference_volume: float, load_factor: float) -> HomogenizedFrame` | Return volume-normalized macroscopic finite-strain response. |
| function | `homogenize_periodic_path(snapshots, properties, *, constraint) -> tuple[HomogenizedFrame, ...]` | Homogenize every saved state of an affine periodic-cell analysis. |
| function | `homogenized_algorithmic_tangent(problem, constraint, *, linear_solver_options = None) -> HomogenizedAlgorithmicTangent` | Condense a converged periodic-cell Jacobian to :math:`d\bar P/d\bar F`. |
| function | `check_homogenized_algorithmic_tangent(analytical, *, plus_first_piola, minus_first_piola, perturbation_steps, component_order, relative_tolerance: float = 0.001) -> HomogenizedTangentFiniteDifferenceCheck` | Compare a condensed macro tangent with fixed-old-state differences. |
| function | `hill_mandel_increment(start_snapshot, snapshot, properties, *, constraint, start_frame: HomogenizedFrame \| None = None, frame: HomogenizedFrame \| None = None) -> HillMandelIncrement` | Compare microscopic and macroscopic first-Piola work increments. |
| function | `hill_mandel_periodic_path(snapshots, properties, *, constraint, frames = None) -> tuple[HillMandelIncrement, ...]` | Evaluate Hill--Mandel evidence between consecutive saved states. |
| function | `mixed_j2_elastic_energy_diagnostics(*, deformation_gradient, pressure, inverse_bulk_modulus, condensed_elastic_energy_density, reference_volume: float) -> MixedJ2ElasticEnergyDiagnostics` | Audit mixed J2 elastic energy using aligned accepted quadrature fields. |
| function | `write_homogenized_csv(path: str \| Path, frames, *, hill_mandel = (), increment_info = ()) -> Path` | Write flattened macro tensors in a human-readable table. |
| function | `write_homogenized_history(path: str \| Path, frames, *, hill_mandel = (), increment_info = ()) -> Path` | Write an exact, compact NumPy history for plotting and ML reuse. |
| class | `FieldVariable` | Stable public meaning of one result variable. |
| function | `field_variable(name: str, *, finite_strain: bool = False) -> FieldVariable` | Resolve a standard variable, including the context-dependent ``E`` alias. |
| function | `preselected_fields(*, physics: str, finite_strain: bool = False) -> tuple[str, ...]` | Return the engineering-default field set for one physics context. |
| function | `resolve_field_variables(names, *, finite_strain: bool = False) -> tuple[FieldVariable, ...]` | Resolve aliases, preserve request order, and remove duplicates. |
| class | `WeightedFieldStatistics` | Global weighted distribution with explicit field semantics. |
| function | `weighted_field_statistics(values, weights, *, quantiles: Sequence[float] = (0.05, 0.5, 0.95), thresholds: Sequence[float] = (), location: str, representation: str, comm = None) -> WeightedFieldStatistics` | Return exact global statistics from physical sample weights. |
| class | `PerformanceEvidence` | Comparable execution-cost evidence for one result lifecycle. |
| function | `attach_performance(result, *, stages: Mapping[str, object], solution = None, source = None, scope: str = 'solve_result_call')` | Attach normalized performance evidence and return ``result``. |
| function | `increment_performance(records) -> dict[str, object]` | Summarize provider-owned nonlinear increment timings. |
| function | `performance_evidence(*, stages: Mapping[str, object], solution = None, source = None, scope: str = 'solve_result_call') -> PerformanceEvidence` | Build collective, rank-consistent evidence from local stage timings. |
| class | `AcceptedHistoryJournal(path)` | Durable, exclusive-create evidence stream. Not a state/restart owner. |
| function | `read_accepted_history(path, *, expected_tip = None)` | Read a complete segment; optionally require the externally saved tip. |
| class | `FiniteStrainDiagnosticRequest` | Record physical admissibility and constraint checks. |
| class | `HistoryRequest` | Evaluate one scientific quantity on every accepted output frame. |
| class | `OutputPlan` | One declarative output contract for a completed finite-strain step. |
| class | `PeriodicCellHistoryRequest` | Record complete tensor histories for a finite-strain periodic cell. |
| class | `ProbeHistoryRequest` | Record a field value at one physical point on every accepted frame. |
| class | `PresentationOutput` | Optional serial rendering from the scientific XDMF/HDF5 series. |
| class | `SolverHistoryRequest` | Record accepted-increment convergence history. |
| class | `SourceNodeHistoryRequest` | Record U and current coordinates using source-mesh node labels. |
| function | `finite_strain_checks(*, constraint = None, quadrature_degree: int = 4) -> FiniteStrainDiagnosticRequest` | Public AgentFEM object. |
| function | `history(name: str, evaluate, *, coordinate = None, unit: str \| None = None, abscissa_name: str \| None = None, abscissa_unit: str \| None = None, description: str = '') -> HistoryRequest` | Create a scalar history evaluated on accepted analysis states. |
| function | `history_group(evaluate, *, units)` | Observe several scalar channels together on a transient Step. |
| function | `output_plan(directory, *, field: FieldOutput \| None = None, requests = (), presentation: PresentationOutput \| None = None, basename: str = 'results') -> OutputPlan` | Create a complete finite-strain output plan. |
| function | `periodic_cell_history(constraint, *, basename: str = 'homogenized_history') -> PeriodicCellHistoryRequest` | Public AgentFEM object. |
| function | `probe_history(name: str, *, at, field = None, component: int \| None = None, unit: str \| None = None, description: str = '') -> ProbeHistoryRequest \| DynamicHistoryRequest` | Create a point-probe history for accepted static or transient states. |
| function | `heat_reaction_history(name: str, *, on, unit = None)` | Record heat entering through one prescribed-temperature support per implicit Euler increment. |
| function | `presentation(*, comparison: bool = True, animation: str \| None = 'gif', scalar: str = 'UMAG', fps: int = 2) -> PresentationOutput` | Public AgentFEM object. |
| function | `solver_history() -> SolverHistoryRequest` | Public AgentFEM object. |
| function | `source_node_history(nodes, **points: int) -> SourceNodeHistoryRequest` | Public AgentFEM object. |
| class | `FieldOutput` | What fields to save, how often, and in which configuration. |
| class | `FieldOutputArtifacts` | Files and final live fields produced by one output plan. |
| class | `ResultFieldArtifacts` | One completed-result field dataset and its explicit layout contract. |
| class | `IntegrationPointArtifacts` | Files and semantics of one raw integration-point dataset. |
| class | `UnifiedXDMFTimeSeries(path, *, deformation_scale: float = 0.0, store_reference_geometry: bool = True, compression: int = 4, primary_name: str \| None = None, primary_semantic_name: str \| None = None, component_names = None) -> None` | Incremental single-grid XDMF/HDF5 writer for serial result histories. |
| function | `field_output(*variables, every: int \| str \| None = None, intervals: int \| None = None, configuration: str = 'deformed', deformation_scale: float = 1.0, backend: str = 'xdmf') -> FieldOutput` | Create a concise, inspectable field-output request. |
| function | `read_unified_xdmf_series(xdmf_path) -> tuple[object, ...]` | Read AgentFEM's compact XDMF/HDF5 frames as PyVista grids. |
| function | `read_integration_point_fields(path) -> dict[str, object]` | Read a portable archive into NumPy arrays without importing DOLFINx. |
| function | `write_deformed_vtk_series(pvd_path, snapshots, cell_fields, *, deformation_scale: float = 1.0) -> tuple[Path, tuple[Path, ...]]` | Write one deformed VTU grid per frame and a ParaView PVD collection. |
| function | `write_parallel_vtk_series(path, snapshots, fields_by_frame) -> Path` | Write collective single-dataset ParaView frames under MPI. |
| function | `write_result_fields(result, path, *, time: float = 0.0, names = (), deformation_scale: float = 0.0) -> ResultFieldArtifacts` | Write the live, visualization-ready fields of one SimulationResult. |
| function | `write_integration_point_fields(result, path, *, names = ()) -> IntegrationPointArtifacts` | Collectively write raw integration-point fields to portable HDF5. |
| function | `write_unified_xdmf_series(xdmf_path, snapshots, cell_fields, *, deformation_scale: float = 1.0, store_reference_geometry: bool = True, compression: int = 4, primary_name: str \| None = None, primary_semantic_name: str \| None = None, component_names = None) -> Path` | Write one temporal XDMF and one compressed HDF5 heavy-data file. |
| function | `render_deformation_animation(undeformed_path, snapshots, nodes, output_path, *, fps: int = 2) -> Path` | Render scale-one deformation history as GIF or MP4. |
| function | `render_deformation_comparison(undeformed_path, deformed_path, output_path, *, scalar: str = 'DisplacementMagnitude') -> Path` | Render side-by-side undeformed/deformed surfaces with PyVista. |
| function | `render_unified_xdmf_animation(xdmf_path, output_path, *, scalar: str = 'UMAG', fps: int = 2) -> Path` | Render a GIF or MP4 from AgentFEM's single XDMF/HDF5 series. |
| function | `render_unified_xdmf_comparison(xdmf_path, output_path, *, scalar: str = 'UMAG') -> Path` | Render the first and final grids from a unified XDMF series. |
| function | `render_vtk_series_animation(frame_paths, output_path, *, scalar: str = 'UMAG', fps: int = 2) -> Path` | Render a GIF directly from a combined-field deformed VTU series. |

## `agentfem.steps`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `NormalAugmentationOptions` | Experimental normal-contact outer iteration, distinct from Newton. |
| function | `normal_augmentation(*, penetration_tolerance: float, complementarity_tolerance: float, length_unit: str, pressure_unit: str, maximum_augmentations: int = 30, acceleration: str = 'none') -> NormalAugmentationOptions` | Declare bounded plane AL controls; penalty and acceptance are unchanged. |
| class | `AutomaticIncrementation` | Adaptive load/time incrementation for one analysis step. |
| class | `FixedIncrementation` | A prescribed monotone load-factor path for one analysis step. |
| function | `automatic(*, initial: float = 0.1, minimum: float = 1e-05, maximum: float = 0.25, max_increments: int = 100, max_cutbacks: int = 5, cutback_factor: float = 0.25, growth_factor: float = 1.5, fast_iterations: int = 4, slow_iterations: int = 10, maximum_inelastic_increment: float \| None = None, inelastic_prediction_safety: float \| None = None) -> AutomaticIncrementation` | Create inspectable Abaqus-style automatic incrementation. |
| function | `fixed(increments: int) -> FixedIncrementation` | Divide the normalized step interval into exactly ``increments`` parts. |
| function | `at(*load_factors: float) -> FixedIncrementation` | Create a prescribed, nonuniform load-factor path. |
| function | `normalize(value = None, *, increments: int \| None = None, load_factors = None, inelastic_feedback: bool = False)` | Normalize public and compatibility incrementation inputs. |
| class | `MonotonicTargetAdvance` | Accepted internal path used to reach one requested physical target. |
| function | `advance_monotonic_targets(targets: Iterable[float], *, try_accept: Callable[[float], object \| None], initial_coordinate: float = 0.0, minimum_increment: float, maximum_cutbacks: int, coordinate_name: str = 'load', failure_message: Callable[[], str] \| None = None) -> tuple[MonotonicTargetAdvance, ...]` | Reach requested monotonic targets with transactional bisection. |
| class | `EngineeringStep` | Named inherited activation state, separate from solver controls. |
| function | `engineering_step(name: str, *, previous: EngineeringStep \| None = None, inherit_model_loads: bool = False, inherit_model_constraints: bool = True, inherit_model_boundaries: bool = True)` | Public AgentFEM object. |

## `agentfem.units`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `UnitSystem` | Named consistent base-unit contract attached to a model. |
| function | `consistent(*, length, time, mass = None, force = None, temperature = 'K', name = 'consistent_units')` | Declare length, time and either mass or force. No numbers are converted. |
| function | `si(*, temperature = 'K') -> UnitSystem` | Return the SI ``m-kg-s`` engineering contract. |
| function | `n_mm_mpa(*, temperature = 'K') -> UnitSystem` | Return the common ``mm-N-s-MPa`` consistent system. |

## `agentfem.verification`

| Kind | Public object | Purpose |
| --- | --- | --- |
| function | `trust_rank(level: str) -> int` | Return the ordered rank of one public trust level. |
| function | `history_errors(actual, reference, *, reference_source: str, max_interval: float)` | Compare explicitly aligned HistoryResults without resampling or fitting. |
| class | `VerificationClaim` | One explicit, machine-readable scientific acceptance claim. |
| class | `VerificationReport` | Trust decision derived from execution state and scientific claims. |
| class | `QualityPolicy` | Low-ceremony acceptance policy for one result or dataset boundary. |
| class | `ConvergenceSample` | One observable evaluated at a declared discretization size. |
| class | `ConvergenceStudy` | A coarse-to-fine mesh or time-step convergence sequence. |
| function | `report(*claims: VerificationClaim, computed: bool = True, converged: bool = True, scope: str = 'simulation') -> VerificationReport` | Concise public constructor for a verification report. |
| function | `quality_policy(value: str \| QualityPolicy) -> QualityPolicy` | Return one named public quality policy. |
| function | `assess(result, quality: str \| QualityPolicy = 'engineering', *, claims: Iterable[VerificationClaim] = (), converged: bool \| None = None, required_quantities: Iterable[str] = (), required_histories: Iterable[str] = (), required_artifacts: Iterable[str] = (), attach: bool = True) -> VerificationReport` | Apply a quality preset and inexpensive deterministic result checks. |
| function | `convergence_study(name: str, observable: str, samples: Iterable[ConvergenceSample], *, discretization: str = 'mesh') -> ConvergenceStudy` | Public AgentFEM object. |

## `agentfem.assessments`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `SequentialEnergyLedger` | Layered evidence for a one-way heat-to-mechanics workflow. |
| function | `sequential_energy_ledger(thermal_result, mechanical_result, *, field_history = None) -> SequentialEnergyLedger` | Audit thermal and mechanical energy channels across sequential steps. |
| class | `CreepDamageBlock` | One dwell or service block for the time-fraction rule. |
| class | `DwellInterval` | One explicitly declared hold interval in a result time history. |
| function | `creep_blocks_from_result(result, *, stress_history: str, temperature_history: str, dwells: Iterable[DwellInterval], rupture_time: Callable[[float, float], float], rupture_source: str, stress_reducer: str = 'maximum_absolute', temperature_reducer: str = 'maximum') -> tuple[CreepDamageBlock, ...]` | Create source-identified creep blocks from named result histories. |
| class | `CreepDamageAssessment` | Auditable linear time-fraction assessment over service blocks. |
| class | `InteractionDiagram` | Declared creep/fatigue allowable boundary in damage coordinates. |
| class | `CreepFatigueAssessment` | Combined engineering assessment from independent damage consumers. |
| function | `creep_time_fraction(blocks: Iterable[CreepDamageBlock]) -> CreepDamageAssessment` | Evaluate the linear creep time-fraction rule for declared blocks. |
| function | `interaction_diagram(*, points, name: str, source: str) -> InteractionDiagram` | Create an explicit piecewise-linear creep/fatigue interaction curve. |
| function | `linear_interaction() -> InteractionDiagram` | Return the transparent reference boundary ``Dc + Df = 1``. |
| function | `creep_fatigue(*, fatigue: FatigueAssessment \| StrainLifeAssessment, creep: CreepDamageAssessment \| CreepDamageHistoryAssessment, interaction: InteractionDiagram \| None = None) -> CreepFatigueAssessment` | Combine existing fatigue and creep assessments against one boundary. |
| function | `creep_fatigue_from_result(result, *, fatigue_history: str, fatigue_curve, stress_history: str, temperature_history: str, dwells: Iterable[DwellInterval], rupture_time: Callable[[float, float], float], rupture_source: str, interaction: InteractionDiagram \| None = None, ultimate_strength: float \| None = None, stress_reducer: str = 'maximum_absolute', temperature_reducer: str = 'maximum') -> CreepFatigueAssessment` | Build the engineering V1 assessment from named result histories. |
| function | `life_prediction_errors(observations, predictions, *, life_unit, model_source)` | Compare point predictions with specimen outcomes in one explicit unit. |
| class | `FixedHorizonReliability` | Exact two-sided binomial confidence interval at one prespecified horizon. |
| function | `fixed_horizon_reliability(observations, *, horizon, independent_specimens, fixed_test_plan, confidence_level = 0.95)` | Evaluate reliability at a fixed test horizon without a life-distribution fit. |
| class | `LifeObservation` | One specimen outcome. Conditions use explicit unit-bearing keys. |
| class | `LifeSurvival` | Kaplan–Meier estimates and pointwise, asymptotic survival confidence limits. |
| function | `life_survival(observations, *, independent_specimens, noninformative_censoring, confidence_level = 0.95)` | Analyze one declared population/batch/condition using SciPy's KM estimator. |
| class | `TabulatedRuptureCurve` | Isothermal tensile rupture life, interpolated in log stress/log time. |
| class | `CreepDamageHistoryAssessment` | Trapezoidal time fractions on sampled stress/temperature histories. |
| function | `creep_damage_from_result(result, *, stress_history: str, temperature_history: str, dwells, rupture_time, rupture_source: str, stress_unit: str, time_unit: str, stress_measure: str, maximum_source_interval: float \| None = None, stress_component: tuple[int, int] \| None = None, quadrature_subdivisions: int = 1) -> CreepDamageHistoryAssessment` | Integrate ``dt / rupture_time(stress, temperature)`` over explicit dwells. |

## `agentfem.boundary_models`

| Kind | Public object | Purpose |
| --- | --- | --- |
| function | `q1_contact_runtime(*, backend = 'auto', geometry_workers = 0, projection_workers = 1, separation_reuse = 'incremental', geometry_timeout = 300.0, sign_policy = 'two_rays')` | Instance-owned Q1 arithmetic; use as a context around the Step lifetime. |
| class | `Q1ContactExecution` | Public AgentFEM object. |
| class | `HingeEquilibrium` | An ordinary static Step with the equilibrated beam-side angle imposed. |
| class | `TabulatedRotationalHinge` | Monotone moment versus total rotation; mirror for negative loading. |
| class | `ElasticFoundation` | Distributed linear spring support on a solid boundary. |
| class | `RigidObstaclePenaltyContact` | Frictionless one-sided contact with one analytical rigid plane. |
| function | `elastic_foundation(*, on = None, location = None, stiffness, mode: str = 'isotropic', normal = None, name: str = 'elastic_foundation') -> ElasticFoundation` | Public AgentFEM object. |
| function | `rigid_obstacle_contact(*, on = None, location = None, penalty, normal = None, initial_gap = 0.0, surface: RigidPlaneSurface \| None = None, motion: PrescribedRigidMotion \| None = None, name: str = 'rigid_obstacle_contact', gap_sampling: str = 'pointwise') -> RigidObstaclePenaltyContact` | Create conservative frictionless contact with one analytical plane. |
| class | `ContactProjectionRecord` | One canonically ordered closest-point record. |
| class | `ContactProjectionState` | Atomic accepted/trial projection state for one contact pair. |
| class | `ContactProjectionEvaluation` | One successful projection evaluation and optional search evidence. |
| class | `ContactProjectionLifecycle(projector, point_ids, *, state: ContactProjectionState \| None = None, require_all_valid: bool = True) -> None` | Coordinate search/projection trials around accepted increments. |
| function | `global_projection_state_snapshot(record, communicator) -> dict[str, object]` | Gather one accepted projection into a rank-canonical point snapshot. |
| function | `local_projection_state_from_snapshot(snapshot, *, point_ids) -> ContactProjectionRecord` | Validate a global snapshot and select one rank's current point shard. |
| class | `PenaltyCoulombFrictionLaw` | Elastic-stick/return-to-Coulomb-cap point law for explicit contact. |
| class | `PenaltyCoulombFrictionResponse` | One canonical pointwise return-map result without FE integration. |
| class | `TangentialContactRecord` | Accepted tangential history keyed by stable contact-point identity. |
| class | `TangentialContactState` | Atomic accepted/trial state for one frictional contact pair. |
| class | `TangentialKinematicRecord` | Accepted slave positions and rigid-motion coordinate by stable ID. |
| class | `TangentialKinematicState` | Atomic accepted/trial kinematics for explicit friction increments. |
| function | `penalty_coulomb_friction_law(coefficient: float, tangential_penalty, *, name: str = 'penalty_coulomb_friction') -> PenaltyCoulombFrictionLaw` | Public AgentFEM object. |
| function | `relative_contact_displacement_increment(accepted: ContactProjectionRecord \| TangentialKinematicRecord, current: ContactProjectionRecord, *, motion: PrescribedRigidMotion \| None = None, accepted_motion_factor: float = 0.0, current_motion_factor: float = 0.0) -> np.ndarray` | Return slave-minus-master increments at stable contact-point IDs. |
| function | `tangential_contact_state() -> TangentialContactState` | Public AgentFEM object. |
| class | `RigidContactPair` | Bind one slave boundary, rigid body, and local contact law. |
| function | `rigid_contact_pair(slave_boundary: BoundaryRegion, rigid_body: RigidBody, *, penalty, friction_coefficient: float \| None = None, tangential_penalty = None, invalid_policy: str = 'reject', initial_penetration_limit: float \| None = None, name: str = 'rigid_contact_pair') -> RigidContactPair` | Create one solver-neutral rigid pair with optional friction semantics. |
| class | `ClosedTriangulatedRigidSolid` | Exact nearest-feature signed gap for a reviewed embedded triangle solid. |
| function | `closed_triangulated_rigid_solid(*, vertices, triangles, reviewed_embedded: bool, facet_ids = None, name: str = 'closed_triangulated_rigid_solid', sign_method: str = 'winding_reference') -> ClosedTriangulatedRigidSolid` | Build a bounded concave-capable solid, requiring embedding review. |
| function | `closed_triangulated_rigid_solid_from_mesh(path, *, coordinate_scale: float, reviewed_embedded: bool, input_format: str \| None = None, flip_normals: bool = False, name: str \| None = None, tolerance: float \| None = None, ambiguity_tolerance: float \| None = None, sign_method: str = 'winding_reference') -> ClosedTriangulatedRigidSolid` | Import a reviewed triangle solid without inferring embedding validity. |
| class | `ConvexPolyhedralRigidSurface` | Closed convex triangle tool, with an exact active interior gap. |
| function | `convex_polyhedral_rigid_surface(*, vertices, triangles, facet_ids = None, name = 'convex_polyhedral_rigid_surface') -> ConvexPolyhedralRigidSurface` | Create an explicitly certified closed-convex sharp rigid tool. |
| function | `convex_polyhedral_rigid_surface_from_mesh(path, *, coordinate_scale: float, input_format: str \| None = None, flip_normals: bool = False, name: str \| None = None, tolerance: float \| None = None, ambiguity_tolerance: float \| None = None) -> ConvexPolyhedralRigidSurface` | Import a reviewed triangle tool, then certify it as closed and convex. |
| class | `DeformableContactPair` | Public AgentFEM object. |
| function | `deformable_contact_pair(secondary, primary, **options)` | Declare one-sided Q1 contact. Optional sliding uses μ tanh(speed / slip_speed). |
| class | `RigidContactTracePolicy` | Public AgentFEM object. |
| class | `FrictionlessPenaltyContactLaw` | Evaluate a conservative one-sided penalty law on projected points. |
| class | `FrictionlessPenaltyContactResponse` | Immutable pointwise response to one reviewed surface projection. |
| function | `frictionless_penalty_contact_law(penalty, *, invalid_policy: str = 'reject', name: str = 'frictionless_penalty_contact') -> FrictionlessPenaltyContactLaw` | Create the geometry-neutral local frictionless contact law. |
| class | `CombinedExplicitStabilityEstimate` | Conservative composition of non-contact and contact spectral bounds. |
| class | `ContactStabilityEstimate` | Auditable screening estimate for explicit penalty contact. |
| function | `combine_explicit_stability_bounds(contact: ContactStabilityEstimate, *, noncontact_unsafed_limit: float, safety_factor: float \| None = None) -> CombinedExplicitStabilityEstimate` | Compose additive non-contact and contact bounds before selecting ``dt``. |
| function | `contact_penalty_local_row_sums(trace: ContactTrace, nodal_mass, *, dimension: int, normal_penalty, tangential_penalty = None, friction_coefficient: float = 0.0) -> np.ndarray` | Return local-plus-ghost rows of a mass-scaled contact bound. |
| function | `contact_stability_estimate_from_bound(spectral_radius_upper_bound: float, *, safety_factor: float, normal_penalty_maximum: float, tangential_penalty_maximum: float \| None, friction_coefficient: float = 0.0, point_count: int, mass_compatibility: str = 'shape_only') -> ContactStabilityEstimate` | Create a checked estimate from an MPI-global spectral bound. |
| class | `ContactTrace` | Stable quadrature/interpolation contract for one slave boundary shard. |
| class | `ContactTraceAssembly` | Integrated residual, potential, and generalized rigid-surface evidence. |
| class | `ContactTraceEvaluation` | Current slave-point positions bound to one immutable trace contract. |
| class | `FrictionContactTraceAssembly` | Integrated tangential response and its distinct energy channels. |
| class | `PrescribedContactWorkState(*, identity: str) -> None` | Transactional accepted-path ledger for one prescribed rigid tool. |
| class | `PrescribedContactWorkStation` | One globally reduced rigid-tool force/coordinate station. |
| class | `PrescribedRigidMotionSchedule` | A proportional rigid motion over one explicit physical-time interval. |
| function | `prescribed_contact_work_state(*, identity: str) -> PrescribedContactWorkState` | Public AgentFEM object. |
| function | `prescribed_rigid_motion_schedule(motion: PrescribedRigidMotion, *, start_time: float = 0.0, end_time: float, name: str = 'prescribed_rigid_motion_schedule', amplitude = None) -> PrescribedRigidMotionSchedule` | Public AgentFEM object. |
| function | `dolfinx_boundary_region_triangle_partition(region, *, name: str \| None = None, tolerance: float \| None = None, ambiguity_tolerance: float \| None = None) -> TriangleSurfacePartition` | Adapt an AgentFEM named boundary region into the search contract. |
| function | `dolfinx_exterior_triangle_partition(domain, *, facets = None, name: str = 'dolfinx_exterior_triangle_surface', tolerance: float \| None = None, ambiguity_tolerance: float \| None = None) -> TriangleSurfacePartition` | Build a stable distributed triangle partition from owned exterior facets. |
| function | `dolfinx_tagged_exterior_triangle_partition(domain, facet_tags, *, tag: int, name: str \| None = None, tolerance: float \| None = None, ambiguity_tolerance: float \| None = None) -> TriangleSurfacePartition` | Build a distributed triangle partition from one DOLFINx facet tag. |
| class | `DolfinxContactTraceAdapter` | Bind one reviewed DOLFINx CG1/CG2 boundary trace to displacement. |
| function | `dolfinx_boundary_region_contact_trace(region, function_space, *, integration: str = 'gauss', contact_quadrature_degree: int \| None = None) -> DolfinxContactTraceAdapter` | Adapt a tagged tetrahedral or hexahedral CG1/CG2 boundary trace. |
| function | `estimate_dolfinx_contact_stability(*, adapter: DolfinxContactTraceAdapter, lumped_mass, normal_penalty, tangential_penalty = None, friction_coefficient: float = 0.0, safety_factor: float = 0.8) -> ContactStabilityEstimate` | Estimate the contact contribution to explicit stability. |
| class | `DolfinxExplicitContactResidual(base, *, adapter: DolfinxContactTraceAdapter, displacement, lifecycle: ContactProjectionLifecycle, law: FrictionlessPenaltyContactLaw, friction_law: PenaltyCoulombFrictionLaw \| None = None, maximum_stable_time_increment: float, contact_stability_estimate: ContactStabilityEstimate \| None = None, combined_stability_estimate: CombinedExplicitStabilityEstimate \| None = None, declared_maximum_stable_time_increment: float \| None = None, contact_pair: RigidContactPair \| None = None, rigid_body: RigidBody \| None = None, motion_schedule: PrescribedRigidMotionSchedule \| None = None, surface_reference_point = None, projection_options = None, name: str = 'dolfinx_explicit_contact_residual') -> None` | Add reviewed trace contact to a DOLFINx explicit residual. |
| class | `ExplicitContactEvidence` | MPI-global evidence from one contact residual evaluation. |
| function | `dolfinx_explicit_contact_residual(base, *, adapter, displacement, projector = None, rigid_body = None, contact_pair = None, penalty = None, maximum_stable_time_increment = None, lumped_mass = None, contact_stability_estimate = None, noncontact_unsafed_stability_limit = None, contact_stability_safety_factor: float = 0.8, motion_schedule = None, invalid_policy: str = 'reject', surface_reference_point = None, projection_options = None, name: str = 'dolfinx_explicit_contact_residual') -> DolfinxExplicitContactResidual` | Build the reviewed first explicit contact residual consumer. |
| class | `PrescribedRigidMotion` | Normalized prescribed rigid-body translation and rotation. |
| class | `RigidCylinderSurface` | Analytical circular cylinder, optionally restricted to a lateral interval. |
| class | `RigidPlaneSurface` | Analytical rigid plane with one explicit point and unit normal. |
| class | `RigidSphereSurface` | Analytical circle or sphere with an explicit admissible side. |
| class | `RigidSurface` | Solver-neutral contract for auditable rigid-surface projection. |
| class | `SmoothRigidSurface` | Rigid surface with a unique, twice-differentiable signed gap. |
| class | `SurfaceGapDifferential` | One current-pose signed-gap projection and its spatial Hessian. |
| class | `SurfaceGapDifferentialCheck` | Independent central-difference evidence at selected smooth points. |
| class | `SurfaceProjection` | Immutable closest-point evidence produced by one rigid surface. |
| class | `TriangulatedRigidSurface` | Reviewed three-dimensional oriented triangle surface. |
| function | `prescribed_rigid_motion(*, translation, rotation = 0.0, reference_point = None, name: str = 'prescribed_rigid_motion') -> PrescribedRigidMotion` | Describe one normalized proportional rigid translation and rotation. |
| function | `rigid_cylinder(axis_point, axis_direction, radius: float, *, admissible_side: str = 'exterior', name: str = 'rigid_cylinder', axial_interval = None) -> RigidCylinderSurface` | Create a cylinder; optional axial interval admits lateral interior only. |
| function | `rigid_plane(*, point, normal, name: str = 'rigid_plane') -> RigidPlaneSurface` | Describe one analytical rigid plane independently of a contact law. |
| function | `rigid_sphere(center, radius: float, *, admissible_side: str = 'exterior', name: str = 'rigid_sphere') -> RigidSphereSurface` | Create an analytical circle/sphere with explicit gap orientation. |
| function | `triangulated_rigid_surface(*, vertices, triangles, facet_ids = None, tolerance: float \| None = None, ambiguity_tolerance: float \| None = None, name: str = 'triangulated_rigid_surface') -> TriangulatedRigidSurface` | Create one reviewed oriented triangle surface for rigid projection. |
| function | `triangulated_rigid_surface_from_mesh(path, *, coordinate_scale: float, input_format: str \| None = None, flip_normals: bool = False, name: str \| None = None, tolerance: float \| None = None, ambiguity_tolerance: float \| None = None) -> TriangulatedRigidSurface` | Read one oriented triangle tool without weakening geometry checks. |
| function | `check_surface_gap_differential(surface: SmoothRigidSurface, points, *, motion: PrescribedRigidMotion \| None = None, factor: float = 0.0, relative_step: float = 1e-06, tolerance: float = 1e-05) -> SurfaceGapDifferentialCheck` | Check a smooth provider before use, away from branches and trims. |
| class | `RigidBody` | One rigid contact body with fixed or prescribed kinematics. |
| function | `rigid_body(surface: RigidSurface, *, motion_schedule: PrescribedRigidMotionSchedule \| None = None, reference_point = None, name: str = 'rigid_body') -> RigidBody` | Create a fixed or prescribed-kinematics rigid-body asset. |
| class | `RoundedCorner` | Two orthogonal faces joined by a circular fillet in a 2D profile plane. |
| class | `ExponentialPressureOverclosure` | Soft contact: zero pressure at clearance and prescribed pressure at zero gap. |
| class | `RoundedPrism` | Semi-infinite tool with an XY footprint and a flat end at center[2]. |
| class | `RigidTorusSurface` | Public AgentFEM object. |
| function | `rigid_torus(center, axis, major_radius, minor_radius, *, name = 'ring')` | Full circular ring, useful for a rounded annular support. |
| class | `ForceControlledTranslation` | Positive force on the sheet along a unit tool axis, in physical time. |
| class | `ShellProfileContact` | Contact on a shell face against a fixed or translating 2D rigid profile. |
| class | `DistributedTriangleSearchDiagnostics` | Communication and local-work evidence for the reference MPI search. |
| class | `DistributedTriangleSearchOutcome` | Distributed projection paired with explicit communication evidence. |
| class | `DistributedTriangleSurfaceBVH(partition: TriangleSurfacePartition, comm)` | Correctness-first collective search over partitioned triangle facets. |
| class | `RoutedDistributedTriangleSurfaceBVH(partition: TriangleSurfacePartition, comm)` | Two-stage sparse rank-AABB routing over partitioned triangle facets. |
| class | `RoutedTriangleSearchDiagnostics` | Sparse rank-routing evidence for one local query batch. |
| class | `RoutedTriangleSearchOutcome` | Sparse-routed projection and its communication/work evidence. |
| class | `TriangleSearchDiagnostics` | Per-query work evidence for one immutable triangle BVH. |
| class | `TriangleSearchOutcome` | Projection evidence paired with broad-phase work diagnostics. |
| class | `TriangleSurfacePartition` | One deterministic facet shard of a globally identified rigid surface. |
| class | `TriangleSurfaceBVH(surface: TriangulatedRigidSurface)` | Immutable deterministic AABB tree over a reviewed triangle surface. |
| function | `distributed_triangle_surface_bvh(partition: TriangleSurfacePartition, comm) -> DistributedTriangleSurfaceBVH` | Build the correctness-reference collective search for one partition. |
| function | `partition_triangle_surface(surface: TriangulatedRigidSurface, comm, *, ownership_method: str = 'spatial_centroid_contiguous') -> TriangleSurfacePartition` | Partition a replicated reviewed surface by stable facet identity. |
| function | `routed_distributed_triangle_surface_bvh(partition: TriangleSurfacePartition, comm) -> RoutedDistributedTriangleSurfaceBVH` | Build sparse two-stage rank-AABB routing for one partition. |
| function | `triangle_surface_bvh(surface: TriangulatedRigidSurface) -> TriangleSurfaceBVH` | Build a deterministic process-local BVH for one reviewed surface. |
| class | `ConvectionBoundary` | Linear convection ``-k grad(T).n = h (T - T_inf)``. |
| function | `convection(*, on = None, location = None, coefficient, ambient_temperature, name: str = 'convection') -> ConvectionBoundary` | Create a linear thermal convection boundary condition. |

## `agentfem.campaigns`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `ChoiceParameter` | Finite categorical or policy parameter. |
| class | `IntegerParameter` | Bounded integer parameter. |
| class | `ParameterSpace` | Ordered scientific input schema for a campaign. |
| class | `RealParameter` | Bounded continuous parameter with optional units and log scaling. |
| class | `SamplingPlan` | Immutable, validated collection of parameter samples. |
| function | `explicit(space: ParameterSpace, samples: Iterable[Mapping[str, object]], *, metadata: Mapping[str, object] \| None = None) -> SamplingPlan` | Create a plan from caller-supplied samples. |
| function | `full_factorial(space: ParameterSpace, levels: int \| Mapping[str, int] = 3) -> SamplingPlan` | Create a full-factorial design in normalized coordinates. |
| function | `latin_hypercube(space: ParameterSpace, count: int, *, seed: int = 0) -> SamplingPlan` | Draw a reproducible Latin-hypercube design. |
| function | `random(space: ParameterSpace, count: int, *, seed: int = 0) -> SamplingPlan` | Draw reproducible independent uniform samples in normalized space. |
| class | `Campaign(*, name: str, parameter_space: ParameterSpace, outputs: tuple[Quantity, ...], evaluate: Callable[[object], Mapping[str, object] \| CaseOutcome \| SimulationResult], build: Callable[[Mapping[str, object]], object] \| None = None, metadata: Mapping[str, object] \| None = None, scientific_inputs: Mapping[str, object] \| None = None, execution: ExecutionPolicy \| None = None) -> None` | Build and evaluate a collection of immutable scientific cases. |
| class | `CampaignCase` | One immutable case in a campaign plan. |
| class | `CampaignPlan` | Immutable cases and their design-of-experiment evidence. |
| class | `CampaignReport` | Case-level evidence and the successful scientific dataset. |
| class | `CaseOutcome` | Successful case outputs plus links to scientific evidence. |
| class | `CaseRunRecord` | Execution evidence for one attempted case. |
| class | `ExecutionPolicy` | Declared execution behavior for the current campaign runner. |
| function | `case_id(campaign_name: str, parameters: Mapping[str, object], *, schema_version: str = CAMPAIGN_SCHEMA_VERSION) -> str` | Return a deterministic scientific case identity. |
| function | `create(**kwargs) -> Campaign` | Create a :class:`Campaign` using the public functional spelling. |
| function | `local_processes(*, workers: int \| None = None, fail_fast: bool = False, resume: bool = True) -> ExecutionPolicy` | Use spawned local processes for independent campaign cases. |
| function | `read_records(directory: str \| Path, *, expected_report: str \| None = None) -> tuple[CaseRunRecord, ...]` | Read a complete campaign in plan order, checking each saved outcome. |
| class | `CampaignSpecification` | Validated declarative part of a campaign. |
| function | `load_specification(path: str \| Path) -> CampaignSpecification` | Load a safe JSON campaign specification. |
| function | `specification_from_dict(record: Mapping[str, object]) -> CampaignSpecification` | Validate a dictionary and construct a campaign specification. |

## `agentfem.convergence`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `ConvergenceAxis` | One refinement coordinate with all other coordinates fixed explicitly. |
| class | `ObservablePolicy` | How one scalar, vector, event, or topology record is compared. |
| class | `ConvergenceCheck` | One observable checked along one explicitly selected refinement axis. |
| class | `ConvergenceCertificate` | Auditable multi-axis convergence decision for one CampaignReport. |
| function | `axis(parameter: str, *, fixed: Mapping[str, object] \| None = None, discretization: str = 'mesh', characteristic: Characteristic = 'value') -> ConvergenceAxis` | Public AgentFEM object. |
| function | `observable(name: str, *, comparison: Comparison = 'relative', tolerance: float \| None = None, source: Source = 'output', path: str \| None = None, minimum_observed_order: float \| None = None, unit: str \| None = None) -> ObservablePolicy` | Public AgentFEM object. |
| function | `audit(report: CampaignReport, *, axes: tuple[ConvergenceAxis, ...], observables: tuple[ObservablePolicy, ...], output: str \| Path \| None = None) -> ConvergenceCertificate` | Build a conservative convergence certificate from campaign evidence. |

## `agentfem.checkpointing`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `CheckpointCapabilities` | Executable contract for one procedure's durable restart boundary. |
| function | `capabilities_of(procedure) -> CheckpointCapabilities` | Return an explicitly declared checkpoint contract, never an inference. |
| function | `validate_policy(procedure, policy: 'CheckpointPolicy') -> CheckpointCapabilities` | Validate a checkpoint policy before a procedure starts advancing. |
| function | `preflight_contract(procedure, policy: 'CheckpointPolicy \| None' = None) -> dict[str, object] \| None` | Resolve one truthful checkpoint contract before numerical execution. |
| function | `validate_policy_argument(policy: 'CheckpointPolicy \| None') -> None` | Validate the public checkpoint keyword before a provider is lowered. |
| class | `CheckpointPolicy` | Automatic checkpoint cadence at accepted procedure boundaries. |
| function | `every(increments: int, *, directory = 'checkpoints', final: bool = True, prefix: str \| None = None, keep_last: int \| None = None, portable: bool = False) -> CheckpointPolicy` | Create an automatic policy for accepted time/load increments. |
| function | `save_harmonic_sweep_checkpoint(path, *, step_name: str, frequencies, records, scientific_inputs, field_identity: dict[str, object], execution_events = (), comm = MPI.COMM_WORLD)` | Atomically publish a partition-independent scalar sweep ledger. |
| function | `load_harmonic_sweep_checkpoint(path, *, step_name: str, frequencies, scientific_inputs, field_identity: dict[str, object], comm = MPI.COMM_WORLD) -> dict[str, object]` | Validate and load a scalar harmonic sweep ledger without field mutation. |
| function | `remove_harmonic_sweep_checkpoint(path, *, comm = MPI.COMM_WORLD) -> None` | Collectively remove exactly one typed scalar sweep manifest. |
| function | `save_transient_checkpoint(path, *, step_kind: str, step_name: str, procedure, dt: float, total_steps: int, completed_steps: int, state: dict[str, object], time_inputs: dict[str, object], component_names: tuple[str, ...] = (), accepted_times = (), execution_events = (), history_records = (), history_selection = None, auxiliary_state: dict[str, object] \| None = None, portable: bool = False)` | Write a transient restart, optionally with partition-independent state. |
| function | `load_transient_checkpoint(path, *, step_kind: str, step_name: str, procedure, dt: float, total_steps: int, state: dict[str, object], time_inputs: dict[str, object], component_names: tuple[str, ...] = ()) -> dict[str, object]` | Restore a transient state after validating its scientific identity. |
| function | `save_portable_state_bundle(path, *, state: dict[str, object]) -> dict[str, object]` | Collectively publish a portable nodal-state bundle. |
| function | `load_portable_state_bundle(path, *, state: dict[str, object], record: dict[str, object], identities: dict[str, object]) -> None` | Collectively restore a bundle written by :func:`save_portable_state_bundle`. |
| function | `checkpoint_file_record(path) -> dict[str, object]` | Describe one checkpoint payload by name, size, and digest. |
| function | `validate_checkpoint_record(directory, record: dict[str, object]) -> Path` | Validate and return a payload referenced by a scientific manifest. |
| function | `function_portable_identity(function) -> dict[str, object]` | Return an MPI-partition-independent identity for a nodal field. |
| function | `mesh_portable_identity(domain) -> dict[str, object]` | Hash cell geometry independently of local numbering and partition. |
| function | `remove_stateful_checkpoint(path, *, comm, expected_schema: str = 'agentfem.affine-stateful-checkpoint.v1') -> None` | Collectively remove one manifest and only its declared state payloads. |
| function | `remove_serial_checkpoint(path, *, comm, expected_schema: str) -> None` | Collectively remove one serial payload and its typed result sidecar. |
| function | `function_partition_identity(function) -> dict[str, object]` | Return a JSON-safe identity for one field on one mesh partition. |
| function | `atomic_savez(path, **arrays) -> Path` | Atomically publish one NumPy archive in its destination directory. |
| function | `atomic_write_text(path, content: str) -> Path` | Atomically publish UTF-8 text in its destination directory. |

## `agentfem.coordinates`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `CartesianSystem` | Right-handed orthonormal Cartesian coordinate system. |
| class | `ReferencePoint` | Named engineering point used for remote resultants and kinematics. |
| function | `cartesian(*, origin = None, axes = None, x = None, y = None, z = None, name = 'local') -> CartesianSystem` | Create a Cartesian system from a matrix or named basis vectors. |
| function | `reference_point(coordinates, *, name = 'reference_point', system = None) -> ReferencePoint` | Create a named engineering reference point. |

## `agentfem.datasets`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `DatasetSplit` | Reproducible train/validation partition. |
| class | `ScientificDataset` | A numeric dataset whose columns retain scientific meaning. |
| class | `FieldCaseData` | Physical fields extracted from one successful campaign case. |
| class | `FieldDatasetAssembler` | Declarative bridge from accepted Campaign records to complete fields. |
| class | `ExternalDatasetAudit` | Local evidence that downloaded public data matches its manifest. |
| class | `ExternalDatasetManifest` | Versioned public dataset identity, scope, and local audit policy. |
| class | `ExternalFile` | One immutable file identity in a public scientific dataset. |
| class | `SpreadsheetSheet` | Rectangular values from one XLSX worksheet. |
| class | `SpreadsheetWorkbook` | Dependency-free, read-only representation of one XLSX workbook. |
| function | `read_xlsx_workbook(path: str \| Path) -> SpreadsheetWorkbook` | Read values and cached formula results from an XLSX without pandas. |
| function | `science_supershear_dryad_manifest() -> ExternalDatasetManifest` | Return the pinned CC0 Dryad v7 manifest for Science 2023. |
| function | `science_supershear_v5_research_task() -> dict[str, object]` | Return the installed machine-readable V5 research handoff. |
| class | `FieldDatasetSplit` | Reproducible train/validation/test partition of field cases. |
| class | `ScientificFieldDataset` | A scientific collection whose samples are complete physical fields. |
| class | `Quantity` | One scalar, curve, vector, or sampled-field output contract. |
| class | `Sample` | One successful simulation sample and its scientific lineage. |
| function | `decode_quantities(quantities: tuple[Quantity, ...], row) -> dict[str, object]` | Restore one flattened numeric row to declared named quantities. |
| class | `RectilinearObservation` | One scalar field on explicit physical ``x``/``y`` axes. |
| class | `FEMFieldSample` | One FEM field representation with coordinates and scientific encoding. |
| class | `TorchDatasetBundle` | PyTorch dataset plus the schema needed to interpret its columns. |
| function | `fem_field_sample(function, encoding) -> FEMFieldSample` | Export owned nodal coefficients for external neural/PINN tooling. |
| function | `fem_observation_sample(function, grid, *, name: str \| None = None, unit: str \| None = None, role: str = 'output', components = (), outside: str = 'raise', fill_value: float = 0.0, coordinate_map = None, configuration: str = 'reference') -> FEMFieldSample` | Sample a FEM field on a reusable structured observation grid. |
| function | `to_torch(dataset: ScientificDataset, *, normalized_inputs: bool = True, dtype: str = 'float32', device: str = 'cpu') -> TorchDatasetBundle` | Expose a validated campaign dataset as a PyTorch ``TensorDataset``. |

## `agentfem.dynamics`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `ModalSolveInfo` | Convergence, operator and eigenspace evidence for one FEM solve. |
| class | `SignalSpectrum` | One-sided spectrum of a uniformly sampled real signal. |
| class | `FrequencyResponse` | Complex frequency-response function with inspectable coherence mask. |
| class | `DampingEstimate` | Free-decay damping estimate from same-sign displacement peaks. |
| class | `ModalBasis` | Mass-normalized modes and their natural frequencies. |
| function | `spectrum(time, signal = None, *, window: str \| None = 'hann', remove_mean: bool = True) -> SignalSpectrum` | Compute a correctly scaled one-sided FFT for a real signal. |
| function | `frequency_response(time, excitation, response = None, *, window: str \| None = 'hann', minimum_input_ratio: float = 1e-10) -> FrequencyResponse` | Estimate an FRF from synchronous input and output time histories. |
| function | `damping_from_free_decay(signal, *, peak_indices: Sequence[int] \| None = None) -> DampingEstimate` | Estimate damping from positive peaks of an underdamped free decay. |
| function | `transverse_bar_residual(displacement, *, axial_rigidity, initial_axial = None)` | Transverse force of an axially restrained bar on a 1-D reference mesh. |
| function | `solve_dense_modes(stiffness, mass, *, modes: int \| None = None) -> ModalBasis` | Solve a small dense symmetric generalized eigenproblem. |
| class | `ModalLoad` | A mass-orthonormal interval basis and the generalized forces Phi.T @ F. |
| function | `project_modal_load(step, load, *, frequencies_hz, max_free_dofs = 2048) -> ModalLoad` | Project a fixed spatial force on all supported modes in (low, high] Hz. |
| function | `modal_frequency_response(basis: ModalBasis, frequencies, modal_force, *, damping_ratio = 0.0) -> np.ndarray` | Return modal coordinates for harmonic forcing by modal superposition. |

## `agentfem.events`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `SolveEvent` | One backend-neutral observation from an analysis procedure. |
| class | `FirstPassageEvent` | One threshold event with explicit localization and censoring evidence. |
| function | `first_passage(abscissa, values = None, *, threshold: float, direction: EventDirection = 'rising', localization: str = 'linear', component: int \| tuple[int, ...] \| None = None, name: str = 'first_passage', coordinate_name: str \| None = None, coordinate_unit: str \| None = None, value_name: str \| None = None, value_unit: str \| None = None) -> FirstPassageEvent` | Locate the first threshold crossing in a history or numeric arrays. |

## `agentfem.elements`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `ElementIdentity` | Backend-readable identity of one scalar, vector, tensor, or mixed element. |
| class | `FieldDiscretization` | One model field bound to its actual finite-element space. |
| class | `DiscretizationAudit` | Inspectable mesh/element/Study preflight with optional quality evidence. |
| function | `describe_element(element_or_space) -> ElementIdentity` | Describe a UFL element or a function space without constructing forms. |
| function | `describe_field(field, *, registered_mesh = None) -> FieldDiscretization` | Describe the runtime discretization of one AgentFEM or DOLFINx field. |
| function | `audit(model, *, check_quality: bool = False, quality_threshold: float = 0.1, reject_poor_quality: bool = False) -> DiscretizationAudit` | Audit mesh topology, field elements, Study shapes, and mesh quality. |
| function | `thickness_quadrature(thickness, *, layers, rule)` | Through-thickness positions and physical weights on [-h/2, h/2]. |
| function | `reference_quadrature(cell: str, metadata)` | Resolve standard Basix degree or signed custom UFL cell quadrature. |
| function | `simplex_cubic_quadrature(cell: str) -> dict[str, object]` | Hammer–Stroud degree-three rule as UFL measure metadata. |
| function | `quad8_scalar_element()` | Nodal scalar Q8 with edge midpoints, e.g. fields.temperature(domain, element=...). |
| function | `quad8_displacement_element()` | Two-component nodal serendipity Q8 on a planar quadrilateral mesh. |
| function | `quad8_plate_element()` | Nodal transverse displacement and two section slopes (w, theta_x, theta_y). |
| function | `prism15_displacement_element()` | Quadratic nodal wedge displacement at six corners and nine edge midpoints. |
| function | `hex20_displacement_element()` | Three-component S2 displacement at eight corners and twelve edge midpoints. |
| function | `tet15_mass_lumped(*, shape = (3,))` | Published enriched degree-two positive-mass tetrahedron; not C3D10M. |
| function | `composite_tet10(coordinates)` | Affine composite Tet10 local operators; select its Step using composite_tet10_policy. |
| class | `UniformStrainHex8` | Experimental uniform-gradient formulation with explicit kinematics. |
| function | `uniform_strain_hex8(*, hourglass_modulus, hourglass_scale, chunk_size = 1024, kinematics = 'small_strain')` | Declare stabilization explicitly; not an automatic C3D8R translation. |
| class | `BulkViscosityPolicy` | Public AgentFEM object. |
| class | `BulkViscosityResponse` | Public AgentFEM object. |
| class | `ExplicitHexBodyKernel` | Trusted callback: ``evaluate(material, request, geometry, displacement)``. |
| class | `ExplicitHexBodyOutput` | Public AgentFEM object. |
| class | `ExplicitHexGeometry` | Public AgentFEM object. |
| function | `explicit_hex_kernel(*, backend = 'auto', cell_workers = 1)` | Use installed native arithmetic or the reference NumPy implementation. |
| function | `native_explicit_hex_kernel(material, function, *, properties, density, identity, fallback, validate = None, workers = 1, cell_workers = 1, tile_size = None, fuse_viscosity = False)` | Bind trusted C material code, not a data-file address. |
| class | `CompositeTet10Policy` | Affine piecewise-linear composite tetrahedron; not Abaqus C3D10M. |
| function | `composite_tet10_policy(*, mean_dilatation = False, independent_center = False)` | Public AgentFEM object. |

## `agentfem.expressions`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `ExpressionError` | Raised when a scientific expression is invalid or unsupported. |
| class | `ScientificExpression` | An inspectable expression that can be lowered to UFL. |
| function | `expression(source: str \| Real \| ScientificExpression) -> ScientificExpression` | Return a validated :class:`ScientificExpression`. |
| function | `as_ufl(source, domain, *, parameters: Mapping[str, object] \| None = None)` | Validate and lower one scalar expression to UFL. |
| function | `vector_as_ufl(sources: Sequence[str \| Real \| ScientificExpression], domain, *, parameters: Mapping[str, object] \| None = None)` | Validate and lower a vector of scalar expressions to UFL. |
| function | `interpolate(target, source, *, parameters: Mapping[str, object] \| None = None) -> object` | Interpolate scalar, vector or tensor expressions into ``target``. |

## `agentfem.fatigue_fracture`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `ForceCycle` | One scalar cyclic-load definition expressed in test parameters. |
| function | `force_cycle(*, minimum: float \| None = None, maximum: float \| None = None, fmin: float \| None = None, fmax: float \| None = None, frequency: float = 1.0, waveform: str = 'sine', hold_minimum_fraction: float = 0.0, hold_maximum_fraction: float = 0.0, table = (), name: str = 'force cycle') -> ForceCycle` | Create a cyclic force from ``minimum/maximum`` or ``fmin/fmax``. |
| class | `CycleJumpDecision` | One inspectable proposal for advancing the independent cycle count. |
| class | `CycleJumpPolicy` | Bound a cycle block by predicted damage and exact output landings. |
| class | `CycleJumpRecord` | Accepted or rejected cycle-block evidence. |
| class | `CycleJumpLedger(*, start_cycle: int = 0)` | Record exact cycle progress and every jump/cutback decision. |
| class | `CyclicCohesiveResponse` | Mode-I response with separated monotonic and fatigue evidence. |
| class | `CyclicCohesiveLaw` | Replaceable power-law range fatigue layered on a bilinear envelope. |
| class | `CyclicCohesiveTransaction(law: CyclicCohesiveLaw, size: int)` | Atomic monotonic trials and cycle-block trials for cohesive points. |
| class | `MixedModeEnergyRange` | Local cohesive-energy driver from one physical peak/valley pair. |
| class | `OrderedJumpCyclePath` | One ordered closed cycle of complete local cohesive jump vectors. |
| class | `MixedModeEnergyPath` | Segment-resolved local cohesive energy evidence for one ordered path. |
| class | `OrderedMixedModeEnergyPathDriver` | Segment-resolved BK/power driver for ordered mixed-mode cycles. |
| class | `MixedModeEnergyRangeDriver` | BK/power interaction for local mixed-mode cyclic energy ranges. |
| class | `MixedModeCyclicCohesiveResponse` | Mixed-mode monotonic response with committed cyclic evidence. |
| class | `MixedModeCyclicCohesiveLaw` | Replaceable cyclic damage layered on a mixed-mode cohesive envelope. |
| class | `MixedModeCyclicCohesiveTransaction(law: MixedModeCyclicCohesiveLaw, size: int)` | Atomic full-vector cycle transaction with mixed-mode energy evidence. |
| class | `FieldStateTransaction(fields, *, assets = None)` | In-memory rollback for bulk fields and other transactional assets. |
| class | `CyclicEquilibriumPoint` | Evidence returned by one converged cyclic equilibrium solve. |
| class | `CyclicFatigueBlock` | Accepted structure-level cycle block and its error evidence. |
| class | `GlobalCyclicFatigueStep(*, cycle: ForceCycle, stop_cycle: int, interfaces, state, solve_equilibrium, jump: CycleJumpPolicy \| None = None, landing_cycles = (), maximum_opening_feedback: float = 0.02, maximum_energy_balance_error: float \| None = None, energy_ledger: CyclicWorkEnergyLedger \| None = None, ordered_path_phases = (), observe = None, name: str = 'cyclic fatigue')` | Quasi-static cyclic fatigue loop with global rollback and cutback. |
| class | `SurfaceCrackComponent` | One connected failed component in a surface-crack observation. |
| class | `SurfaceCrackObservation` | One cycle's geometric evidence on a triangular cohesive surface. |
| class | `CrackTopologyEvent` | Auditable identity change between two accepted crack observations. |
| class | `TrackedSurfaceCrack` | A connected crack component with identity stable across cycle blocks. |
| class | `SurfaceCrackTrackingFrame` | Persistent component identities and topology events at one cycle. |
| class | `SurfaceCrackTracker(*, interface_name: str, id_prefix: str \| None = None)` | Track cracks on one fixed cohesive surface by physical facet identity. |
| class | `CrackInteractionObservation` | Two-crack geometry and growth evidence at one exact cycle. |
| function | `observe_surface_crack(coordinates, facets, damage, opening, *, cycle: int, name: str = 'surface crack', damage_threshold: float = 0.95, include_boundary_front: bool = False, facet_ids = None) -> SurfaceCrackObservation` | Recover connected failed area and a three-dimensional crack front. |
| function | `surface_crack_interaction(first: SurfaceCrackObservation, second: SurfaceCrackObservation, *, first_single_growth_rate: float \| None = None, second_single_growth_rate: float \| None = None, first_double_growth_rate: float \| None = None, second_double_growth_rate: float \| None = None, coalescence_tolerance: float = 0.0) -> CrackInteractionObservation` | Compare two named fronts without hiding the single-crack baseline. |
| class | `ParisEvidence` | Postprocessed Paris-region evidence; never a crack-growth solver law. |
| function | `paris_evidence(cycles, crack_size, driving_force, *, fit_cycle_range: tuple[float, float] \| None = None, fit_mask = None, derivative_window: int = 3, driving_force_name: str = 'Delta K', crack_size_name: str = 'a', driving_force_unit: str = 'declared', crack_size_unit: str = 'declared') -> ParisEvidence` | Fit a Paris relation after simulation from ``a(N)`` and a driver. |
| function | `cyclic_cohesive(*, monotonic: BilinearCohesiveLaw \| MixedModeBilinearCohesiveLaw, fatigue_coefficient: float, fatigue_exponent: float, range_threshold: float, peak_exponent: float = 0.0, residual_exponent: float = 0.0, driver: MixedModeEnergyRangeDriver \| OrderedMixedModeEnergyPathDriver \| None = None, name: str \| None = None) -> CyclicCohesiveLaw \| MixedModeCyclicCohesiveLaw` | Create a Mode-I or mixed-mode cyclic cohesive law. |
| function | `mixed_mode_energy_range_driver(**options) -> MixedModeEnergyRangeDriver` | Create the first proportional peak/valley mixed-mode fatigue driver. |
| function | `ordered_jump_cycle(phases, jumps, *, name = 'ordered jump cycle')` | Create a closed, station-resolved local cohesive cycle. |
| function | `ordered_mixed_mode_energy_path_driver(**options) -> OrderedMixedModeEnergyPathDriver` | Create a segment-resolved non-proportional mixed-mode driver. |
| function | `field_state(fields = None, *, assets = None, **named_fields) -> FieldStateTransaction` | Create rollback state from a field mapping or named field arguments. |
| function | `global_cyclic_fatigue_step(**kwargs) -> GlobalCyclicFatigueStep` | Create a reusable extrema- or ordered-path fatigue controller. |

## `agentfem.fracture`

| Kind | Public object | Purpose |
| --- | --- | --- |
| function | `finite_strain_internal_force(displacement, test_function, material, *, measure = ufl.dx, name: str = 'F_internal_finite_strain') -> OperatorForm` | Return the current Total-Lagrangian hyperelastic internal force. |
| class | `FiniteStrainEnergyMonitor` | Accepted-frame kinetic and hyperelastic bulk energy monitor. |
| class | `FiniteStrainRegionalEnergyMonitor` | Accepted-frame energy for a partitioned hyperelastic solid. |
| function | `nonmatching_cohesive_force(pairing, displacement, law, *, negative_dofs, positive_dofs, tangential = 'mixed', tangential_stiffness = None)` | Lower fixed P1/Q1 traces to a reference interface force. |
| class | `DofMappedCohesiveForce(assembler, displacement, *, node_to_block_dof)` | Map a serial cohesive facet kernel to vector finite-element dofs. |
| class | `NamedCohesiveResponse` | Responses and aggregate energy from several named interfaces. |
| class | `CohesiveForceCollection(interfaces)` | Atomically compose independent named cohesive-interface forces. |
| function | `named_cohesive_forces(**interfaces) -> CohesiveForceCollection` | Create an atomically managed collection from named cohesive forces. |
| function | `named_mode_i_cohesive_forces(split, displacement, *, laws, normal_hints, thicknesses = None, tangential = 'free', tangential_stiffness = None, tolerance: float = 1e-10) -> CohesiveForceCollection` | Build independent named forces on one atomically split solver mesh. |
| function | `cohesive_forces(split, displacement, *, laws, normal_hints, thicknesses = None, tangential = None, tangential_stiffness = None, tolerance: float = 1e-10) -> CohesiveForceCollection` | Build a recommended force for every named split interface. |
| class | `DistributedDofMappedCohesiveForce(assembler, displacement, *, input_node_to_block_dof, input_node_owned, global_topology, global_facet_indices, local_input_nodes = None)` | MPI assembler for a physical-keyed split interface. |
| function | `p1_input_node_to_block_dof(displacement, *, number_of_input_nodes: int)` | Recover the complete serial input-node to block-DOF map. |
| function | `mode_i_cohesive_force(split: interface_api.SplitInterfaceMesh, displacement, law, *, normal_hint, thickness: float = 1.0, tolerance: float = 1e-10, tangential: str = 'free', tangential_stiffness: float \| None = None) -> DofMappedCohesiveForce \| DistributedDofMappedCohesiveForce` | Build a fixed-path cohesive force from a split mesh contract. |
| function | `cohesive_force(split: interface_api.SplitInterfaceMesh, displacement, law, *, normal_hint, tangential: str \| None = None, tangential_stiffness: float \| None = None, thickness: float = 1.0, tolerance: float = 1e-10)` | Build the recommended full-vector fixed-path interface consumer. |
| class | `FiniteStrainCohesiveResidual(bulk, cohesive)` | Assemble bulk UFL and paired-facet interface forces into one residual. |
| class | `CohesiveNewtonSolveInfo` | Convergence evidence for one native bulk-plus-interface equilibrium. |
| class | `ArcLengthOptions` | Crisfield-style spherical continuation controls. |
| class | `ArcLengthSolveInfo` | Public AgentFEM object. |
| class | `FiniteStrainCohesiveEquilibrium(residual: FiniteStrainCohesiveResidual, tangent, displacement, *, set_load = None, load_parameter = None, reference_load: float = 1.0, bcs = (), solver_options = None, control_displacement = None, reaction = None, bulk_strain_energy = None)` | Native Newton consumer for UFL bulk and zero-thickness interfaces. |
| class | `FiniteStrainCohesiveKinematicEquilibrium(residual: FiniteStrainCohesiveResidual, tangent, displacement, *, control, bcs = (), solver_options = None, control_absolute_tolerance: float = 1e-10, bulk_strain_energy = None)` | Cohesive Newton solve under one exact generalized displacement. |
| class | `FiniteStrainCohesiveArcLength(equilibrium: FiniteStrainCohesiveEquilibrium, options: ArcLengthOptions, *, initial_load: float = 0.0)` | Spherical arc-length continuation for cohesive equilibrium paths. |
| class | `MassProportionalDampingResidual(base, *, mass, velocity, coefficient: float, dt: float)` | Add ``alpha M v_mid`` with transactional dissipation accounting. |
| class | `DampingEnergyMonitor` | Add accepted viscous dissipation to an existing mechanical monitor. |
| class | `FiniteStrainCohesiveEnergyMonitor` | Typed accepted-frame energy for bulk plus cohesive dynamics. |
| class | `IsotropicWaveSpeeds` | Reference small-on-zero wave speeds for one isotropic material. |
| class | `IncrementalWaveSpeeds` | Small-on-large bulk-wave modes about one homogeneous deformation. |
| class | `PrincipalSurfaceWaveSpeed` | Reference-coordinate principal surface-wave secular solution. |
| function | `neo_hookean_material_tangent(deformation_gradient, material) -> np.ndarray` | Return ``A[i,J,k,L] = dP[i,J]/dF[k,L]`` for a supported energy. |
| function | `incremental_wave_speeds(deformation_gradient, direction, material, *, direction_configuration: str = 'current') -> IncrementalWaveSpeeds` | Return homogeneous small-on-large bulk-wave speeds. |
| function | `principal_surface_wave_speed(deformation_gradient, material: hyperelasticity.NeoHookeanProperties, *, propagation_axis: int = 0, scan_points: int = 320) -> PrincipalSurfaceWaveSpeed` | Solve the 2D small-on-large principal surface-wave secular problem. |
| function | `isotropic_reference_wave_speeds(material) -> IsotropicWaveSpeeds` | Return unstretched 3D isotropic ``c_d``, ``c_s``, and ``c_R``. |
| class | `StableTimeIncrement` | Visible compatibility view of Procedure-owned stability evidence. |
| class | `CohesiveCrackHistory` | Crack-front position and window-fitted speed on a fixed path. |
| class | `CrackPropagationFit` | Representative crack speed fitted across a declared path interval. |
| class | `InterfaceFrontHistory` | Front position and fitted speed for one declared interface signal. |
| class | `CohesiveFrontEnsemble` | Crack-front evidence from multiple thresholds and physical signals. |
| class | `PreloadTransferReport` | Evidence for a quasi-static displacement to Explicit state transfer. |
| function | `transfer_preload_to_explicit(preload_displacement, *, state, mass, residual, initial_velocity = None, mode: str = 'equilibrium', force_tolerance: float = 1e-08, acceleration_projection = None, energy_monitor = None, source_energy: float \| None = None, source_step: str \| None = None, destination_step: str \| None = None) -> PreloadTransferReport` | Initialize ``u/v/a`` consistently from a quasi-static preload state. |
| function | `cohesive_crack_tip(path_coordinate, damage, *, threshold: float = 0.95, direction: str = 'increasing') -> float` | Locate the contiguous crack front by interpolating a damage threshold. |
| function | `disconnected_interface_failure_fraction(path_coordinate, damage, *, threshold: float = 0.95, direction: str = 'increasing') -> float` | Return failed-path fraction disconnected from the seeded crack front. |
| function | `crack_tip_history(time_values, path_coordinate, damage_frames, *, threshold: float = 0.95, fit_window: int = 5, direction: str = 'increasing') -> CohesiveCrackHistory` | Build a crack history without single-failed-element speed spikes. |
| function | `fit_crack_propagation_speed(history: CohesiveCrackHistory, *, start_position: float, end_position: float, minimum_samples: int = 3) -> CrackPropagationFit \| None` | Fit one representative speed over a fixed physical path interval. |
| function | `fit_front_speed(*, connected, start_position, end_position, sampling = 'events', minimum_samples = 3, advance_tolerance = 0.0, position_tolerance = 0.0)` | Fit a measured, nondecreasing connected front over a traversed interval. |
| function | `interface_front_history(time_values, path_coordinate, signal_frames, *, signal: str, threshold: float, fit_window: int = 5, direction: str = 'increasing') -> InterfaceFrontHistory` | Track a contiguous interface front from any increasing damage signal. |
| function | `cohesive_front_ensemble(trace: CohesiveInterfaceTrace, *, damage_thresholds = (0.5, 0.75, 0.95), opening_thresholds = (), dissipation_thresholds = (), fit_window: int = 5, direction: str = 'increasing') -> CohesiveFrontEnsemble` | Build observer-sensitivity evidence from a portable interface trace. |
| function | `compare_curve(reference_coordinate, reference_values, simulation_coordinate, simulation_values, *, coordinate_name: str = 'coordinate', quantity_name: str = 'value') -> ScientificComparison` | Interpolate a simulated curve onto observed coordinates and compare. |
| function | `compare_mach_cone(*, crack_speed: float, shear_wave_speed: float, observed_angle: float, unit: str = 'radian') -> ScientificComparison` | Compare an observed Mach angle with ``asin(c_s/v)``. |
| function | `compare_rectilinear_field(reference_x, reference_y, reference_values, simulation_x, simulation_y, simulation_values, *, quantity_name: str = 'field', reference_mask = None, simulation_mask = None) -> ScientificComparison` | Compare scalar maps after bilinear interpolation on their overlap. |
| function | `compare_rectilinear_observations(reference, simulation, *, quantity_name: str \| None = None) -> ScientificComparison` | Compare two portable rectilinear observations with semantic checks. |
| function | `mach_cone_angle(*, crack_speed: float, shear_wave_speed: float) -> float` | Return the ideal Mach angle ``asin(c_s / v)`` in radians. |
| function | `separation_regime(*, crack_speed: float, rayleigh_wave_speed: float, shear_wave_speed: float, failed_fraction: float, simultaneous_failed_fraction: float, spall_fraction: float = 0.8, rapid_failed_fraction: float \| None = None, ligament_traction_ratio: float \| None = None, pressure_wave_speed: float \| None = None) -> str` | Classify one frame with explicit crack-speed and spall evidence. |
| function | `estimate_stable_time_increment(*, characteristic_length, dilatational_speed: float, safety_factor: float = 0.8, interface_stiffness: float \| None = None, interface_area: float \| None = None, negative_mass: float \| None = None, positive_mass: float \| None = None) -> StableTimeIncrement` | Estimate explicit stability from body transit and interface oscillator. |
| function | `minimum_cell_nodal_spacing(domain) -> float` | Return an MPI-global conservative spacing from cell geometry nodes. |
| class | `DynamicEnergyLedger` | Accepted-frame external work and mechanical-energy closure. |
| class | `CohesiveInterfaceTrace` | Portable accepted-frame record on one fixed cohesive interface. |
| class | `DynamicFractureEvidenceBundle` | Trace, fields, energies, comparisons, and provenance for one condition. |
| class | `ScientificComparison` | Common scalar evidence for a simulation-to-observation comparison. |

## `agentfem.histories`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `FieldHistory` | A sampled scalar or finite-element field over physical time. |
| function | `field_history(source, **kwargs) -> FieldHistory` | Create a generic field-history recorder. |
| function | `temperature(source, *, name: str = 'temperature', unit: str = 'K', **kwargs) -> FieldHistory` | Create a physical-time temperature history. |

## `agentfem.interactions`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `ContactProperty` | Share local laws across boundaries, never tool motion or contact history. |
| class | `ShellContact` | Bind profiles in an ordered plane. Offset is measured from the midsurface. |

## `agentfem.interfaces`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `CohesiveResponse` | One Mode-I traction--separation update. |
| class | `VectorCohesiveResponse` | Local-basis response of a two- or three-dimensional interface. |
| class | `MixedModeBilinearCohesiveLaw` | Bilinear mixed-mode cohesive law for proportional loading paths. |
| class | `BilinearCohesiveLaw` | Irreversible bilinear Mode-I cohesive law. |
| class | `CohesiveTransaction(law: BilinearCohesiveLaw, size: int)` | Trial/commit/rollback state for a batch of cohesive points. |
| class | `MixedModeCohesiveTransaction(law: MixedModeBilinearCohesiveLaw, size: int)` | Trial/commit state for :class:`MixedModeBilinearCohesiveLaw`. |
| class | `PairedLineFacets` | Deterministically paired zero-thickness line facets for a 2D mesh. |
| class | `PairedSurfaceFacets` | Deterministically paired zero-thickness triangular facets in 3D. |
| class | `SplitInterfaceMesh` | Array-level result of splitting one conforming interface manifold. |
| class | `NamedSplitInterfaceMesh` | One solver mesh carrying several disjoint named cohesive surfaces. |
| class | `InterfaceRigidModeAudit` | Rigid-body constraint rank of a split-interface model. |
| function | `audit_split_interface_rigid_modes(split: SplitInterfaceMesh \| NamedSplitInterfaceMesh, *, constrained_components, tangential = 'free', active_facets = None, rank_tolerance: float \| None = None, error_if_singular: bool = False) -> InterfaceRigidModeAudit` | Audit rigid translations and rotations before creating a solver mesh. |
| function | `create_dolfinx_split_mesh(split: SplitInterfaceMesh \| NamedSplitInterfaceMesh, *, comm = None, cell_type: str \| None = None, input_order: str = 'counterclockwise')` | Create an executable DOLFINx mesh for an audited split interface. |
| class | `CohesiveFacetResponse` | Trial force, kinematics and energy from paired interface facets. |
| class | `ModeIKinematicsAudit` | Accepted-state check that a declared Mode-I path remains Mode-I. |
| function | `audit_mode_i_kinematics(response: CohesiveFacetResponse, *, ratio_limit: float = 0.1, absolute_tolerance: float = 1e-12, error_if_exceeded: bool = False) -> ModeIKinematicsAudit` | Check tangential jump without changing cohesive history. |
| class | `CohesiveElementTangents` | Element-node layouts and consistent scalar-dof tangent matrices. |
| class | `ModeICohesiveFacetAssembler(topology: PairedLineFacets, law, *, number_of_nodes: int, thickness: float = 1.0, tangential: str = 'free', tangential_stiffness: float \| None = None)` | Two-point line integration for a fixed-path 2D interface. |
| class | `ModeICohesiveSurfaceAssembler(topology: PairedSurfaceFacets, law, *, number_of_nodes: int, tangential: str = 'free', tangential_stiffness: float \| None = None)` | Three-point integration of linear triangular interfaces in 3D. |
| function | `pair_coincident_surface_facets(coordinates, negative_facets, positive_facets, *, normal_hint, tolerance: float = 1e-10) -> PairedSurfaceFacets` | Pair coincident three-node triangular facets in 3D. |
| function | `pair_coincident_line_facets(coordinates, negative_facets, positive_facets, *, normal_hint, tolerance: float = 1e-10) -> PairedLineFacets` | Pair coincident two-node line facets with a declared normal direction. |
| function | `split_rectangle(*, length, lower_height, upper_height, cells_along, cells_below, cells_above)` | Build a Q1 rectangle with a split horizontal interface at y=0. |
| function | `split_conforming_line_interface(coordinates, cells, interface_facets, *, positive_cells, front_nodes = ()) -> SplitInterfaceMesh` | Duplicate nodes on a declared conforming 2D cell interface. |
| function | `split_conforming_surface_interface(coordinates, cells, interface_facets, *, positive_cells) -> SplitInterfaceMesh` | Duplicate nodes on a declared conforming triangular surface in 3D. |
| function | `split_conforming_named_interfaces(coordinates, cells, named_interfaces) -> NamedSplitInterfaceMesh` | Atomically split several disjoint conforming cohesive manifolds. |
| function | `split_conforming_cell_interface(coordinates, cells, *, positive_cells) -> SplitInterfaceMesh` | Split the internal facet separating two declared cell partitions. |
| class | `CohesiveSurface` | Public description of a fixed-path zero-thickness interface. |
| function | `elastic_cohesive(*, normal_stiffness, tangential_stiffness, second_tangential_stiffness = None, name = 'elastic traction-separation')` | Undamaged reference-area interface elasticity with explicit local stiffnesses. |
| function | `pair_nonmatching_triangles(negative, positive, *, tolerance, maximum_points = 200000)` | Experimental fixed coplanar P1 common-refinement trace integration. |
| function | `reference_trace(vertices, cells, *, topology, tolerance, geometry = 'affine')` | Create fixed reference geometry with its original P1 or affine Q1 trace. |
| function | `project_reference_points(surface, points, *, maximum_distance, require_unique_normal = True)` | Bounded closest-point query on original Q1 geometry, not contact detection. |
| function | `propose_reference_adjustment(negative, positive, *, selected_nodes, maximum_distance, tolerance)` | Return an explicit strain-free geometry proposal; never change a live mesh. |
| function | `initial_nodal_bond(negative, positive, *, eligible_nodes, tolerance)` | Pair explicitly eligible coincident Q1 nodes once, without snapping. |
| function | `pair_reference_traces(negative, positive, *, tolerance, maximum_points = 200000)` | Common-refinement pairing without replacing the original field bases. |
| function | `bilinear_cohesive(*, strength: float, fracture_energy: float, initial_stiffness: float, compression_stiffness: float \| None = None, name: str = 'bilinear Mode-I cohesive law') -> BilinearCohesiveLaw` | Create a bilinear Mode-I cohesive law. |
| function | `mixed_mode_bilinear_cohesive(*, normal_strength: float, shear_strength: float, normal_fracture_energy: float, shear_fracture_energy: float, normal_stiffness: float, tangential_stiffness: float, interaction: str = 'bk', interaction_exponent: float = 1.45, compression_stiffness: float \| None = None, residual_tangential_fraction: float = 0.0, friction_coefficient: float = 0.0, friction_regularization: float = 1e-08, name: str = 'bilinear mixed-mode cohesive law') -> MixedModeBilinearCohesiveLaw` | Create a quadratic-initiation, energy-evolution mixed-mode law. |
| function | `cohesive_surface(*, law, mode: str = 'normal', name: str = 'cohesive surface') -> CohesiveSurface` | Declare a fixed-path zero-thickness cohesive interface. |
| function | `cohesive_characteristic_length(*, young: float, fracture_energy: float, strength: float) -> float` | Return the declared scale ``E * Gamma / strength**2``. |
| function | `reference_trace_from_boundary(displacement, boundary, *, tolerance = 1e-10, geometry = 'affine')` | Extract an outward reference trace and DOF map from a named boundary. |

## `agentfem.manifests`

| Kind | Public object | Purpose |
| --- | --- | --- |
| function | `read(path: str \| Path, *, schema: str \| None = None) -> dict[str, object]` | Read and validate one versioned JSON manifest. |
| function | `result(path: str \| Path) -> dict[str, object]` | Read a SimulationResult manifest and reject duplicate field names. |
| function | `campaign(path: str \| Path) -> dict[str, object]` | Read a campaign report and reject duplicate case identities. |

## `agentfem.learning`

| Kind | Public object | Purpose |
| --- | --- | --- |
| function | `predict_fields(request, *, predict, domain, output_shapes, fallback = None, diagnostics = None, check = None, fallback_check = None, source = 'neural_operator') -> Prediction` | Route a batch atomically; never interpret solver exceptions as domain misses. |
| function | `scale_linear_response(prediction, *, load_ratios, assumption, target_in_domain)` | Scale degree-one fields along fixed load rays with explicit justification. |
| class | `FieldBoundsError(name, case, side)` | A finite real field violated a declared physical bound. No repair applied. |
| class | `FieldPredictor` | Checked callable returned by FieldSignature.bind. No model serialization. |
| class | `FieldSignature` | Physical inputs and outputs, excluding the leading batch dimension. |
| function | `nodal_output(target, *, name, unit, coordinate_unit, components = ())` | Describe one serial, single-valued nodal output for training and reuse. |
| function | `evaluate_fields(models, *, training_ids, validation, calibration_ids, test_ids, limits, objective, coverage, load_calibration, load_test = None, expected_plan = None, confidence = None, regions = None, region_limits = None, objective_regions = (), partition_inputs = None)` | Freeze selection and calibration, then confirm on disjoint group IDs. |
| function | `field_review_summary(report, *, expected_evaluation)` | Summarize a completed, reviewer-pinned test without names or arrays. |
| class | `FieldDecision` | One direct prediction, checked reference result, abstention or failure. |
| class | `SolveBudget(calls: int)` | Explicit process-local allowance, counted at entry to a reference call. |
| function | `route_fields(request, *, model: FieldPredictor, domain, check, policy_id: str, reference: FieldPredictor \| None = None, reference_check = None, budget: SolveBudget \| None = None) -> FieldDecision` | Screen exactly one case. A reference callable alone grants no permission. |
| function | `audit_field_decisions(decisions, *, expected_requests, direct_checks = None, iid_confidence = None)` | Summarize one frozen cohort with at most one decision per physical request. |
| function | `field_run_summary(record, *, expected_run, iid_confidence = None)` | Recount a pinned historical field run, not the current live channel. |
| class | `FieldReviews(ledger, *, calls, expected_ledger = None)` | Persistent reference allowance for one controller on a trusted local disk. |
| class | `ModelReleases` | A pinned view of a project's opt-in model channel on trusted local disk. |
| function | `calibrate_field_errors(predict, *, model_id, development_ids, calibration, limits, coverage, confidence = None, regions = None, region_limits = None, held_out = None, load_held_out = None, expected_calibration = None)` | Bound the largest error/limit ratio for an exchangeable future group. |
| function | `calibrated_peak_interval(values, *, field, calibration, model_id, expected_calibration, regions = None)` | Invert a calibrated relative error on absolute component peaks. |
| function | `threshold_clear(intervals, *, threshold, guard = 0.0)` | Are all closed intervals strictly outside an absolute decision band? |
| function | `sampled_field_errors(reference, predicted, *, regions = None, reference_points = None, predicted_points = None)` | Audit scalar probes (case, point) or vectors (case, channel, point). |
| function | `select_field_model(candidates, *, validation, held_out, limits, objective, training_ids, load_held_out = None, regions = None, region_limits = None, objective_regions = (), validation_only = False, candidate_ids = None, expected_selection = None)` | Rank fitted predictors by a single metric, then test only the winner. |
| class | `ConditionSpec` | A physical condition and the declared way it enters an objective. |
| class | `IntegrationEvidence` | Independent objective re-integration and refinement evidence. |
| class | `IntegrationPlan` | Training, held-out validation, and optional refinement integration. |
| class | `IntegrationRule` | One inspectable numerical-integration point set. |
| class | `NeuralFieldSpec` | Provider-neutral contract for PINN, DEM, XDEM, and related solvers. |
| class | `NeuralRepresentation` | How one neural function represents one or more unknown fields. |
| class | `ObjectiveTerm` | One named contribution to a neural-field optimization objective. |
| class | `SamplingPlan` | Inspectable coordinates or integration samples for one physical set. |
| class | `TrainableParameter` | A physical parameter inferred jointly with one or more fields. |
| function | `integration_consistency_check(plan: IntegrationPlan, *, training_value: float, validation_value: float, refinement_values = (), balance_error: float \| None = None, relative_tolerance: float = 0.05) -> IntegrationEvidence` | Compare optimized and held-out integration without trusting loss alone. |
| class | `NeuralFieldExecutionRequest` | Immutable input supplied to a user- or package-owned executor. |

## `agentfem.mechanics`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `ConformingElasticity(*, study, mesh, material, quadrature = None)` | Small-strain TRI6/QUAD8 or convex polygons, unit thickness. |
| function | `displacement_controlled_response(model, step, *, on, component = 0, monitor = None, monitor_component = 1)` | Return accepted factor, mean boundary displacement and reaction arrays. |
| function | `load_controlled_response(model, step, *, support, monitor, component = 0, monitor_component = 1)` | Measure a conservative traction-driven accepted path. |
| function | `periodic_elasticity(model, target, *, anchor, amplitude = 0.001, periodic_tolerance = 1e-09, name = 'periodic_elasticity')` | Solve all 3/6 macrostrain cases on a rectangular matching periodic cell. |
| function | `apparent_poisson_ratio(target, *, axial_axis, transverse_axis, axial_faces, transverse_faces, axial_length, transverse_length, strain_tolerance = 1e-12)` | Measure finite-specimen strains from area-averaged gauge displacements. |
| function | `elastic_engineering_properties(stiffness)` | Directional E_i and nu_ij=-S_ji/S_ii; no isotropy assumption. |
| class | `CreepEnergyFrame` | Accepted work and energy evidence for one physical-time increment. |
| class | `CreepIncrementInfo` | Public AgentFEM object. |
| class | `CreepPathInfo` | Public AgentFEM object. |
| class | `DirectHarmonicStep` | One direct steady-state harmonic solve with separated ownership. |
| class | `DirectHarmonicSweepStep` | A bounded-memory ordered frequency sweep over one prepared Step. |
| class | `DirectorShellKinematics` | Finite-rotation surface measures at one material point. |
| class | `FiberCurveKinematics` | Objective bending measures for one material fibre curve. |
| class | `ReconstructedFiberCurvature` | Owned-cell fibre curvatures plus neighbour reconstruction evidence. |
| class | `RotationFreeEdgeBoundarySemantics` | Declare the two work-conjugate boundary pairs of a thin shell. |
| class | `FibrousShellCompatibilityExpressions` | Minimal mixed-field compatibility residuals for a no-slip layer. |
| class | `FibrousShellKinematicsExpressions` | Symbolic operator-owned measures consumed by a fibrous-shell law. |
| class | `ImplicitCreepStep` | Adaptive backward-Euler creep step with global Newton equilibrium. |
| class | `ExperimentalFiniteStrainPlasticityStep` | Stateful Total-Lagrangian J2 equilibrium with ordinary strong BCs. |
| class | `FiniteStrainJ2AffineTransaction` | Constraint-neutral trial/commit state for finite-strain J2 Newton. |
| class | `FiniteStrainJ2StateTransaction` | Constraint-neutral trial/commit state for finite-strain J2 Newton. |
| class | `FiniteStrainJ2StandardProblem` | Stateful Total-Lagrangian J2 equilibrium with ordinary strong BCs. |
| class | `FiniteStrainPlasticityIncrementInfo` | Public AgentFEM object. |
| class | `FiniteStrainPlasticityPathInfo` | Accepted and attempted increments for a standard finite-strain J2 path. |
| class | `J2IncrementInfo` | Public AgentFEM object. |
| class | `J2LoadPathInfo` | Public AgentFEM object. |
| class | `J2PlasticityStep` | Incremental global equilibrium using a 3D small-strain J2 material. |
| class | `SmallStrainMaterialIncrementInfo` | Evidence for one attempted equilibrium increment. |
| class | `SmallStrainMaterialPathInfo` | Public AgentFEM object. |
| class | `SmallStrainMaterialStep` | Implicit Newton Step driven by an ordinary small-strain material. |
| class | `FiniteStrainMaterialStep(*, displacement, material, duration, external_force = None, constraints = (), study = None, incrementation = None, solver_options = None, quadrature_degree = 2, amplitude = None, properties = (), name = 'finite_strain_material', progress = True, time_unit = None, plane_stress = None, checkpoint = None, output_every = 1, temperature = None, material_points = (), unit_system = None, reference_thickness = None, field_variables = None)` | Experimental serial 3D/planar, strong-BC history-material Step. |
| class | `HarmonicViscoelasticStep` | Direct harmonic generalized-Maxwell equilibrium in a real PETSc build. |
| class | `ModalAnalysisStep` | Constrained linear modes from ``K phi = lambda M phi``. |
| class | `QuasistaticViscoelasticStep` | Incremental equilibrium for a small-strain generalized-Maxwell solid. |
| class | `ViscoelasticEnergyFrame` | Exact constitutive work--storage--dissipation ledger. |
| class | `ViscoelasticIncrementInfo` | Accepted equilibrium evidence for one physical-time increment. |
| class | `ViscoelasticPathInfo` | Resolved fixed physical-time path. |
| class | `ViscoelasticQuadratureState` | Typed committed/trial Maxwell state and current response fields. |
| function | `implicit_creep_step(*, displacement, material, duration: float, external_force, constraints = (), study = None, incrementation = None, solver_options = None, quadrature_degree: int \| None = None, creep_strain_error_tolerance: float \| None = None, time_unit: str \| None = None, material_points = (), unit_system = None, progress = True, status_file = None, amplitude = None, temperature = None, heat_fraction = None, thermal_constraints = (), coupling_options = None, name: str = 'implicit_creep', _experimental_distributed: bool = False) -> ImplicitCreepStep` | Build 3D, axisymmetric or unit-thickness plane-strain implicit creep. |
| function | `experimental_finite_strain_j2_step(*, displacement, material: FiniteStrainJ2Logarithmic, external_force = None, constraints = (), incrementation = None, solver_options = None, quadrature_degree: int = 2, amplitude = None, name: str = 'finite_strain_j2_experimental') -> ExperimentalFiniteStrainPlasticityStep` | Compatibility alias for :func:`finite_strain_j2_standard_problem`. |
| function | `finite_strain_j2_affine_problem(*, displacement, material: FiniteStrainJ2Logarithmic \| QuadratureMaterialMap, constraint, contact = None, contact_quadrature_degree: int \| None = None, contact_integration: str \| Mapping[str, str] = 'gauss', normal_augmentation = None, external_force = None, incrementation = None, solver_options = None, quadrature_degree: int = 2, output_every: int \| None = 1, output_factors = (), progress = True, status_file = None, checkpoint_policy = None, name: str = 'finite_strain_j2')` | Build stateful finite-strain J2 under exact affine/MPC kinematics. |
| function | `finite_strain_j2_mixed_affine_problem(*, target, material: FiniteStrainJ2Logarithmic \| QuadratureMaterialMap, constraint, incrementation = None, solver_options = None, quadrature_degree: int = 2, output_every: int \| None = 1, output_factors = (), progress = True, status_file = None, checkpoint_policy = None, name: str = 'finite_strain_j2_mixed')` | Build mixed logarithmic-J2 equilibrium under affine kinematics. |
| function | `finite_strain_j2_standard_problem(*, displacement, material: FiniteStrainJ2Logarithmic \| QuadratureMaterialMap, external_force = None, follower_loads: bool = False, load_identity = None, constraints = (), contact = None, incrementation = None, solver_options = None, quadrature_degree: int = 2, contact_quadrature_degree: int \| None = None, contact_integration: str \| Mapping[str, str] = 'gauss', normal_augmentation = None, amplitude = None, output_every: int \| None = 1, output_factors = (), progress = True, status_file = None, checkpoint_policy = None, name: str = 'finite_strain_j2') -> FiniteStrainJ2StandardProblem` | Build stateful finite-strain J2 under ordinary strong boundaries. |
| function | `direct_harmonic_step(*, displacement, system: DirectHarmonicSystem, frequency: float \| None = None, angular_frequency: float \| None = None, constraints = (), load_phase: float = 0.0, study = None, solver_options = None, name: str = 'direct_harmonic') -> DirectHarmonicStep` | Build one direct harmonic Step from explicit operator contributions. |
| function | `harmonic_frequency_sweep_step(point_step: DirectHarmonicStep, *, frequencies, responses = (), execution_order: str = 'forward', scientific_assets: dict[str, object] \| None = None, status_file = None, name: str \| None = None) -> DirectHarmonicSweepStep` | Create a reusable ordered sweep around one direct harmonic Step. |
| function | `harmonic_viscoelastic_step(*, displacement, material, frequency: float \| None = None, angular_frequency: float \| None = None, external_force = None, constraints = (), density: float \| None = None, load_phase: float = 0.0, temperature: float \| None = None, study = None, solver_options = None, name: str = 'harmonic_viscoelastic') -> HarmonicViscoelasticStep` | Build one direct 3D harmonic generalized-Maxwell equilibrium Step. |
| function | `j2_plasticity_step(*, displacement, material, external_force, eigenstrains = (), constraints = (), study = None, unit_system = None, incrementation = None, solver_options = None, quadrature_degree: int = 2, progress = True, status_file = None, amplitude = None, name: str = 'j2_plasticity', _experimental_distributed: bool = False) -> J2PlasticityStep` | Build a 3D, axisymmetric, or unit-thickness planar J2 step. |
| function | `small_strain_material_step(*, displacement, material, external_force, constraints = (), study = None, incrementation = None, solver_options = None, quadrature_degree = 2, progress = True, status_file = None, amplitude = None, duration = None, time_unit = 's', temperature = None, material_points = (), unit_system = None, name = 'small_strain_material') -> SmallStrainMaterialStep` | Build implicit small-strain equilibrium, optionally on a physical-time path. |
| function | `director_shell_kinematics(reference_tangents, current_tangents, director, *, director_gradient = None, reference_director = None, reference_director_gradient = None) -> DirectorShellKinematics` | Evaluate objective membrane, shear, and curvature measures. |
| function | `fiber_curve_kinematics(reference_tangents, current_tangents, reference_direction, current_direction, *, current_direction_gradient, reference_direction_gradient = None) -> FiberCurveKinematics` | Evaluate in-plane and normal curvature changes of one fibre family. |
| function | `reconstruct_fiber_curvature(domain, current_directions, current_tangents, *, rings: int = 2, weight_power: float = 1.0, condition_limit: float = 10000000000.0) -> ReconstructedFiberCurvature` | Reconstruct in-plane and normal fibre curvature on owned cells. |
| function | `rotation_free_edge_boundary(*, translation: str, bending: str, name: str = 'rotation_free_edge') -> RotationFreeEdgeBoundarySemantics` | Create an inspectable rotation-free shell edge contract. |
| function | `fibrous_shell_compatibility_ufl(reference_tangents, current_tangents, director, *, reference_fibers, current_fibers) -> FibrousShellCompatibilityExpressions` | Return the minimal exact-constraint residual for mixed shell fields. |
| function | `fibrous_shell_kinematics_ufl(reference_tangents, current_tangents, director, *, reference_fibers, current_fibers, current_fiber_gradients, reference_director = None, reference_fiber_gradients = None) -> FibrousShellKinematicsExpressions` | Build the nine objective fibrous-shell measures as UFL expressions. |
| function | `surface_deformation_gradient(reference_tangents, current_tangents) -> np.ndarray` | Return the three-dimensional tangential deformation lift. |
| function | `quasistatic_viscoelastic_step(*, displacement, material, duration: float, steps: int \| None = None, time_points = None, incrementation = None, time_error_tolerance: float \| None = None, external_force = None, constraints = (), study = None, solver_options = None, quadrature_degree: int = 2, amplitude = None, temperature = None, time_unit: str \| None = None, progress = True, status_file = None, checkpoint_policy = None, name: str = 'viscoelastic') -> QuasistaticViscoelasticStep` | Build a 3D quasi-static generalized-Maxwell Step. |

## `agentfem.operators`

| Kind | Public object | Purpose |
| --- | --- | --- |
| function | `geometric_stiffness(target, stress, *, measure = ufl.dx, name = 'KG')` | Return KG with tension-positive stress (compression destabilizes). |
| function | `shell_geometric_stiffness(stiffness, reference_displacement, *, follower_pressure = None, name = 'KG')` | Signed shell stability tangent KG - KP about a frozen static field. |
| function | `scalar_nodal_block(cell_type, cells, *, coordinates, conductivity = None, reaction = None, source = None, quadrature_degree = 6)` | Build a quadratic scalar block for problems.solve_nodal_blocks (serial). |
| class | `PlanarBeam(field, *, frame, axial_rigidity, bending_rigidity, formulation = 'total', transport = 'rigid')` | Small-strain beam in a fixed plane, with finite chord rotation. |
| function | `axial_member_operator(trial, test, *, axial_rigidity, offset = None, name = 'K_axial')` | Linear truss on affine 3D intervals. Each segment defines its own tangent. |
| function | `timoshenko_beam_operator(trial, test, *, frame, rigidities, name = 'K_beam') -> OperatorForm` | Build a straight P1/P1 beam's six-channel elastic stiffness. |
| function | `timoshenko_mass_operator(trial, test, *, frame, line_density, rotary_inertias, name = 'M_beam')` | Consistent mass for the six-DOF Timoshenko beam. |
| function | `euler_bernoulli_beam_operator(trial, test, *, frame, rigidities, name = 'K_beam')` | Cubic Hermite bending with linear axial displacement and twist. |
| function | `euler_bernoulli_mass_operator(trial, test, *, frame, line_density, polar_inertia, bending_inertias = (0.0, 0.0), name = 'M_beam', planar_configuration = None)` | Consistent mass, with optional rotary inertia per length about e1, e2. |
| function | `beam_geometric_stiffness(trial, test, *, frame, axial_force, theory, name = 'KG_beam')` | Conservative transverse initial-stress stiffness; compression is negative. |
| function | `reissner_mindlin_plate_operator(trial, test, *, bending_rigidity, shear_rigidity, poisson, name = 'K_plate', integration = 'full') -> OperatorForm` | Flat plate with transverse displacement and section slopes, not axial rotations. |
| function | `plate_mass_operator(trial, test, *, density, thickness, name = 'M_plate')` | Consistent translational and rotary inertia for the same section slopes. |
| class | `PlanarPipe` | Circular pipe on a polygonal centerline, with optional elbow regions. |
| function | `planar_frame_operator(trial, test, *, rigidities, theory = 'timoshenko', name = 'K_frame')` | Frame stiffness on any 2D polyline with continuous P1 (Ux, Uy, Rz). |
| function | `planar_frame_load(test, *, on = None, at = None, force = (0.0, 0.0), moment = 0.0, name = 'frame_load')` | Apply the given global (Fx, Fy) and CCW couple at selected ends or vertices. |
| function | `dkt_curvature(argument)` | Small-rotation DKT curvature tensor in the ambient 3-D frame. |
| function | `dkt_pressure(test, *, pressure, normal = None, outward_from = None, name = 'F_pressure')` | Uniform dead pressure on affine DKT triangles, including nodal moments. |
| function | `laminated_shell_operator(trial, test, *, section, direction, normal = None, outward_from = None, drilling_scale = 1e-06, drilling = 'spin', shear_correction = 5 / 6, name = 'K_laminate')` | Small-rotation DKT triangle or MITC4 / MITC4+ quad with an ordered laminate. |
| function | `shell_drilling_operator(stiffness, *, name = 'K_drill')` | Numerical part already included in laminate K; half its quadratic form is stabilization energy. |
| function | `shell_pressure(test, *, pressure, normal = None, outward_from = None, name = 'F_pressure')` | Dead normal pressure on Q1/Q8 quadrilaterals or DKT triangles (with moments). |
| function | `linear_shell_operator(trial, test, *, young, poisson, thickness, shear_correction = 5 / 6, drilling_scale = None, name = 'K_shell')` | Small-rotation, isotropic shell on a 3D midsurface. |
| function | `linear_shell_mass_operator(trial, test, *, density, thickness, inertia = None, name = 'M_shell')` | Consistent DKT or Q1 shell mass for a uniform symmetric section. |
| function | `solid_shell_stiffness(displacement, material, *, thickness_axis = 2)` | Small-strain, isotropic Hex8 with 1 x 1 x 5 thickness integration. |
| function | `elastic_joint(pair, law, *, normal, tangent = None, normal_expansion = 0.0, measure = ufl.dx)` | Constant-frame planar joint, with a pair of displacement traces. |
| function | `line_shell_operator(trial, test, *, young, poisson, thickness, axisymmetric = False, layer_radius = False, name = 'K_line_shell')` | Elastic planar strip (unit width, free lateral contraction) or full revolution. |
| function | `line_shell_load(test, *, traction = None, pressure = None, outward_from = None, on = None, axisymmetric = False, name = 'line_load')` | Global traction or dead pressure per midsurface area, including nodal moments. |
| function | `plastic_shell(model, *, thickness, layers = 5, local_gradients = False, interpolation = None, thickness_rule = None)` | History-bearing section on a flat XY triangle or four-node quad midsurface. |
| function | `projected_dilatation(displacement)` | Live div(u) projected to cell constants (T6) or linear functions (Q8, prism15). |
| class | `LumpedMassOperator` | Diagonal mass operator owned by the mathematical operator layer. |
| class | `NonlinearOperatorContribution` | Additive nonlinear contribution consumed by a numerical Procedure. |
| class | `OperatorForm` | Named scientific operator with a current backend expression. |
| function | `action(operator, field)` | Return the algebraic action of a matrix-like operator on a field. |
| function | `assemble_matrix(operator, *, bcs = None, backend = None)` | Assemble an operator-level matrix from an ``OperatorForm`` or UFL form. |
| function | `assemble_vector(operator, *, backend = None)` | Assemble an operator-level vector from an ``OperatorForm`` or UFL form. |
| function | `bilinear_form(operator, left, right) -> float` | Return the algebraic scalar ``left^T operator right``. |
| function | `body_force_vector(force, test_function, *, measure = ufl.dx) -> OperatorForm` | Create a body-force/source vector ``F``. |
| function | `boundary_load_vector(load = None, test_function = None, *, value = None, target = None, measure = None, location = None) -> OperatorForm` | Create a boundary load vector ``F_boundary``. |
| function | `boundary_force_vector(*, target, value = None, location = None, load = None) -> OperatorForm` | Create a boundary force vector from a load object or value/location pair. |
| function | `boundary_model_vector(boundary_model, velocity, test_function = None) -> OperatorForm` | Create a vector contribution from a weak boundary model. |
| function | `capacity_operator(temperature, capacity, *, measure = ufl.dx) -> OperatorForm` | Create a capacity/storage operator ``C``. |
| function | `combine(*operators, name: str = 'combined_operator', kind: str = 'combined_operator') -> OperatorForm` | Combine operator forms or raw UFL expressions into one operator form. |
| function | `compile_form(operator: OperatorForm, *, backend = None)` | Compile an ``OperatorForm`` or raw UFL form. |
| function | `conduction_operator(temperature, conductivity, *, measure = ufl.dx) -> OperatorForm` | Create a conduction/diffusion stiffness operator ``K``. |
| function | `damping_operator(trial_function, test_function = None, coefficient = None, *, measure = ufl.dx) -> OperatorForm` | Create a viscous damping operator ``C``. |
| function | `dual_product(vector_operator, field) -> float` | Return the global discrete pairing ``field^T vector_operator``. |
| function | `diffusion_operator(trial_function, test_function = None, conductivity = None, *, measure = ufl.dx) -> OperatorForm` | Create a scalar diffusion/conduction operator. |
| function | `force_vector(target, loads = None, *, load = None, study = None) -> OperatorForm` | Create a total force/source vector from one or more load objects. |
| function | `form_arity(expression) -> int \| None` | Return the number of UFL arguments, or ``None`` for opaque backends. |
| function | `from_ufl(expression, *, name: str, kind: str = 'custom_operator', family: str = 'custom', role: str \| None = None) -> OperatorForm` | Adopt an integrated UFL form without changing its numerical expression. |
| function | `flux_vector(flux, target, *, measure = None, location = None) -> OperatorForm` | Create a prescribed scalar boundary-flux vector. |
| function | `heat_capacity_operator(temperature, capacity, *, measure = ufl.dx) -> OperatorForm` | Create a heat-capacity operator ``C`` for transient heat problems. |
| function | `heat_capacity_vector(previous_temperature, temperature, capacity, *, measure = ufl.dx) -> OperatorForm` | Create the known heat-capacity vector ``C * T_previous``. |
| function | `heat_conduction_operator(temperature, conductivity, *, measure = ufl.dx) -> OperatorForm` | Create a heat-conduction operator ``K`` for ``-div(k grad(T))``. |
| function | `heat_source_vector(source, temperature, *, measure = ufl.dx) -> OperatorForm` | Create a heat-source vector ``Q`` for a temperature unknown. |
| function | `inertial_force_vector(acceleration, target, density = 1.0, *, measure = ufl.dx) -> OperatorForm` | Create the inertial virtual-work vector ``F_inertia = M a``. |
| function | `load_vector(target, loads = None, *, load = None, study = None) -> OperatorForm` | Create a total external-load vector ``F`` for a target unknown. |
| function | `lumped_mass(V, density = 1.0, *, measure = ufl.dx)` | Assemble a lumped mass vector for explicit dynamics. |
| function | `lumped_operator(V, coefficient = 1.0, *, measure = ufl.dx)` | Assemble a generic lumped diagonal operator. |
| function | `mass_action_vector(field, target, coefficient = 1.0, *, measure = ufl.dx) -> OperatorForm` | Create a vector from a mass-like operator acting on a known field. |
| function | `mass_operator(trial_function, test_function = None, density = 1.0, *, measure = ufl.dx) -> OperatorForm` | Create a consistent mass operator ``M``. |
| function | `linearize(residual, unknown, direction = None, *, name: str = 'K_t') -> OperatorForm` | Differentiate a residual to obtain its consistent tangent operator. |
| function | `residual_operator(expression, *, name: str = 'R', family: str = 'nonlinear', metadata: dict[str, object] \| None = None) -> OperatorForm` | Wrap a nonlinear weak residual ``R(u; v)`` as a public operator. |
| function | `rayleigh_damping(mass, stiffness, *, mass_coefficient = 0.0, stiffness_coefficient = 0.0) -> OperatorForm` | Create proportional damping ``C = alpha M + beta K``. |
| function | `robin_operator(target, coefficient, *, measure = None, location = None) -> OperatorForm` | Create the boundary matrix ``K_R = integral(h trial test)``. |
| function | `robin_source_vector(target, coefficient, reference_value, *, measure = None, location = None) -> OperatorForm` | Create the Robin environment vector ``F_R = integral(h x_ref test)``. |
| function | `scale(operator, factor, *, name: str \| None = None, kind: str \| None = None) -> OperatorForm` | Scale an operator or vector form while preserving its engineering role. |
| function | `source_vector(source, target, *, measure = ufl.dx) -> OperatorForm` | Create a scalar or vector source/load vector for a target unknown. |
| function | `quadratic_form(operator, field) -> float` | Return the algebraic scalar ``field^T operator field``. |
| function | `xtmx(field, operator) -> float` | Cast3M-style alias for ``field^T operator field``. |
| function | `xtmy(left, operator, right) -> float` | Cast3M-style alias for ``left^T operator right``. |
| function | `director_shell(model, *, thickness, hourglass, layers = 7, shear_factor = 5.0 / 6, contact_damping = 0.0, penetration_limit = None, contact_thickness_limit = None, membrane_stabilization = 'uniform')` | Select the explicit one-point director Q4, not the tied-shear MITC4. |
| function | `stiffness(field, properties = None, *, law = None, study = None, temperature = None, measure = ufl.dx) -> OperatorForm` | Create the primary stiffness-like operator ``K`` for an unknown field. |
| class | `CellGradientEnergyOperator` | Quadratic energy and exact first/second actions for a cell field. |
| function | `cell_gradient_energy(gradient: CellGradientOperator, *, cell_weights, stiffness = 1.0) -> CellGradientEnergyOperator` | Create one quadratic matrix-free energy from a cached gradient. |
| class | `CellAverageGradientOperator` | Map a FEM field to DG0 cell-average gradients and apply its transpose. |
| class | `ConvectedCellFiberIncrement` | Directional derivative of convected cell-fibre kinematics. |
| class | `ConvectedCellFiberKinematics` | Current cell tangents, stretch, and unit direction for one fibre family. |
| class | `ConvectedCellFiberOperator` | Displacement-derived surface tangents and one convected fibre family. |
| function | `cell_average_gradient(source_space) -> CellAverageGradientOperator` | Assemble a reusable FEM-to-DG0 cell-average gradient transfer. |
| function | `convected_cell_fiber(transfer: CellAverageGradientOperator, *, reference_tangents, reference_tangent_coordinates) -> ConvectedCellFiberOperator` | Create a displacement-derived cell-fibre kinematic transfer. |
| class | `DisplacementFiberBendingOperator` | Exact energy, residual, and tangent for one convected fibre family. |
| function | `displacement_fiber_bending(kinematics: ConvectedCellFiberOperator, gradient: CellGradientOperator, *, cell_weights, in_plane_stiffness = 0.0, normal_stiffness = 0.0, reference_in_plane_curvature = 0.0, reference_normal_curvature = 0.0) -> DisplacementFiberBendingOperator` | Compose one displacement-derived neighbour-bending contribution. |
| class | `FiberDirectionBendingIncrement` | Directional derivative of a complete bending response. |
| class | `FiberDirectionBendingOperator` | Exact first variation of a two-channel fibre-curvature energy. |
| class | `FiberDirectionBendingResponse` | Curvature energy and exact direction/surface-tangent duals. |
| function | `fiber_direction_bending(gradient: CellGradientOperator, *, current_tangents, cell_weights, in_plane_stiffness = 0.0, normal_stiffness = 0.0, reference_in_plane_curvature = 0.0, reference_normal_curvature = 0.0) -> FiberDirectionBendingOperator` | Create an independent-direction fibre-bending energy operator. |
| function | `elastic_stiffness(displacement, properties, *, study = None, temperature = None, measure = ufl.dx, mean_dilatation: bool \| str = False) -> OperatorForm` | Elastic stiffness, optionally with cell-mean volumetric strain. |
| function | `mixed_elastic_stiffness(pair, material, *, study) -> OperatorForm` | Static isotropic displacement/pressure elasticity on straight triangles. |
| function | `internal_force_vector(displacement, test_function = None, properties = None, *, study = None, measure = ufl.dx) -> OperatorForm` | Create an elastic internal-force vector contribution. |
| function | `stress_work_vector(test, stress, *, measure = ufl.dx, name = 'F_stress')` | Integrate a prescribed symmetric Cartesian stress against virtual strain. |
| function | `stiffness_operator(displacement, test_function = None, properties = None, *, study = None, temperature = None, measure = ufl.dx) -> OperatorForm` | Create an elastic stiffness/internal virtual-work operator ``K``. |
| function | `thermal_expansion_vector(target, temperature, properties, *, study = None, measure = ufl.dx, name: str = 'F_thermal') -> OperatorForm` | Equivalent nodal load produced by isotropic thermal expansion. |
| function | `eigenstrain_vector(target, source, properties, *, study = None, measure = ufl.dx, name: str = 'F_eigenstrain') -> OperatorForm` | Equivalent nodal load produced by one explicit eigenstrain source. |
| function | `convective_momentum_operator(advecting_velocity, transported_velocity, test_velocity, *, measure = ufl.dx, name: str = 'N_convection') -> OperatorForm` | Return ``((w . grad) u, v)`` for vector momentum transport. |
| function | `incompressibility_operator(velocity, test_pressure, *, measure = ufl.dx, name: str = 'D_incompressibility') -> OperatorForm` | Return the symmetric saddle-point term ``-(q, div(u))``. |
| function | `pressure_coupling_operator(pressure, test_velocity, *, measure = ufl.dx, name: str = 'G_pressure') -> OperatorForm` | Return the pressure contribution ``-(p, div(v))``. |
| function | `viscous_flow_operator(velocity, test_velocity, viscosity, *, measure = ufl.dx, name: str = 'K_viscous') -> OperatorForm` | Return ``nu (grad(u), grad(v))`` for incompressible momentum. |
| function | `auxiliary_laplacian_boundary(boundary_expression)` | Return ``-Delta(g)`` for the auxiliary field ``w=-Delta(u)``. |
| function | `split_laplacian_operator(trial, test, *, measure = ufl.dx, name: str = 'K_split_laplacian') -> OperatorForm` | Return one second-order block of a mixed biharmonic split. |
| class | `DirectHarmonicSystem` | One linear steady-state harmonic system. |
| function | `direct_harmonic_system(K, F, *, M = None, C = None, K_loss = None, name: str = 'direct_harmonic_system') -> DirectHarmonicSystem` | Create an inspectable direct harmonic ``K/M/C/F`` system. |
| function | `mesh_executable_identity(domain) -> dict[str, object]` | Hash connectivity, physical geometry and coordinate basis by science. |
| function | `meshtags_executable_identity(domain, tags) -> dict[str, object]` | Bind one ``MeshTags`` field to its executable mesh and membership. |
| class | `FirstOrderSystem` | First-order transient system, ``C x_dot + K x = F``. |
| class | `LinearSystem` | Engineering-level static system, usually ``K x = F``. |
| class | `SecondOrderSystem` | Engineering-level second-order system, ``M a + C v + K u = F``. |
| function | `first_order_system(C, K, F = None, *, name: str = 'Cxdot_plus_Kx_eq_F')` | Create ``C x_dot + K x = F`` for heat/diffusion-like evolution. |
| function | `linear_system(K, F = None, *, name: str = 'Kx_eq_F') -> LinearSystem` | Create a static linear system in engineering notation, ``K x = F``. |
| function | `second_order_system(M, K, C = None, F = None, *, name: str = 'Ma_plus_Cv_plus_Ku_eq_F')` | Create ``M a + C v + K u = F`` with optional damping and force. |
| function | `advection_operator(trial, test, velocity, *, measure = ufl.dx, name: str = 'A_advection') -> OperatorForm` | Return the Galerkin advection operator ``(v . grad(u), w)``. |
| function | `as_velocity(velocity)` | Normalize a public velocity sequence without hiding UFL expressions. |
| function | `burgers_convection_operator(advecting_scalar, transported_scalar, test, *, direction = None, measure = ufl.dx, name: str = 'N_burgers') -> OperatorForm` | Return scalar Burgers transport ``u_adv (d . grad(u))``. |
| function | `intrinsic_time_scale(domain, velocity, *, diffusivity = None, degree: int = 1, directional: bool = False, time_step: float \| None = None)` | Return a cellwise SUPG scale. |
| function | `reaction_expression(value, law: str \| Mapping[str, object], **parameters)` | Lower a named scalar reaction law to a UFL expression. |
| function | `streamline_upwind_operator(strong_residual, test, velocity, *, tau = None, domain = None, measure = ufl.dx, name: str = 'A_supg') -> OperatorForm` | Return a SUPG contribution ``tau R(u) (v . grad(w))``. |
| function | `transient_transport_forms(trial, test, previous, source, previous_source, velocity, diffusivity, *, dt: float, theta: float = 0.5, tau = None, measure = ufl.dx)` | Return ``(a, L)`` for a constant-coefficient transport theta step. |
| function | `thermoelastic_heat_source(test, displacement_increment, *, coupling_coefficient, reference_temperature, dt, measure = ufl.dx)` | Return RHS ``-beta*T0*div(delta_u)/dt`` (not plastic dissipation). |
| class | `ThermalShell(temperature, *, thickness, conductivity, frame)` | Flat shell on a 3D midsurface with quadratic through-thickness temperature. |
| function | `heat_power(step)` | Net heat entering a solved steady problem, opposite its strong reactions. |
| function | `nodal_heat_source(domain, *, direction, stations, values, degree = 1)` | Interpolate a continuous P1/P2 axial profile onto scalar temperature nodes. |
| function | `orthotropic_conduction(temperature, *, conductivity, frame, measure = ufl.dx)` | Scalar temperature with a fixed two- or three-dimensional material basis. |
| class | `Biot(state, *, study, young, poisson, biot_modulus, coefficient = 1.0, initial_mean_stress = 0.0, initial_pressure = 0.0, plasticity = None, thermal_expansion = 0.0, fluid_content_expansion = 0.0)` | Quasistatic, isotropic solid with a continuous pore-pressure field. |

## `agentfem.procedures`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `SolutionProcedure` | Inspectable, backend-neutral description of a solution algorithm. |
| function | `linear_static() -> SolutionProcedure` | Public AgentFEM object. |
| function | `linear_buckling() -> SolutionProcedure` | Generalized pencil with potentially indefinite geometric stiffness. |
| function | `modal() -> SolutionProcedure` | Undamped linear modes from ``K phi = lambda M phi``. |
| function | `arc_length() -> SolutionProcedure` | Spherical continuation with load factor as an additional unknown. |
| function | `nonlinear_static(*, stateful: bool = False) -> SolutionProcedure` | Public AgentFEM object. |
| function | `implicit_euler(*, nonlinear: bool = False, stateful: bool = True) -> SolutionProcedure` | Public AgentFEM object. |
| function | `staggered_implicit_euler() -> SolutionProcedure` | Backward Euler advanced through converged participant iterations. |
| function | `quasistatic_viscoelasticity() -> SolutionProcedure` | Exact generalized-Maxwell update with incremental equilibrium. |
| function | `direct_harmonic() -> SolutionProcedure` | Direct real-block solve of a complex steady-state harmonic system. |
| function | `direct_harmonic_sweep() -> SolutionProcedure` | Ordered independent solves over one canonical frequency axis. |
| function | `implicit_creep() -> SolutionProcedure` | Quasi-static backward-Euler creep with global Newton equilibrium. |
| function | `viscoelastic_history() -> SolutionProcedure` | Exact increment-wise generalized-Maxwell material history. |
| function | `material_history() -> SolutionProcedure` | Increment-wise material-point response without a global FEM solve. |
| function | `newmark() -> SolutionProcedure` | Public AgentFEM object. |
| function | `generalized_alpha() -> SolutionProcedure` | Public AgentFEM object. |
| function | `central_difference() -> SolutionProcedure` | Public AgentFEM object. |
| function | `cyclic_fatigue() -> SolutionProcedure` | Quasi-static peak/valley equilibrium with independent cycle blocks. |
| function | `for_step(*, analysis: str, method: str \| None = None, stateful: bool = False)` | Resolve a procedure without coupling ``Study`` to one solver route. |
| function | `resolve(*, analysis: str, requested: SolutionProcedure \| str \| None = None, preferred: str \| None = None, stateful: bool = False) -> SolutionProcedure` | Resolve and validate the numerical procedure for one analysis request. |
| class | `NonlinearStaticPlan` | Reuse a nonlinear static configuration across existing model stages. |

## `agentfem.responses`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `ResponseReport` | A finite-difference Jacobian and the cases that support it. |
| class | `FiniteDifferenceResponse` | A method-neutral response contract with a finite-difference provider. |
| function | `finite_difference(**kwargs) -> FiniteDifferenceResponse` | Create a campaign-backed finite-difference response experiment. |

## `agentfem.solvers`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `LinearStart` | Explicitly request a residual-checked static solve. |
| class | `LinearSolverOptions` | PETSc KSP options for a linear solve. |
| function | `direct_solver(*, package: str \| None = None) -> LinearSolverOptions` | Create a direct linear-solver policy without PETSc option names. |
| class | `NonlinearSolverOptions` | PETSc SNES/KSP policy for nonlinear finite-element solves. |
| class | `NewtonSolverOptions` | Common Newton policy with explicit backend-specific search boundaries. |
| function | `newton(*, relative_tolerance: float = 1e-08, absolute_tolerance: float = 1e-09, maximum_iterations: int = 30, line_search: str \| None = 'backtracking', linear_solver: LinearSolverOptions \| None = None, error_if_not_converged: bool = True) -> NewtonSolverOptions` | Create a Newton policy. Default: residual-norm backtracking. |
| class | `NonlinearSolveInfo` | Convergence evidence returned by a PETSc SNES solve. |
| class | `AffineNewtonOptions` | Newton policy for an affine-reduced nonlinear equilibrium path. |
| class | `AffineLoadIncrementInfo` | Convergence evidence for one macroscopic load increment. |
| class | `AffineLoadPathInfo` | Convergence evidence for an incrementally applied affine constraint. |
| function | `create_ksp(comm, options: LinearSolverOptions \| None = None)` | Create and configure a PETSc KSP object. |
| class | `LinearSolveInfo` | PETSc KSP convergence evidence for one linear system solve. |
| class | `PreparedLinearProblem(bilinear_form, linear_form, solution, *, bcs = None, bc_assembly: str = 'lifting', options: LinearSolverOptions \| None = None)` | A linear problem whose constant matrix and KSP are assembled once. |
| function | `prepare_linear_problem(bilinear_form, linear_form, solution, *, bcs = None, bc_assembly: str = 'lifting', options: LinearSolverOptions \| None = None) -> PreparedLinearProblem` | Prepare one constant linear operator for repeated right-hand sides. |
| class | `PreparedMPCLinearProblem(bilinear_form, linear_form, solution, constraint, *, bcs = None, options: LinearSolverOptions \| None = None, petsc_options_prefix: str = 'agentfem_mpc_linear_')` | Reusable linear solve lowered through one exact MPC provider. |
| function | `prepare_mpc_linear_problem(bilinear_form, linear_form, solution, constraint, *, bcs = None, options: LinearSolverOptions \| None = None, petsc_options_prefix: str = 'agentfem_mpc_linear_') -> PreparedMPCLinearProblem` | Prepare one exact-MPC operator for repeated right-hand sides. |
| function | `solve_mpc_linear_problem(bilinear_form, linear_form, solution, constraint, *, bcs = None, options: LinearSolverOptions \| None = None, petsc_options_prefix: str = 'agentfem_mpc_linear_', return_info: bool = False)` | Solve one linear variational problem with an exact MPC backend. |
| function | `solve_matrix_system(A, b, x, options: LinearSolverOptions \| None = None, *, ksp = None, raise_on_failure: bool \| None = None) -> LinearSolveInfo` | Solve ``A x = b`` and return explicit PETSc convergence evidence. |
| function | `solve_linear_problem(bilinear_form, linear_form, solution, *, bcs = None, bc_assembly: str = 'lifting', options: LinearSolverOptions \| None = None, return_info: bool = False)` | Assemble and solve a standard linear variational problem. |
| function | `solve_nonlinear_problem(residual_form, solution, *, bcs = None, jacobian_form = None, options: NonlinearSolverOptions \| NewtonSolverOptions \| None = None, petsc_options_prefix: str = 'agentfem_nonlinear_') -> tuple[object, NonlinearSolveInfo \| SerialNewtonInfo]` | Solve R(u; v) = 0. Only a converged solve may change the live field. |
| function | `solve_affine_nonlinear_path(residual_form, jacobian_form, solution, constraint, *, load_factors = None, incrementation = None, output_factors = (), options: AffineNewtonOptions \| NewtonSolverOptions \| None = None, on_increment = None, on_accepted_boundary = None, on_acceptance_failure = None, on_trial_start = None, equilibrium_procedure = None, acceptance_check = None, inelastic_increment_measure: str \| None = None, state_transaction = None, full_space_operators = (), stop_factor: float = 1.0, accepted_history = (), attempted_history = (), next_increment_size: float \| None = None, reporter = None, step_name: str = 'affine_nonlinear', step_number: int = 1) -> tuple[object, AffineLoadPathInfo]` | Solve a nonlinear path under ``u = T q + u_bar`` constraints. |
| function | `attach_nullspace(matrix, modes, *, rhs = None)` | Attach explicit orthonormalized null modes (e.g. constant pressure). |

## `agentfem.state`

| Kind | Public object | Purpose |
| --- | --- | --- |
| function | `field_transaction(**named_fields)` | Keep same-mesh nodal fields on success; restore all on collective failure. |
| class | `RestartableState` | State whose accepted scientific identity can cross a restart. |
| class | `ReplaceableState` | State with an atomic trial/accept/reject boundary. |
| class | `StateCapabilities` | Inspectable transaction features without guessing from class names. |
| function | `capabilities(value: object) -> StateCapabilities` | Describe the transaction boundary implemented by ``value``. |
| function | `require_restartable(value: object, *, name: str = 'state') -> RestartableState` | Return ``value`` or fail with an addressable ownership error. |
| function | `require_replaceable(value: object, *, name: str = 'state') -> ReplaceableState` | Return ``value`` or fail unless it owns atomic accept/reject semantics. |
| class | `TransientState` | Accepted/trial fields for a first-order transient unknown. |
| class | `SecondOrderDynamicsState` | Accepted/trial displacement, velocity, and acceleration fields. |
| function | `second_order_state(field_or_space, **kwargs) -> SecondOrderDynamicsState` | Create a second-order state from a field or function space. |

## `agentfem.surrogates`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `Prediction` | One named prediction with source and trust diagnostics. |
| class | `QuantityMetrics` | Error evidence for one declared output quantity. |
| class | `SurrogateValidationReport` | Independent validation metrics and optional acceptance decision. |
| function | `validate_predictions(*, model_kind: str, dataset: ScientificDataset, predictions: np.ndarray, thresholds: Mapping[str, float] \| None = None) -> SurrogateValidationReport` | Compare flattened predictions with a dataset's declared quantities. |
| class | `BoxApplicabilityDomain` | Axis-aligned envelope in normalized scientific parameter space. |
| class | `GuardedSurrogate` | Use a surrogate only inside its declared applicability domain. |
| class | `OutOfDomainError` | Raised when an unguarded surrogate is asked to extrapolate. |
| class | `PODRidgeSurrogate` | Proper-orthogonal-decomposition outputs plus ridge latent dynamics. |
| class | `RidgeSurrogate` | Multi-output ridge regression baseline. |
| class | `TrainedPODRidge` | Fitted POD-ridge field/curve surrogate. |
| class | `TrainedRidge` | Fitted ridge surrogate with named prediction and validation methods. |
| class | `AffineCoordinateMap` | Explicit affine map from observation coordinates to model coordinates. |
| class | `FieldEncoding` | How a physical field becomes a machine-learning tensor. |
| class | `NeuralOperatorSpec` | Function-to-function learning contract for an external trainer. |
| class | `ObservationGrid` | Mesh-independent Cartesian coordinates for field learning and sensing. |
| class | `PhysicsCondition` | Boundary, initial, interface, or observation condition in a loss. |
| class | `PhysicsResidual` | One explicit differentiable residual used in a physics loss. |
| class | `PINNSpec` | Physics-informed training contract for selected explicit residuals. |
| function | `regular_grid(*, bounds, shape, axis_names = None, coordinate_system: str = 'cartesian', order: str = 'C', coordinate_unit: str \| None = None) -> ObservationGrid` | Create an evenly spaced observation grid from physical bounds. |
| class | `TorchMLPSurrogate` | Configurable dense-network baseline for parameter-to-QoI learning. |
| class | `TrainedTorchMLP` | In-memory trained PyTorch adapter. |
| class | `PINNTrainingRecord` | In-memory training evidence without serializing a PyTorch pickle. |
| class | `TorchPINNAdapter` | Bind explicit residual/condition callables to a :class:`PINNSpec`. |
| class | `SurrogateTrainingRun` | A trained model together with its independent validation evidence. |
| function | `train(dataset: ScientificDataset, *, estimator = None, validation_fraction: float = 0.2, seed: int = 0, thresholds = None) -> SurrogateTrainingRun` | Split, fit, and independently validate one surrogate estimator. |

## `agentfem.assembly`

| Kind | Public object | Purpose |
| --- | --- | --- |
| function | `make_form(ufl_form)` | Compile a UFL form for assembly. |
| function | `assemble_vector(form)` | Assemble a vector and accumulate ghost contributions to owned entries. |
| function | `assemble_cell_residual(space, cell_contributions)` | Accumulate local-and-ghost cell contributions into a DG0 PETSc vector. |
| function | `assemble_matrix(form, bcs = None)` | Assemble a matrix and apply optional strong Dirichlet BC structure. |
| function | `assemble_lumped_operator(V, coefficient = 1.0, measure = ufl.dx) -> np.ndarray` | Assemble a diagonal/lumped operator vector on ``V``. |
| function | `assemble_lumped_mass(V, density = 1.0, measure = ufl.dx) -> np.ndarray` | Assemble a lumped mass vector for a scalar or vector space. |
| function | `inverse_diagonal(diagonal: np.ndarray, *, comm = None) -> np.ndarray` | Return the inverse of a finite, strictly positive diagonal. |

## `agentfem.backends`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `BackendAdapter` | Minimal interface used by operator compilation and assembly. |
| class | `BackendDescriptor` | Inspectable backend identity and capability statement. |
| class | `FEniCSxBackend` | Current production backend for AgentFEM operator forms. |
| function | `available_backends() -> tuple[str, ...]` | Return registered backend names without importing their dependencies. |
| function | `backend_descriptors() -> tuple[BackendDescriptor, ...]` | Return descriptors for all registered backends. |
| function | `default_backend_name() -> str` | Public AgentFEM object. |
| function | `get_backend(name: str \| None = None) -> BackendAdapter` | Return a lazily constructed backend adapter. |
| function | `register_backend(name: str, factory: BackendFactory, *, overwrite: bool = False) -> None` | Register a lazy backend factory. |
| function | `set_default_backend(name: str) -> None` | Select the process-local default backend by registered name. |
| class | `AdditiveTangentMatrix` | Owned shell operator paired with its assembled preconditioner matrix. |
| function | `create_additive_tangent_matrix(local_matrix: PETSc.Mat, actions: Iterable[TangentAction] = (), *, preconditioner_matrix: PETSc.Mat \| None = None, constrained_local_dofs: Iterable[int] = ()) -> AdditiveTangentMatrix` | Create ``A = A_local + sum(A_nonlocal)`` with an assembled ``P``. |
| class | `FEniCSxTangentAction` | Bind a nonlinear contribution and state to a PETSc tangent callback. |
| function | `fenicsx_tangent_action(contribution, state) -> FEniCSxTangentAction` | Create a reusable PETSc callback for one FEniCSx primary field. |

## `agentfem.benchmarks`

| Kind | Public object | Purpose |
| --- | --- | --- |
| function | `thermal_cylinder_benchmark(*, radial_cells = 16, angular_cells = 64, metric_degree = 6, field_degree = 2, output = None, comm = MPI.COMM_WORLD)` | Return analytical evidence and a standard Result from sequential Steps. |
| class | `BenchmarkSpec` | One verification obligation and its executable evidence. |
| class | `CapabilityEvidence` | Evidence supporting one declared constitutive maturity boundary. |
| class | `GoldenBenchmark` | A named collection of numerical observables from a benchmark card. |
| class | `GoldenQuantity` | One expected physical observable with explicit numerical tolerances. |
| class | `AxisymmetricRatchetingCrosscheck` | Global axisymmetric equilibrium checked against the same local path. |
| class | `CyclicPlasticityBenchmark` | Compact acceptance evidence against two published cyclic observables. |
| class | `RatchetingPathComparison` | Published-path conformance without inventing a numerical Golden. |
| class | `DigitizedRatchetingCurve` | Traceable points read from a published raster figure. |
| class | `ShoulderedRatchetingAccuracy` | Spatial and accuracy-driven path-integration certificate. |
| class | `ShoulderedRatchetingAssessment` | Structure-level comparison without overstating plotted evidence. |
| class | `ShoulderedRatchetingConvergence` | Independent spatial and path-integration convergence certificate. |
| class | `ShoulderedRatchetingFullReference` | One fine-path run covering every point on the public 100-cycle curve. |
| function | `abaqus_316_steel_ratcheting_path_comparison(*, cycle_count: int = 50, refinement: int = 2, residual_tolerance: float = 1e-07)` | Exercise the published 316-steel asymmetric stress path. |
| function | `axisymmetric_chaboche_ratcheting_crosscheck(*, cycle_count: int = 3, refinement: int = 2, radial_cells: int = 1, axial_cells: int = 2, relative_tolerance: float = 0.002, residual_tolerance: float = 1e-07)` | Cross-check a global axisymmetric tube against one material point. |
| function | `simulia_316_experimental_ratcheting_curve() -> DigitizedRatchetingCurve` | Return auditable experimental points digitized from public Figure 4. |
| function | `certify_simulia_316_shouldered_ratcheting_accuracy(*, cycle_count: int = 5, mesh_sizes: tuple[float, ...] = (3.5, 2.5), maximum_inelastic_increments: tuple[float, ...] = (0.004, 0.002, 0.001), relative_tolerance: float = 0.01, progress: bool = False)` | Certify mesh and adaptive constitutive-path accuracy independently. |
| function | `certify_simulia_316_shouldered_ratcheting_convergence(*, cycle_count: int = 5, mesh_sizes: tuple[float, ...] = (3.5, 2.5), refinements: tuple[int, ...] = (8, 16, 32), relative_tolerance: float = 0.01, progress: bool = False)` | Certify spatial and material-path refinement independently. |
| function | `certify_simulia_316_shouldered_ratcheting_full_reference(*, cycle_count: int = 100, mesh_size: float = 2.5, maximum_inelastic_increment: float = 0.001, progress: bool = False)` | Run the fine-path case over the complete published cycle range. |
| function | `simulia_316_shouldered_ratcheting_benchmark(*, cycle_count: int = 5, refinement: int = 4, mesh_size: float = 3.5, backstress_count: int = 2, allowed_absolute_curve_error: float = 0.00125, residual_tolerance: float = 1e-07, maximum_inelastic_increment: float \| None = None, source_input: str \| Path \| None = None, progress: bool = False)` | Run the public shouldered-specimen ratcheting comparison. |
| function | `simulia_316_shouldered_specimen_mesh(*, mesh_size: float = 1.25, comm = None)` | Mesh the published meridian without redistributing a vendor input deck. |
| function | `verify_simulia_ratcheting_input(path: str \| Path) -> bool` | Verify the exact public two-backstress Abaqus input deck by SHA-256. |
| class | `DCBCohesivePropagationCertificate` | Three-level DCB propagation, energy and process-zone certificate. |
| class | `DCBCohesivePropagationCurve` | Accepted DCB cohesive evolution and its work--energy evidence. |
| class | `DCBCohesivePropagationPoint` | One accepted displacement-controlled DCB propagation increment. |
| class | `DCBCohesivePropagationStudy` | Three-or-more-level assembled DCB cohesive propagation study. |
| class | `DCBComplianceConvergenceCertificate` | Spatial-convergence evidence for a precracked, elastic DCB model. |
| class | `DCBFiniteElementCurve` | Structure-level DCB compliance and energy-release evidence. |
| class | `DCBFiniteElementConvergenceStudy` | Three-or-more-level assembled DCB compliance study. |
| class | `DCBFiniteElementPoint` | One load--opening solution for a discretized DCB specimen. |
| class | `ENFCohesivePropagationCertificate` | Three-level ENF propagation, energy and Mode-II certificate. |
| class | `ENFCohesivePropagationCurve` | Accepted ENF cohesive evolution and its work--energy evidence. |
| class | `ENFCohesivePropagationPoint` | One accepted displacement-controlled ENF propagation increment. |
| class | `ENFCohesivePropagationStudy` | Three-or-more-level assembled ENF cohesive propagation study. |
| class | `ENFComplianceConvergenceCertificate` | Three-level ENF compliance evidence against a declared beam oracle. |
| class | `ENFFiniteElementConvergenceStudy` | Three-or-more-level assembled ENF compliance study. |
| class | `ENFFiniteElementCurve` | Assembled ENF compliance and pure Mode-II energy-release evidence. |
| class | `ENFFiniteElementPoint` | One displacement-controlled solution of an ENF specimen. |
| class | `DelaminationBenchmarkAssessment` | Acceptance evidence for one structural cohesive benchmark. |
| class | `DelaminationBenchmarkSpec` | Geometry and evidence contract for DCB, ENF or MMB verification. |
| class | `DelaminationConvergenceCertificate` | Three-level spatial convergence and structural-reference evidence. |
| class | `DelaminationEnergyReleaseCurve` | Compliance-derived structural GI/GII evidence versus crack length. |
| class | `MixedModeBendingComparison` | Curve-level errors under explicitly declared scientific tolerances. |
| class | `MixedModeBendingCurve` | One traceable load/displacement/mode-mix curve versus crack length. |
| class | `MMBComplianceCertificate` | Assembled MMB compliance comparison with a Reeder--Crews oracle. |
| class | `MMBCohesivePropagationCertificate` | Fail-closed certificate for one assembled mixed-mode propagation path. |
| class | `MMBCohesivePropagationCurve` | Accepted mixed-mode cohesive path and work--energy evidence. |
| class | `MMBCohesivePropagationPoint` | One accepted rigid-lever MMB cohesive increment. |
| class | `MMBFiniteElementCurve` | Rigid-lever MMB compliance and energy-release evidence. |
| class | `MMBFiniteElementPoint` | One rigid-lever controlled solution of a discretized MMB specimen. |
| class | `MMBModePartitionCertificate` | Independent VCCT comparison with the Reeder--Crews beam partition. |
| function | `benchmark(identifier: str) -> BenchmarkSpec` | Return one benchmark by stable identifier. |
| function | `abaqus_ofhc_copper_cyclic_benchmark(*, substeps_per_half_cycle: int = 10, points_per_cycle: int = 20, relative_tolerance: float = 0.01, saturation_tolerance: float = 0.01)` | Run the published symmetric and nonproportional OFHC copper tests. |
| function | `audit_capability_evidence() -> tuple[CapabilityEvidence, ...]` | Return a stable, machine-readable audit for the whole catalog. |
| function | `capability_evidence(capability: ConstitutiveCapability, *, benchmarks: tuple[BenchmarkSpec, ...] \| None = None) -> CapabilityEvidence` | Audit one catalog capability against the benchmark registry. |
| function | `golden_benchmark(identifier: str) -> GoldenBenchmark` | Load a numerical contract by stable benchmark-card identifier. |
| class | `WaveArrivalBenchmark` | Measured and acoustic-tensor wave speed in reference coordinates. |
| class | `CohesiveEnergyBenchmark` | Energy closure for one uniformly separating cohesive interface. |
| class | `ClassicalCrackBenchmark` | Fixed-path Mode-I crack propagation evidence for the V3 guardrail. |
| class | `ThinThreeDimensionalCrossCheck` | Plane-stress condensation versus an affine thin-3D FEM patch. |
| class | `WeakInterfaceTransitionBenchmark` | One prestressed thin-sheet case in the JMPS V4 mechanism ladder. |
| class | `WeakInterfaceTransitionSuite` | Auditable crack-like to supershear to spall-like V4 mechanism gate. |
| class | `WeakInterfaceConvergenceStudy` | Two-dimensional mesh and time-step evidence for one V4 mechanism. |
| class | `InelasticStructuralBenchmark` | Compact, rank-independent evidence from one structural benchmark. |
| class | `Elasticity3DBenchmark` | Rank-independent evidence from a public 3D elasticity benchmark. |
| class | `ForcedVibrationBenchmark` | Rank-independent evidence for one public forced-vibration problem. |
| class | `ForcedVibrationConvergenceCertificate` | Spatial-refinement stability evidence for a harmonic benchmark. |
| class | `CenterCrackLEFMBenchmark` | One solved center-crack model and its independently extracted evidence. |
| class | `FiniteSlidingContactAssessment` | Force, friction, search, and energy evidence for one sliding state. |
| class | `FiniteSlidingContactReference` | Public two-stage contact protocol and its declared invariants. |
| class | `FiniteSlidingSolidBridge` | Accepted evidence from the public protocol on a 3D solid bridge. |
| class | `FiniteSlidingSolidRefinement` | Separated time- and space-refinement evidence for the solid bridge. |
| function | `center_crack_lefm_mesh(*, half_crack_length: float = 1.0, half_width: float = 8.0, half_height: float = 8.0, comm = MPI.COMM_SELF)` | Build the serial, conforming split mesh used by the LEFM benchmark. |
| function | `center_crack_mode_i_benchmark(*, young_modulus: float = 1000.0, poisson_ratio: float = 0.25, half_crack_length: float = 1.0, half_width: float = 8.0, half_height: float = 8.0, remote_strain: float = 0.001, relative_tolerance: float = 0.05) -> CenterCrackLEFMBenchmark` | Solve and verify a finite-plate Mode-I crack with the public workflow. |
| function | `abaqus_explicit_finite_sliding_reference() -> FiniteSlidingContactReference` | Return the public Abaqus/Explicit B31 finite-sliding protocol. |
| function | `assess_finite_sliding_contact(*, contact_force_on_structure, contact_force_on_surface, admissible_normal, young: float, poisson: float, density: float, applied_normal_load: float, friction_coefficient: float, sliding_displacement: float, active_point_count: int, sliding_point_count: int, invalid_point_count: int, friction_dissipation: float, facet_crossing_count: int = 0, require_facet_crossing: bool = False, force_tolerance: float = 1e-08, reference: FiniteSlidingContactReference \| None = None) -> FiniteSlidingContactAssessment` | Assess external-protocol invariants from accepted contact evidence. |
| function | `finite_sliding_solid_protocol_bridge(*, cells = (1, 1, 1), preload_steps: int = 400, sliding_steps: int = 750, preload_ramp_steps: int = 50, penalty_factor: float = 20.0, mass_damping: float = 20000.0, preload_stability_scale: float = 1.0, sliding_stability_scale: float = 0.8, preload_dt: float \| None = None, sliding_dt: float \| None = None, comm = None) -> FiniteSlidingSolidBridge` | Run a real two-stage solid-contact bridge to the public protocol. |
| function | `finite_sliding_solid_protocol_refinement(*, coarse_cells = (1, 1, 1), refined_cells = (2, 2, 1), comm = None) -> FiniteSlidingSolidRefinement` | Run a separated two-axis refinement check at fixed stage durations. |
| function | `creep_thick_cylinder_benchmark(*, comm = MPI.COMM_WORLD, radial_cells: int = 4, angular_cells: int = 8, axial_cells: int = 1, increments: int = 300, duration: float = 1000.0, creep_strain_error_tolerance: float = 0.0005, progress: object = False, formulation: str = 'axisymmetric', observation_times = (), displacement_degree: int = 2, quadrature_degree: int \| None = 2, minimum_increment_hours: float = 0.0005) -> InelasticStructuralBenchmark` | Run the NAFEMS R0027 Test 7 secondary-creep benchmark. |
| function | `certify_nafems_r0016_test5h_spatial_convergence(levels, *, refinement_relative_tolerances = None, residual_tolerance: float = 1e-08, energy_tolerance: float = 1e-08) -> ForcedVibrationConvergenceCertificate` | Certify a declared three-or-more-level Test 5H refinement sequence. |
| function | `classical_cohesive_crack(*, cells: int = 60, length: float = 3.0, precrack_length: float = 0.5, opening: float = 0.08, loading_time: float = 0.15, hold_time: float = 0.15, time_step_scale: float = 0.8, damping: float = 0.0) -> ClassicalCrackBenchmark` | Propagate a precracked cohesive strip below the classical limit. |
| function | `assess_delamination_benchmark(spec, predicted, reference, *, energy_release_relative_tolerance, minimum_process_zone_elements, required_process_zone_elements = 3.0, artificial_dissipation = 0.0, internal_energy = 1.0) -> DelaminationBenchmarkAssessment` | Apply curve, cohesive-zone resolution and dissipation guardrails. |
| function | `beam_theory_energy_release_curve(spec, *, crack_length, load)` | Return a DCB/ENF analytical oracle through the same public contract. |
| function | `cohesive_energy_balance(*, dt: float = 0.001, loading_time: float = 0.2, opening: float = 0.08) -> CohesiveEnergyBenchmark` | Open one split interface through a smooth prescribed-motion history. |
| function | `compare_mixed_mode_bending_curves(reference: MixedModeBendingCurve, predicted: MixedModeBendingCurve, *, load_relative_tolerance: float, displacement_relative_tolerance: float, mode_i_fraction_absolute_tolerance: float) -> MixedModeBendingComparison` | Compare a computed curve on the reference crack-length coordinates. |
| function | `compliance_energy_release_curve(spec: DelaminationBenchmarkSpec, *, crack_length, load, displacement = None, compliance = None, mode_i_fraction = None, source: str \| None = None) -> DelaminationEnergyReleaseCurve` | Recover structural energy release by the compliance derivative. |
| function | `certify_delamination_convergence(spec, curves, reference, *, element_sizes, process_zone_elements, artificial_dissipation_fractions, reference_relative_tolerance, refinement_relative_tolerance, mode_partition_absolute_tolerance = 0.02, required_process_zone_elements = 3.0, allowed_artificial_dissipation_fraction = 0.05) -> DelaminationConvergenceCertificate` | Certify a DCB/ENF/MMB curve using three or more structural levels. |
| function | `certify_dcb_cohesive_propagation(spec: DelaminationBenchmarkSpec, curves, *, refinement_relative_tolerance: float = 0.1, energy_relative_tolerance: float = 0.03, required_process_zone_elements: float = 3.0) -> DCBCohesivePropagationCertificate` | Certify refined DCB propagation without conflating local-law tests. |
| function | `certify_dcb_compliance_convergence(spec: DelaminationBenchmarkSpec, curves, *, reference_relative_tolerance: float, refinement_relative_tolerance: float, residual_tolerance: float = 1e-08) -> DCBComplianceConvergenceCertificate` | Certify assembled DCB compliance against a declared beam oracle. |
| function | `certify_enf_cohesive_propagation(spec: DelaminationBenchmarkSpec, curves, *, refinement_relative_tolerance: float = 0.1, energy_relative_tolerance: float = 0.03, required_process_zone_elements: float = 3.0, required_mode_ii_fraction: float = 0.9) -> ENFCohesivePropagationCertificate` | Certify refined ENF propagation without accepting damage images alone. |
| function | `certify_enf_compliance_convergence(spec: DelaminationBenchmarkSpec, curves, *, reference_relative_tolerance: float, refinement_relative_tolerance: float, residual_tolerance: float = 1e-08) -> ENFComplianceConvergenceCertificate` | Compare refined assembled ENF compliance with simple-beam theory. |
| function | `dcb_beam_compliance(spec, crack_length)` | Euler--Bernoulli DCB compliance for two arms of thickness ``h``. |
| function | `dcb_cohesive_propagation_convergence(spec: DelaminationBenchmarkSpec, *, precrack_length: float, specimen_length: float, opening, strength: float, fracture_energy: float, initial_stiffness: float, mesh_levels, poisson: float = 0.3, assumption: str = 'plane_stress', solver_options = None, minimum_opening_increment: float \| None = None, maximum_cutbacks: int = 12, refinement_relative_tolerance: float = 0.1, energy_relative_tolerance: float = 0.03, required_process_zone_elements: float = 3.0) -> DCBCohesivePropagationStudy` | Execute and certify three or more DCB cohesive propagation levels. |
| function | `dcb_cohesive_propagation_curve(spec: DelaminationBenchmarkSpec, *, precrack_length: float, specimen_length: float, opening, strength: float, fracture_energy: float, initial_stiffness: float, elements_along: int, elements_per_arm: int, poisson: float = 0.3, assumption: str = 'plane_stress', solver_options = None, minimum_opening_increment: float \| None = None, maximum_cutbacks: int = 12) -> DCBCohesivePropagationCurve` | Run a displacement-controlled, irreversible Mode-I DCB path. |
| function | `dcb_finite_element_convergence(spec: DelaminationBenchmarkSpec, *, crack_length, load: float, specimen_length: float, mesh_levels, poisson: float = 0.3, assumption: str = 'plane_stress', interface_stiffness: float \| None = None, solver_options = None, reference_relative_tolerance: float = 0.1, refinement_relative_tolerance: float = 0.05, residual_tolerance: float = 1e-08) -> DCBFiniteElementConvergenceStudy` | Run and certify three or more assembled DCB mesh levels. |
| function | `dcb_finite_element_curve(spec: DelaminationBenchmarkSpec, *, crack_length, load: float, specimen_length: float, elements_along: int, elements_per_arm: int, poisson: float = 0.3, assumption: str = 'plane_stress', interface_stiffness: float \| None = None, solver_options = None) -> DCBFiniteElementCurve` | Solve a linear-elastic DCB family with one fixed-path interface. |
| function | `delamination_benchmark_spec(kind, **geometry) -> DelaminationBenchmarkSpec` | Create a DCB, ENF or MMB numerical-verification specification. |
| function | `enf_beam_compliance(spec, crack_length)` | Classical simple-beam ENF compliance with support half-span ``L``. |
| function | `mmb_beam_energy_release_curve(spec: DelaminationBenchmarkSpec, *, crack_length, load, lever_length: float) -> DelaminationEnergyReleaseCurve` | Return the classical Reeder--Crews MMB simple-beam oracle. |
| function | `nasa_cr_2012_mmb_80_reference() -> MixedModeBendingCurve` | Load the vector-extracted NASA 80%-Mode-II MMB reference curve. |
| function | `certify_mmb_compliance(curve: MMBFiniteElementCurve, *, compliance_relative_tolerance: float, control_residual_tolerance: float = 1e-10, newton_residual_tolerance: float = 1e-08) -> MMBComplianceCertificate` | Compare one assembled fixture curve with its declared beam oracle. |
| function | `certify_mmb_cohesive_propagation(curve: MMBCohesivePropagationCurve, *, energy_relative_tolerance: float = 0.03, required_process_zone_elements: float = 3.0, control_residual_tolerance: float = 1e-10, newton_residual_tolerance: float = 1e-07) -> MMBCohesivePropagationCertificate` | Certify mechanism evidence without calling it external validation. |
| function | `certify_mmb_mode_partition(curve: MMBFiniteElementCurve, *, energy_closure_relative_tolerance: float = 0.08, mode_i_fraction_absolute_tolerance: float = 0.08) -> MMBModePartitionCertificate` | Compare independently recovered VCCT channels with beam theory. |
| function | `mmb_cohesive_propagation_curve(spec: DelaminationBenchmarkSpec, *, precrack_length: float, displacement, lever_length: float, normal_strength: float, shear_strength: float, normal_fracture_energy: float, shear_fracture_energy: float, normal_stiffness: float, tangential_stiffness: float, elements_along: int, elements_per_arm: int, poisson: float = 0.3, assumption: str = 'plane_stress', bulk_material = None, interaction: str = 'bk', interaction_exponent: float = 1.45, solver_options = None, minimum_displacement_increment: float \| None = None, maximum_cutbacks: int = 12) -> MMBCohesivePropagationCurve` | Run an irreversible MMB path with exact work-conjugate control. |
| function | `mmb_finite_element_curve(spec: DelaminationBenchmarkSpec, *, crack_length, control_displacement: float, lever_length: float, elements_along: int, elements_per_arm: int, poisson: float = 0.3, assumption: str = 'plane_stress', interface_stiffness: float \| None = None, bulk_material = None, solver_options = None) -> MMBFiniteElementCurve` | Solve elastic precracked MMB points with an exact rigid-lever control. |
| function | `enf_cohesive_propagation_convergence(spec: DelaminationBenchmarkSpec, *, precrack_length: float, displacement, normal_strength: float, shear_strength: float, normal_fracture_energy: float, shear_fracture_energy: float, normal_stiffness: float, tangential_stiffness: float, mesh_levels, poisson: float = 0.3, assumption: str = 'plane_stress', interaction: str = 'bk', interaction_exponent: float = 1.45, solver_options = None, minimum_displacement_increment: float \| None = None, maximum_cutbacks: int = 12, refinement_relative_tolerance: float = 0.1, energy_relative_tolerance: float = 0.03, required_process_zone_elements: float = 3.0, required_mode_ii_fraction: float = 0.9) -> ENFCohesivePropagationStudy` | Execute and certify three or more ENF cohesive propagation levels. |
| function | `enf_cohesive_propagation_curve(spec: DelaminationBenchmarkSpec, *, precrack_length: float, displacement, normal_strength: float, shear_strength: float, normal_fracture_energy: float, shear_fracture_energy: float, normal_stiffness: float, tangential_stiffness: float, elements_along: int, elements_per_arm: int, poisson: float = 0.3, assumption: str = 'plane_stress', interaction: str = 'bk', interaction_exponent: float = 1.45, solver_options = None, minimum_displacement_increment: float \| None = None, maximum_cutbacks: int = 12) -> ENFCohesivePropagationCurve` | Run an irreversible ENF path with explicit Mode-II evidence. |
| function | `enf_finite_element_convergence(spec: DelaminationBenchmarkSpec, *, crack_length, control_displacement: float, mesh_levels, poisson: float = 0.3, assumption: str = 'plane_stress', interface_stiffness: float \| None = None, solver_options = None, reference_relative_tolerance: float = 0.1, refinement_relative_tolerance: float = 0.05, residual_tolerance: float = 1e-08) -> ENFFiniteElementConvergenceStudy` | Run and certify three or more assembled ENF mesh levels. |
| function | `enf_finite_element_curve(spec: DelaminationBenchmarkSpec, *, crack_length, control_displacement: float, elements_along: int, elements_per_arm: int, poisson: float = 0.3, assumption: str = 'plane_stress', interface_stiffness: float \| None = None, solver_options = None) -> ENFFiniteElementCurve` | Solve a precracked ENF family under three-point bending. |
| function | `finite_strain_wave_arrival(*, prestrain: float = 0.0, cells: int = 80, courant: float = 0.3, length: float = 2.0, source_position: float = 0.25, receiver_positions = (0.75, 1.25), pulse_width: float = 0.1) -> WaveArrivalBenchmark` | Measure a small longitudinal pulse about a held homogeneous stretch. |
| function | `jmps_weak_interface_transition_v4(*, cells: int = 30, total_time: float = 0.1, history_every: int = 5) -> WeakInterfaceTransitionSuite` | Run the first fixed, executable JMPS-inspired V4 mechanism ladder. |
| function | `jmps_weak_interface_convergence_v4(*, history_every: int = 20, spatial_speed_tolerance: float = 0.1, temporal_speed_tolerance: float = 0.02) -> WeakInterfaceConvergenceStudy` | Run the opt-in two-dimensional V4 supershear convergence contract. |
| function | `j2_plane_strain_first_yield_pressure(*, inner_radius: float, outer_radius: float, poisson: float, yield_stress: float) -> float` | Lamé plane-strain pressure at first Mises yield on the inner wall. |
| function | `j2_thick_cylinder_benchmark(*, comm = MPI.COMM_WORLD, radial_cells: int = 4, angular_cells: int = 8, axial_cells: int = 1, increments: int = 24, formulation: str = 'three_dimensional_sector') -> InelasticStructuralBenchmark` | Run the Comet-FEniCSx thick-cylinder first-yield benchmark. |
| function | `plane_stress_thin_3d_crosscheck(*, axial_stretch: float = 1.12, reference_thickness: float = 0.02, cells = (2, 2, 1), young: float = 1000000.0, poisson: float = 0.49, density: float = 1000.0, tolerance: float = 1e-09) -> ThinThreeDimensionalCrossCheck` | Compare condensed 2D membrane response with a thin 3D FEM patch. |
| function | `prestressed_weak_interface_separation(*, label: str = 'v4_candidate', cells: int = 60, transverse_cells: int = 2, length: float = 3.0, height: float = 1.0, precrack_length: float = 0.5, axial_strain: float = 0.12, strength: float = 10.0, fracture_energy: float = 0.1, initial_stiffness: float = 10000.0, young: float = 1000.0, poisson: float = 0.49, density: float = 1.0, total_time: float = 0.2, time_step_scale: float = 0.8, damping: float = 0.0, history_every: int = 1, impact_displacement: float = 0.0, impact_rise_time: float \| None = None, speed_fit_length: float \| None = None, bulk_material = None, retain_trace: bool = False) -> WeakInterfaceTransitionBenchmark` | Drive a precrack through a prestressed plane-stress weak interface. |
| function | `thick_cylinder_sector_mesh(*, inner_radius: float, outer_radius: float, thickness: float, radial_cells: int, angular_cells: int, cell_type: str = 'tetrahedron', comm = MPI.COMM_WORLD)` | Create a one-layer 3D quarter-cylinder benchmark mesh. |
| function | `nafems_le10_3d_benchmark(*, radial_cells: int = 4, angular_cells: int = 12, thickness_cells: int = 2, comm = MPI.COMM_WORLD, output = None) -> tuple[Elasticity3DBenchmark, object]` | Solve NAFEMS LE10 and return benchmark evidence plus SimulationResult. |
| function | `nafems_le10_mesh(*, radial_cells: int = 4, angular_cells: int = 12, thickness_cells: int = 2, geometry_degree: int = 2, comm = MPI.COMM_WORLD)` | Create the quarter thick-elliptical-plate domain from NAFEMS LE10. |
| function | `nafems_r0016_test5h_benchmark(*, cells = (5, 2, 1), frequencies = None, comm = MPI.COMM_WORLD) -> tuple[ForcedVibrationBenchmark, object]` | Solve the public NAFEMS R0016 Test 5H physical problem. |
| function | `nafems_r0016_test5h_spatial_convergence(*, cells = ((5, 2, 1), (9, 4, 3), (13, 6, 5)), comm = MPI.COMM_WORLD)` | Execute the declared Test 5H spatial-refinement stability study. |
| function | `list_benchmarks(*, capability: str \| None = None) -> tuple[BenchmarkSpec, ...]` | Return all benchmarks or those for one capability. |

## `agentfem.dependencies`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `CudaUnavailable` | An explicitly requested optional CUDA provider cannot be used. |
| function | `cuda_torch(operation)` | Resolve an explicitly requested device only at the execution boundary. |
| class | `OptionalDependencyError(*, package: str, extra: str, capability: str)` | Raised when a requested optional capability is not installed. |
| class | `DependencyStatus` | Inspectable availability record for one optional integration. |
| function | `require(package: str, *, extra: str, capability: str)` | Import an optional package or raise an installation-specific error. |
| function | `status(package: str, *, extra: str, capability: str) -> DependencyStatus` | Return package availability without importing compiled extensions. |

## `agentfem.diagnostics`

| Kind | Public object | Purpose |
| --- | --- | --- |
| function | `resource_budget(model, *, target = None, step_options = None, fields = (), frames = None, output_directory = None)` | Inspect global DOFs, rank limits and declared output payload without solving. |
| class | `PerformanceLedger` | Low-overhead, rank-local execution evidence for one solver lifecycle. |
| class | `DiscreteInfSupEvidence` | Basis-normalized singular evidence for one mixed discretization. |
| class | `DiscreteInfSupSample` | One normalized mixed-stability measurement on a declared mesh. |
| class | `DiscreteInfSupStudy` | Coarse-to-fine evidence for one family of mixed discretizations. |
| function | `discrete_inf_sup(constraint_matrix, *, primal_norm, multiplier_norm, rank_tolerance: float \| None = None) -> DiscreteInfSupEvidence` | Compute one norm-aware discrete inf-sup spectrum. |
| function | `comm_of(obj = None, default = MPI.COMM_WORLD)` | Return the MPI communicator associated with an object when possible. |
| function | `is_root(obj = None, *, root: int = 0) -> bool` | Return whether the current MPI rank is the selected reporting rank. |
| function | `print_on_root(obj, *args, root: int = 0, flush: bool = True, **kwargs) -> None` | Print a message only on the selected MPI root rank. |
| class | `StandardRunReporter` | Immediate rank-zero progress for long-running analysis steps. |
| class | `SolveEventRecorder` | In-memory structured execution trace shared by every procedure. |
| class | `ReporterGroup` | Fan one solver event out to several independent consumers. |
| function | `compose_reporters(*reporters) -> object \| None` | Compose progress, persistence, and agent observers without coupling. |
| function | `kinetic_energy(mass_lumped: np.ndarray, velocity: fem.Function) -> float` | Global kinetic energy from a lumped mass vector and velocity field. |
| class | `MechanicalEnergy` | Kinetic, recoverable strain, and total mechanical energy. |
| function | `mechanical_energy(*, mass, stiffness, displacement, velocity) -> MechanicalEnergy` | Evaluate ``1/2 v^T M v`` and ``1/2 u^T K u`` from visible operators. |
| class | `LinearStaticEnergy` | Energy closure for a proportional linear-static load path. |
| function | `linear_static_energy(*, stiffness, force, displacement) -> LinearStaticEnergy` | Evaluate energy for loads ramped proportionally from zero to ``force``. |
| class | `MechanicalEnergyMonitor` | Cache visible M/K operators and sample mechanical energy in time. |
| class | `ThermalBalanceMonitor` | Sample discrete heat content, applied rate, outflow, and closure. |
| class | `StateDependentThermalBalanceMonitor` | Heat ledger for nonlinear conductivity and heat-capacity models. |
| class | `ThermalContentMonitor` | Backwards-compatible sensible-heat monitor without balance terms. |
| function | `max_abs(function: fem.Function) -> float` | Global max absolute value of a finite-element field. |
| function | `max_magnitude(function) -> float` | Global maximum magnitude of a scalar or vector finite-element field. |
| class | `FieldStats` | Distributed scalar statistics for a finite-element field. |
| class | `ScalarDiagnostic` | Named scalar diagnostic evaluated on demand. |
| class | `DiagnosticSet` | Ordered collection of scalar diagnostics. |
| function | `magnitude_stats(function, *, on = None, name: str \| None = None) -> FieldStats` | Return distributed magnitude statistics for a scalar or vector field. |
| function | `field_stats(function, *, on = None, name: str \| None = None) -> FieldStats` | Alias for ``magnitude_stats`` for application-level diagnostics. |
| class | `ComputationalFailure(diagnostic, message)` | Runtime failure with a stable machine-readable diagnosis and next checks. |
| function | `linear_failure_diagnostic(reason, iterations, residual_norm)` | Describe solver evidence without claiming an unobserved root cause. |
| class | `LinearDynamicWorkMonitor(*, mass, stiffness, external, displacement)` | Trapezoidal external work on owned DOFs with restartable endpoint. |

## `agentfem.extensions`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `ExtensionError` | An installed extension could not be discovered or activated safely. |
| class | `ExtensionSpec` | Identity and compatibility contract published by one extension. |
| class | `Extension` | One loadable extension and its side-effect-free registration callback. |
| class | `ExtensionDescriptor` | Package metadata visible without importing extension code. |
| class | `ExtensionContext` | Staging area exposed to an extension during activation. |
| class | `LoadedExtension` | Activated identity and the capabilities registered into this process. |
| function | `discover_extensions() -> tuple[ExtensionDescriptor, ...]` | Return installed extension metadata without importing extension code. |
| function | `extension_status() -> dict[str, object]` | Return the machine-facing installed and activated extension inventory. |
| function | `loaded_extensions() -> tuple[LoadedExtension, ...]` | Return activated extensions in stable name order. |
| function | `missing_extensions(names) -> tuple[str, ...]` | Return required names that are not advertised by installed packages. |
| function | `load_extension(name: str) -> LoadedExtension` | Explicitly import, validate, and activate one installed extension. |
| function | `load_extensions(names) -> tuple[LoadedExtension, ...]` | Activate required extensions in declaration order. |

## `agentfem.feedback`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `FeedbackEndpoint` | One reviewed collector route; never inferred from the user's address. |
| class | `FeedbackPreferences` | Persistent, user-controllable reliability-report preferences. |
| function | `preferences() -> FeedbackPreferences` | Return the effective preferences without creating local state. |
| function | `configure(mode: str, *, route: str \| None = None, endpoint: str \| None = None, notice_shown: bool \| None = None, consent_source: str = 'api') -> FeedbackPreferences` | Persist an explicit ``basic`` opt-in or ``off`` revocation. |
| function | `notice_text() -> str` | Public AgentFEM object. |
| function | `show_notice_once(*, as_json: bool = False, stream = None) -> bool` | Show the one-time reliability notice on an interactive human route. |
| function | `failure_fingerprint(error: Mapping[str, object] \| None, *, command: str = 'run') -> str \| None` | Return a message/path-free identity for one class of failure. |
| function | `build_event(command: str, outcome: str, *, duration_seconds: float \| None = None, error: Mapping[str, object] \| None = None, now: datetime \| None = None, event_id: str \| None = None) -> dict[str, object]` | Build the exact data allowed on the automatic reliability channel. |
| function | `validate_event(record: Mapping[str, object]) -> None` | Fail closed when an event contains an undeclared field. |
| function | `queue_size() -> int` | Public AgentFEM object. |
| function | `clear_queue() -> int` | Remove every unsent automatic event when reporting is disabled. |
| function | `enqueue(record: Mapping[str, object]) -> Path \| None` | Queue one event atomically; never write when reporting is disabled. |
| function | `last_event() -> dict[str, object] \| None` | Public AgentFEM object. |
| function | `flush(*, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> dict[str, object]` | Send a bounded batch and return status without raising into a solve. |
| function | `observe_cli(command: str \| None, exit_code: int, *, duration_seconds: float \| None = None, project: str \| Path \| None = None) -> dict[str, object] \| None` | Observe one CLI outcome locally and report it only after opt-in. |
| function | `record_failure(error: Mapping[str, object], *, command: str = 'run') -> dict[str, object]` | Update a local, version-scoped repetition counter for one failure class. |
| function | `diagnose(path: str \| Path \| None = None, *, project: str \| Path \| None = None) -> dict[str, object]` | Explain one execution locally without uploading or modifying the case. |
| function | `format_diagnosis(record: Mapping[str, object]) -> str` | Public AgentFEM object. |
| function | `create_support_directory(path: str \| Path \| None = None, *, project: str \| Path \| None = None, destination: str \| Path \| None = None, force: bool = False) -> dict[str, object]` | Create a local, sanitized task that any AI agent can inspect. |
| function | `create_feedback_archive(path: str \| Path \| None = None, *, project: str \| Path \| None = None, destination: str \| Path \| None = None) -> dict[str, object]` | Create a portable local support archive without sending it. |
| function | `submit_github_issue(path: str \| Path \| None = None, *, project: str \| Path \| None = None) -> dict[str, object]` | Submit a sanitized issue after an explicit ``--github`` user action. |

## `agentfem.finite_volume`

| Kind | Public object | Purpose |
| --- | --- | --- |
| function | `solve_diamond(points, cells, *, conductivity, source, boundary, vertex_temperatures = None)` | Solve div(k grad T) = source, constant isotropic k > 0. No JIT. |
| function | `solve_mpfa(points, cells, *, conductivity, source, boundary, velocity = None)` | Solve div(K grad T - velocity T) = source on a conforming mesh. |
| function | `solve_symmetric(points, cells, *, conductivity, source, boundary)` | Solve div(K grad T) = source at simplex centres. No JIT, serial float64. |

## `agentfem.forms`

| Kind | Public object | Purpose |
| --- | --- | --- |
| function | `stiffness_form(stress, strain_test, measure = ufl.dx)` | Internal stiffness/virtual-work form, ``sigma : epsilon(test)``. |
| function | `mass_form(density, trial_function, test_function, measure = ufl.dx)` | Consistent mass form, ``rho * trial . test``. |
| function | `damping_form(coefficient, trial_function, test_function, measure = ufl.dx)` | Viscous damping form, ``c * trial . test``. |
| function | `diffusion_form(conductivity, trial_function, test_function, measure = ufl.dx)` | Diffusion/conduction form, ``k * grad(trial) . grad(test)``. |
| function | `inertial_form(density, acceleration, test_function, measure = ufl.dx)` | Inertial virtual-work form, ``rho * acceleration . test``. |
| function | `body_load_form(force, test_function, measure = ufl.dx)` | Body-force/source virtual-work form, ``force . test``. |
| function | `boundary_load_form(load, test_function, measure)` | Boundary flux/traction virtual-work form, ``load . test``. |
| function | `scalar_flux_form(flux, test_function, measure)` | Scalar flux weak form, ``flux * test`` on a boundary or domain measure. |
| function | `robin_form(coefficient, trial_function, test_function, measure)` | Robin/impedance bilinear form, ``coefficient * trial * test``. |
| function | `internal_virtual_work(stress, strain_test)` | Compatibility wrapper for ``stiffness_form``. |
| function | `inertial_virtual_work(density, acceleration, test_function)` | Compatibility wrapper for ``inertial_form``. |
| function | `body_force_virtual_work(force, test_function, measure = ufl.dx)` | Compatibility wrapper for ``body_load_form``. |
| function | `boundary_flux_virtual_work(flux, test_function, ds_measure)` | Compatibility wrapper for ``boundary_load_form``. |

## `agentfem.io`

| Kind | Public object | Purpose |
| --- | --- | --- |
| function | `ensure_output_dir(path: Path, comm: MPI.Comm) -> None` | Create an output directory once, then synchronize all ranks. |
| class | `CSVLogger` | Rank-zero CSV writer for time histories and scalar diagnostics. |
| class | `XDMFTimeSeries(path: Path, domain, mode: str = 'w') -> None` | Small context manager for writing a mesh and time-dependent fields. |
| class | `ParaViewTimeSeries(path: Path, domain, mode: str = 'w') -> None` | Collective VTK/PVD series with one geometry carrying all fields. |
| class | `ResultWriter(path: Path, domain, fields = (), mode: str = 'w', *, storage = 'single_file') -> None` | Named visualization writer for one mesh and a stable field list. |
| function | `interpolate_for_xdmf(field, *, degree: int = 1, name: str \| None = None)` | Interpolate a field to an XDMF-friendly Lagrange output space. |

## `agentfem.integrations`

This package exposes its public objects through focused submodules.

## `agentfem.ir`

| Kind | Public object | Purpose |
| --- | --- | --- |
| function | `describe(item)` | Prefer semantic records over display-only summaries. |
| function | `describe_many(items: Iterable[object]) -> tuple[object, ...]` | Describe a collection without retaining backend memory addresses. |
| function | `model_document(model, *, agentfem_version: str, backend: Mapping[str, object] \| None = None, include_validation: bool = True, metadata: Mapping[str, object] \| None = None) -> IRDocument` | Build an experimental AF-IR model document. |
| class | `IRDocument` | Canonical envelope for an AF-IR artifact. |
| class | `IRSerializationError` | Raised when a value cannot be represented without hiding its meaning. |
| function | `to_json_safe(value, *, path: str = '$')` | Convert scientific summaries to deterministic JSON-safe values. |
| function | `write_document(document: IRDocument \| Mapping[str, object], path: str \| Path, *, indent: int = 2) -> Path` | Write one deterministic AF-IR JSON document and return its path. |
| function | `describe_value(value)` | Return a JSON-safe coefficient value or an explicit opaque marker. |

## `agentfem.platforms`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `PlatformSupport` | One operating-system support decision with explicit limitations. |
| class | `RuntimeReport` | Compact runtime inventory for bug reports and agent inspection. |
| function | `support_for(system: str, *, wsl: bool = False, wsl_version: int \| None = None) -> PlatformSupport` | Return the first-release support tier for an operating-system route. |
| function | `current_support() -> PlatformSupport` | Detect the current OS, including Windows Subsystem for Linux. |
| function | `compute_report(*, probe_gpu = False)` | Inspect local capacity. No project is executed. |
| function | `calibrate_compute(build, *, observe, repeats = 3)` | Time fresh CPU/GPU Steps. See docs/internal/gpu_execution.md. |
| function | `runtime_report(*, initialize_numerics: bool = True, load_kernels: bool = True, probe_gpu: bool = False) -> RuntimeReport` | Return versions and optional integrations useful in issue reports. |

## `agentfem.problems`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `FEMProblem` | Lightweight finite-element problem description. |
| class | `LinearVariationalProblem` | A standard linear variational problem, ``a(u, v) = L(v)``. |
| class | `LinearSystemProblem` | Engineering-level linear system problem, usually ``K x = F``. |
| class | `NonlinearVariationalProblem` | Nonlinear residual problem solved by SNES or serial Newton. |
| class | `AnalysisStep` | Inspectable analysis step that owns one algebraic solve. |
| function | `solve_nodal_blocks(blocks, *, coordinates, prescribed, residual_tolerance = 1e-09, interface = 'matching')` | Solve scalar blocks with common input IDs, all linear or all quadratic. |
| function | `linear_system(K, F, *, unknown = None, solution = None, constraints = None, bcs = None, solver_options: LinearSolverOptions \| None = None, name: str = 'Kx_eq_F') -> LinearSystemProblem` | Create a ``K x = F`` problem without exposing variational boilerplate. |
| function | `linear_static(K, F, *, study = None, unknown = None, solution = None, constraints = None, bcs = None, solver_options: LinearSolverOptions \| None = None, result_field_factory = None, result_units = None, name: str = 'linear_static') -> AnalysisStep` | Create a linear static analysis step in ``K x = F`` notation. |
| function | `nonlinear(residual, solution, *, jacobian = None, constraints = None, bcs = None, solver_options: NonlinearSolverOptions \| NewtonSolverOptions \| None = None, name: str = 'nonlinear', petsc_options_prefix: str = 'agentfem_nonlinear_') -> NonlinearVariationalProblem` | Accept raw UFL or named operators; omit J for automatic differentiation. |
| function | `incremental_nonlinear(residual, solution, *, factor, value_path, update_load = None, acceptance_check = None, jacobian = None, incrementation = None, constraints = None, constraint_assets = (), bcs = None, solver_options: NonlinearSolverOptions \| NewtonSolverOptions \| None = None, output_every: int \| None = 1, checkpoint_policy = None, checkpoint_identity = None, progress = True, status_file = None, name: str = 'incremental_nonlinear', petsc_options_prefix: str = 'agentfem_incremental_nonlinear_') -> IncrementalNonlinearVariationalProblem` | Create standard-BC nonlinear equilibrium over a normalized load path. |
| function | `affine_nonlinear(residual, solution, *, jacobian, constraint, load_factors = None, incrementation = None, solver_options: AffineNewtonOptions \| NewtonSolverOptions \| None = None, output_every: int \| None = 1, output_factors = (), state_transaction = None, full_space_operators = (), checkpoint_policy = None, acceptance_check = None, inelastic_increment_measure: str \| None = None, progress = True, status_file = None, name: str = 'affine_nonlinear', procedure = None) -> AffineNonlinearVariationalProblem` | Create a nonlinear problem reduced by an affine constraint map. |
| function | `first_order_transient(*, capacity, stiffness, history, source = None, dt: float, study = None, unknown = None, solution = None, constraints = None, bcs = None, solver_options: LinearSolverOptions \| None = None, name: str = 'first_order_transient_step', method: str = 'implicit_euler') -> AnalysisStep` | Create a first-order transient step. |
| function | `first_order_transient_run(*, capacity, stiffness, history, current, previous, dt: float, steps: int, source = None, study = None, constraints = None, bcs = None, solver_options: LinearSolverOptions \| None = None, update_load = None, save_every: int \| None = None, print_every: int \| None = None, progress = True, status_file = None, checkpoint_policy = None, operator_policy: str = 'auto', name: str = 'first_order_transient') -> FirstOrderTransientStep` | Create an executable implicit-Euler time step and loop. |
| function | `nonlinear_first_order_transient_run(*, residual, jacobian = None, current, previous, dt: float, steps: int, study = None, constraints = None, bcs = None, solver_options: NonlinearSolverOptions \| NewtonSolverOptions \| None = None, update_load = None, save_every: int \| None = None, print_every: int \| None = None, progress = True, status_file = None, checkpoint_policy = None, operator_policy: str = 'auto', history_monitor = None, name: str = 'nonlinear_first_order_transient', petsc_options_prefix: str = 'agentfem_nonlinear_transient_') -> FirstOrderTransientStep` | Advance an integrated implicit-Euler residual, differentiating it if jacobian is omitted. |
| function | `explicit_dynamics(*, state, integrator, residual, stiffness = None, dt: float, steps: int, study = None, prescribed = (), constraints = (), update_load = None, save_every: int \| None = None, print_every: int \| None = None, history_every: int = 1, progress = True, status_file = None, checkpoint_policy = None, history_monitor = None, stability = None, name: str = 'explicit_dynamics') -> ExplicitDynamicsStep` | Create a second-order explicit dynamics step. |
| function | `modal_analysis(*, target, mass, stiffness, modes: int, study = None, constraints = (), bcs = None, target_frequency: float \| None = None, tolerance: float = 1e-09, maximum_iterations: int = 1000, rigid_mode_tolerance: float = 1e-10, name: str = 'modal_analysis') -> ModalAnalysisStep` | Create an undamped linear structural modal analysis. |
| function | `second_order_transient_run(system, *, current, initial_velocity = None, dt: float, steps: int, constraints = (), bcs = None, update_load = None, solver_options = None, progress = True, save_every = None, checkpoint_policy = None, name: str = 'second_order_transient') -> ImplicitDynamicsStep` | Advance M u_tt + C u_t + K u = F(t) by average-acceleration Newmark. |
| function | `implicit_dynamics(*, state, mass, stiffness, force, damping = None, dt: float, steps: int, parameters = None, study = None, constraints = (), bcs = None, solver_options: LinearSolverOptions \| None = None, update_load = None, progress = True, status_file = None, checkpoint_policy = None, save_every: int \| None = None, print_every: int \| None = None, operator_policy: str = 'auto', name: str = 'implicit_dynamics') -> ImplicitDynamicsStep` | Create a linear Newmark or generalized-alpha dynamics step. |
| class | `PreparedSolve` | One reusable numerical allocation with an explicit terminal lifetime. |
| class | `AffineNonlinearVariationalProblem` | Nonlinear equilibrium under an exact affine dof reduction. |
| class | `IncrementalNonlinearVariationalProblem` | Ordinary nonlinear equilibrium with automatic load incrementation. |
| class | `LoadIncrementSnapshot` | A copied solution state at one nonlinear load factor. |
| class | `NonlinearLoadIncrementInfo` | Convergence evidence for one ordinary nonlinear load increment. |
| class | `NonlinearLoadPathInfo` | Accepted and attempted increments for an ordinary nonlinear step. |
| class | `ExplicitDynamicsStep` | Inspectable second-order explicit dynamics step. |
| class | `FirstOrderTransientStep` | Reusable implicit-Euler step loop for heat/diffusion problems. |
| class | `ImplicitDynamicsStep` | Linear Newmark/generalized-alpha structural-dynamics step. |

## `agentfem.provenance`

| Kind | Public object | Purpose |
| --- | --- | --- |
| function | `content_fingerprint(record: object) -> str` | Return a canonical content identity for one JSON-safe scientific record. |
| function | `collective_call(operation, *, comm, label: str)` | Evaluate rank-local Python work and deliver any failure to all ranks. |
| function | `collective_canonical_record(record: object, *, comm, label: str) -> object` | Require one JSON-safe record on every rank and retain rank zero's copy. |
| function | `scientific_input_manifest(value: object, *, label: str = 'scientific_inputs', require_nonempty: bool = False) -> dict[str, object]` | Describe and fingerprint scientific inputs without hiding opaque parts. |
| function | `model_settings(model, *, target = None, step_options = None, source_files = ())` | Freeze registered model settings before Step construction, collectively. |
| function | `compare_model_settings(reference, candidate)` | Compare frozen model_settings records or JSON files without solving. |
| function | `collective_scientific_input_manifest(value: object, *, comm, label: str = 'scientific_inputs', require_nonempty: bool = False) -> dict[str, object]` | Return one rank-consistent scientific-input manifest. |
| function | `seal_manifest(manifest: Mapping[str, object], *, base: str \| Path, producer_version: str) -> dict[str, object]` | Return a deterministic integrity seal for an unsealed manifest. |
| function | `runtime_manifest() -> dict[str, object]` | Capture runtime evidence and a stable compatibility identity. |
| function | `freeze_runtime(path: str \| Path) -> Path` | Atomically write the current runtime lock for a frozen campaign. |
| class | `RuntimeComparison` | Compatibility decision between a frozen and current runtime. |
| function | `compare_runtime(expected: str \| Path \| Mapping[str, object], *, actual: Mapping[str, object] \| None = None) -> RuntimeComparison` | Compare a stored runtime identity with the current or supplied one. |
| function | `require_runtime(expected: str \| Path \| Mapping[str, object], *, policy: str = 'error') -> RuntimeComparison` | Enforce or warn about a frozen runtime before a scientific campaign. |
| class | `SealVerification` | Outcome of checking one stored provenance seal. |
| function | `verify_manifest(path: str \| Path) -> SealVerification` | Verify a result manifest and every artifact recorded in its seal. |
| function | `read_verified_manifest(path: str \| Path, *, expected_seal: str) -> dict` | Read one reviewer-owned manifest, pinned independently, without reopening it. |

## `agentfem.spaces`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `InputNodeMap(space, input_node_indices)` | Bind original P1/Q1 node identities once and read matching live fields. |
| function | `locate_input_nodes(space, input_node_indices)` | Map original mesh input indices to scalar/block P1/Q1 DOFs, in order. |
| function | `triangular_shell_space(domain)` | Quadratic displacement and CR1 rotation on a triangle embedded in 3D. |
| function | `lagrange_space(domain, degree: int = 1)` | Create a scalar Lagrange function space. |
| function | `scalar_space(domain, degree: int = 1)` | Create a scalar Lagrange function space. |
| function | `vector_lagrange_space(domain, degree: int = 1, dim: int \| None = None)` | Create a vector Lagrange function space. |
| function | `vector_space(domain, degree: int = 1, dim: int \| None = None)` | Create a vector Lagrange function space. |
| function | `velocity_pressure_space(domain, *, velocity_degree: int = 2, pressure_degree: int = 1)` | Create a Taylor--Hood velocity/pressure mixed space. |
| function | `independent_subspace(space, component: int)` | Build an independently numbered space for one mixed-field component. |
| function | `displacement_pressure_space(domain, *, displacement_degree: int = 2, pressure_degree: int = 0, pressure_family: str = 'DG')` | Create a mixed H1 displacement and pressure space. |
| function | `test_function(V)` | Create a UFL test function for a function space. |
| function | `trial_function(V)` | Create a UFL trial function for a function space. |
| function | `named_function(V, name: str, value = 0.0)` | Create a named finite-element function and optionally initialize it. |

## `agentfem.time`

| Kind | Public object | Purpose |
| --- | --- | --- |
| function | `central_difference_predict_displacement(u_next, u, velocity, acceleration, dt: float) -> None` | Predict displacement with the explicit central-difference/Newmark formula. |
| function | `acceleration_from_residual(acceleration, residual, inv_mass: np.ndarray) -> None` | Set acceleration from residual and inverse lumped mass. |
| function | `central_difference_update_midstep_velocity(velocity_mid, velocity, acceleration, dt: float) -> None` | Update the central-difference mid-step velocity. |
| function | `central_difference_correct_velocity(velocity_next, velocity, acceleration, acceleration_next, dt: float) -> None` | Correct velocity with the explicit central-difference/Newmark formula. |
| function | `central_difference_update_velocity(velocity_next, velocity_mid, acceleration_next, dt: float) -> None` | Update whole-step velocity from mid-step velocity and new acceleration. |
| function | `error_step_factor(error, tolerance, *, order = 1, safety = 0.9, minimum = 0.5, maximum = 2.0)` | Bounded proportional step-size factor for a local error estimate. |
| class | `ProgressPrinter` | Rank-zero progress printer controlled by a fixed step interval. |
| class | `TimeStep` | Metadata for one transient-solve step. |
| class | `TimeStepper` | Iterate over transient-solve step metadata. |
| function | `format_duration(seconds: float) -> str` | Format elapsed seconds as ``HH:MM:SS``. |
| function | `format_quantity(value: float, unit: str = '', *, precision: int = 6) -> str` | Compact terminal display only; never round values stored as evidence. |
| class | `ExplicitSubstepPolicy` | Public AgentFEM object. |
| class | `ResidentExecution` | Opt into FP64 central difference with fixed-topology batches. |
| function | `recommend_resident(cpu, cuda, *, measurements = (), free_bytes = None)` | Advise only, using two step_capability reports for the same workload. |
| class | `FixedMassScaling` | Explicit uniform/nodal factors; never a stable-increment estimator. |
| class | `InitialMassScaling` | Generate fixed nodal mass from an explicit reference-stiffness model. |
| class | `TargetIncrementMassScaling` | Calculate nodal factors from a declared bound provider, not an NPZ. |
| class | `MassScalingBounds` | Named, unscaled (nodes, components) diagonal majorants of K and C. |
| class | `MassScalingRequest` | Read-only accepted data in this serial displacement-node ordering. |
| class | `ExplicitStabilityContribution` | One conservative contribution to an explicit spectral bound. |
| class | `ExplicitStabilityEstimate` | Conservative whole-system estimate from additive spectral bounds. |
| function | `combine_explicit_stability(contributions, *, safety_factor: float = 0.8) -> ExplicitStabilityEstimate` | Combine conservative stiffness contributions before choosing ``dt``. |
| class | `GeneralizedAlphaParameters` | Parameters for Newmark/generalized-alpha time integration. |
| function | `generalized_alpha(*, spectral_radius: float = 0.8)` | Second-order generalized-alpha parameters from ``rho_infinity``. |
| function | `newmark(*, beta: float = 0.25, gamma: float = 0.5)` | Average-acceleration Newmark by default. |
| function | `nonlinear_newmark(current, *, mass, residual, dt, steps, constraints = (), initial_velocity = None, initial_acceleration = None, parameters = None, solver_options = None, progress = False)` | Advance M u_tt + R(u) = 0 after release from the current displacement. |

## `agentfem.upgrades`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `UpgradeFinding` | One stable, addressable compatibility or migration finding. |
| class | `UpgradeReport` | Dry-run migration plan for one installed-use project. |
| function | `inspect_project(project: ProjectConfig) -> UpgradeReport` | Return a dry-run upgrade report without executing or changing the case. |
| function | `apply_safe_metadata(project: ProjectConfig) -> tuple[Path, ...]` | Apply only deterministic project-metadata migrations, atomically. |
| function | `migrate_cohesive_checkpoint(snapshot: dict[str, object], *, tangential: str, tangential_stiffness: float \| None = None, acknowledge_physics_change: bool = False) -> dict[str, object]` | Explicitly promote a physical-keyed scalar checkpoint to schema v5. |

## `agentfem.validation`

| Kind | Public object | Purpose |
| --- | --- | --- |
| class | `ValidationIssue` | One addressable model, numerical, or execution issue. |
| class | `ValidationReport` | Immutable collection of structured validation issues. |
| class | `ModelValidationError(report: ValidationReport)` | Raised when a structured model validation report contains errors. |
| function | `issue(code: str, path: str, message: str, *, severity: Severity = 'error', hint: str \| None = None, **context) -> ValidationIssue` | Concise constructor used by model validators and backend adapters. |
