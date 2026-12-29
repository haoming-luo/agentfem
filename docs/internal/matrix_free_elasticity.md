# Matrix-free elasticity research control

This experiment tests the shared resident element contractions in a static
linear solve. It does not register a Step provider, change device selection
or set a performance target. The private implementation lives in
`src/agentfem/mechanics/_matrix_free.py`. Its
`validation/portability/verify_matrix_free.py` builds a
separate SciPy reference using scalar shape derivatives and engineering
shear. Only the reference builds cell stiffness matrices and global CSR.

## Run

Use the matching AgentFEM package and a single process. With a source checkout
set `PYTHONPATH=src:.` at the repository root. For an installed package use
the absolute path of the control script from any directory. NumPy and SciPy
suffice for the CPU calculations in the standard FEniCSx environment. Torch
is optional for the other two devices.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 AGENTFEM_TELEMETRY=off
python validation/portability/verify_matrix_free.py --element tet4 --device cpu --n 2 --loads 3 --shards 2
python validation/portability/verify_matrix_free.py --element hex8 --device torch-cpu --n 2 --loads 3 --shards 2
python validation/portability/verify_matrix_free.py --element hex8 --device cuda --n 2 --loads 3 --shards 2
python -m pytest -q tests/test_matrix_free.py
```

`--n` gives the number of subdivisions across a short side. The long axis has
twice as many. Use small problems because the control factors the independent
sparse matrix several times. The script prints a single JSON report. A missing
CUDA device produces `AFM-CUDA-UNAVAILABLE` and a nonzero exit. Request
`--shards 1` to run on one visible NVIDIA device.

## Operator and differentiation

- In a fixed Tet4 or full-integration Hex8 mesh, scale the isotropic Young's
  modulus by a positive factor per cell at fixed Poisson ratio. For each
  shard, gather local displacements, evaluate the unrestricted displacement
  gradient and apply the elastic law to its symmetric part. Return internal
  forces using the element's adjoint contraction and stable incident-node
  sum. This is linear elasticity even for large Krylov vectors.
- Prescribe a lift on constrained components and solve for a correction on
  free components. Independent PCG recurrences share the exact Jacobi
  diagonal, the mesh and the nodal reduction. Torch uses `vmap` for the
  cell action. NumPy loops over right-hand sides for this contraction.
  Each column stops independently. Before the first dot product, divide
  the free residual after lifting by a power of two based on its largest
  component and the absolute tolerance. This keeps the PCG products in
  range for very small and large loads. Undo that scale on the correction,
  recompute the physical free residual and measure its norm using its own
  scale. The acceptance bound stays `atol + rtol ‖P(f − K lift)‖₂`.
  Constrained rows of `Ku − f` give support reactions. The same scaling
  applies to the adjoint and MPI owner. Physical displacements, forces and
  reported norms must remain representable in FP64.
- Before solving, group cells that share full faces. Each such patch
  admits six rigid motions. Point and edge joints may still permit relative
  rotation. Test the rank of support constraints and equality of all three
  displacement components at shared nodes. Each patch has its own six
  columns. Only the full mesh owner requires unique equilibrium. A floating
  shard may still contribute element actions.
  Sorting the faces takes O(cells log cells) time and linear storage. A
  single patch needs a six-column support test. For jointed patches, QR
  compresses the support rows and independent joint clusters are checked
  separately. A cluster whose patches already have full support needs no
  coupled test. The coupled test is limited to 64 patches and 2²¹ FP64
  entries (16 MiB for the constraint array). Larger unresolved clusters
  fail explicitly before PCG. This kinematic check does not estimate
  conditioning or bound discretization error.
- Write `P` for the projector onto free components. Given displacement
  derivative `g`, solve `PKP z = Pg` on the free space. Derivatives with
  respect to loads, cell factors and support motions are `z`,
  `−sum_loads z_eᵀ K_e u_e` and `(I−P)(g−Kz)`. Here `K_e` denotes the
  unscaled cell action. NumPy exposes this adjoint directly. Torch uses a
  first-order implicit backward pass that stores the solution and cell
  factors. Geometry, topology, constraints and Poisson ratio are fixed.
  No higher-order equilibrium gradients or nonlinear histories are covered.
- Shards own contiguous cell ranges with compact local nodes. The first
  device owns Krylov vectors, scalar convergence decisions and the final
  shared-node sum. Each other device receives its nodal slice and returns
  locally summed values. This single-process design requires inter-device
  copies and host convergence checks. CPU shards execute serially. CUDA
  shards require distinct visible devices numbered from zero. The prototype
  makes no claim of distributed scaling or overlapped communication.

## Reproduction evidence

On macOS arm64, single-threaded `fenicsx-env`, the first two commands were
run from outside the checkout against the source package. Both used 45
nodes, two shards, 15 duplicated interface nodes and three loads with
nonzero support motion in the last column. The following absolute differences
compare with direct sparse free-block solves. Each gradient check uses a
centered direction difference with step `1e-5` of half the squared norm of
all displacements. These controls check discrete equivalence only.

| Observed maximum | NumPy Tet4, 96 cells | Torch CPU Hex8, 16 cells |
| --- | ---: | ---: |
| Action | 2.28e-13 | 1.71e-13 |
| Jacobi diagonal | 5.69e-14 | 7.11e-14 |
| Displacement | 3.74e-13 | 3.12e-13 |
| Reaction | 3.37e-12 | 2.25e-12 |
| Energy | 8.00e-15 | 8.64e-15 |
| Directional derivative, all three inputs | 1.15e-9 | 4.71e-10 |
| Largest recomputed free residual norm | 5.00e-11 | 2.87e-11 |

The test suite also checks affine extension, support translation, loads of
`0`, `1e-170`, `1` and `1e170` times the same input in a batch, tiny adjoint
loads, single versus multiple shards and columns, rigid motion, reciprocity,
missing constraints, invalid material factors and deliberate nonconvergence.
Tet4 and Hex8 controls exercise point and edge joints with a compatible
nonzero load, then suppress the free rotations and recover a manufactured
solution. A separate two-patch control compares a jointly braced mesh with
the direct solve and removes one support to expose the mechanism.
The CPU host rejected a CUDA request as expected. The [single-GPU
control](gpu_phase2.md) predates the mixed-scale and hinge guards. Testing
those changes on CUDA and testing two physical GPUs remain open. Timings in the JSON are
individual setup and solve samples, including optional imports during setup.

## Two-process MPI control

Use the MPI launcher matched to the Python environment. The
`validation/portability/verify_matrix_free_mpi.py`
uses the same bar, material, Jacobi diagonal, element actions and PCG code.

```sh
mpirun -n 2 python validation/portability/verify_matrix_free_mpi.py
mpirun -n 2 python validation/portability/verify_matrix_free_mpi.py --element hex8 --device torch-cpu
mpirun -n 2 python validation/portability/verify_matrix_free_mpi.py --fail-rank 1
mpirun -n 2 python -m pytest -q tests/test_matrix_free_mpi.py
```

Each rank owns a disjoint contiguous cell range and gathers only its local
nodes into a compact element plan. Rank zero controls PCG and broadcasts
trial vectors. Ranks contribute locally summed force rows to an MPI sum on
the owner, including all contributions at shared nodes. The owner compares
the action, diagonal, solution, reaction and stored energy against a
single-process NumPy run. This control replicates the host input mesh and
communicates full nodal vectors. It does not implement a halo exchange.

Before each reduction, all ranks exchange any local Python errors. A failed
action cancels that reduction. The owner broadcasts a stop command even if
the owner-side numerical comparison fails. The third command deliberately
returns nonzero, with the failed rank in its JSON. Tests verify renewed
collective communication after setup, owner and worker exceptions. An
external launcher timeout is still needed for a lost process, hung driver
or broken MPI transport.

With identical visible-device ordering on each host,
`--device cuda --host-staging` selects the host-local rank as the CUDA
ordinal. Each process needs its own device. Copies pass through host memory
before MPI communication. Direct GPU transport and GPU execution of this
MPI control have not been qualified.

On macOS arm64 with MPICH and two single-threaded ranks, each run used
45 nodes with 15 shared nodes and three loads. The following absolute
differences compare against the single-process reference.

| Rank-local backend | Cells per rank | Action | Displacement | Reaction | Energy |
| --- | ---: | ---: | ---: | ---: | ---: |
| NumPy Tet4 | 48 | 1.14e-13 | 1.21e-13 | 1.98e-12 | 1.96e-15 |
| Torch CPU Hex8 | 8 | 2.85e-14 | 1.27e-13 | 1.31e-12 | 6.81e-15 |
