# Differentiable finite-strain energy

Private operator experiment · 2026-12-26 · FP64

The [released learned-material contract](../ai_native_learning.md) requires
small strain and Cauchy stress. The earlier energy probe (`neural_material_probe.py`)
converts the six strain components and returns dense NumPy tangents.
`DeviceEnergy` tests a separate
finite-strain question. Can a simulation differentiate its own element
forces through the material while keeping kinematics, parameters, stress
and tangent actions on one device?

## Model and assumptions

The input is a batch of total deformation gradients `F` of shape
`(points, 3, 3)`. The resident finite-strain geometry checks in `_resident_finite.py`
require positive determinant and principal stretches in [0.5, 2]. Use the
three-dimensional compressible Mooney–Rivlin law in `hyperelasticity.py`
as the matrix. Only the invariant energy correction is learned.

With `J = det(F)` and `Cbar = J^(-2/3) Fᵀ F`, define

```text
x = (tr(Cbar) - 3, tr(cof Cbar) - 3, (J - 1)²)
W = C10 x1 + C01 x2 + K x3 / 2 + mu Σ_i a_i log cosh(w_i · x)
P = ∂W/∂F
A[H] = ∂P/∂F [H]
```

Each hidden unit has four raw parameters. Squared tanh maps them to three
nonnegative input weights and an output amplitude in [0, 1]. The correction
is nonnegative and invariant to proper spatial and material rotations.
Each feature has zero first variation at the reference configuration. The
activation also has zero value and slope there, preserving reference stress
and infinitesimal moduli. All-zero weights recover the matrix and give zero
parameter gradient. The fitting control uses nonzero initialization.

For tiny strains, `B = Cbar - I` and `det(I+B) = 1` give
`x1 = -tr(cof B) - det(B)` and `x2 = x1 - det(B)`. This avoids subtracting
nearly equal invariants. The activation uses `log1p(2 sinh²(z/2))`.

## User-supplied pointwise network

`PointwiseMLPEnergy` accepts a plain in-memory PyTorch sequential network
describing a scalar function `g(x)`. It uses the same matrix and invariant
features. The learned term in this case is `mu (x · x) g(x)²`. This keeps
the correction nonnegative and of fourth order or higher near a rotation,
even when the network has biases. The same energy derivatives give PK1 and
the tangent action.

```python
from torch import nn
from agentfem.learning._device_energy import PointwiseMLPEnergy

# matrix is the 3D compressible law. F and H are live FP64 batches.
model = nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 1)).double().to(F.device)
material = PointwiseMLPEnergy(matrix, model, model.state_dict(keep_vars=True))
response = material.evaluate(F, H).checked()
response.first_piola.square().mean().backward()
```

The module only supplies the layout. A plain dictionary or OrderedDict
supplies the actual weights by exact name. Use `keep_vars=True` to train
the original parameters. Ordinary `state_dict()` entries are detached.
In-place optimizer updates stay visible. Rebind after replacing tensors.
No model forward, state loader, artifact path or deserializer runs inside
the adapter. The caller owns the live Python process and tensors.

Only plain `nn.Sequential` with alternating biased FP64 `Linear` and `Tanh`
layers, at least one hidden layer, three inputs and a scalar output passes.
The adapter rejects subclasses, overrides, execution hooks, nested layers,
batch normalization, dropout and unexpected state entries. All state
tensors must be ordinary FP64 leaves of the declared shapes on one device.
This prevents feeding a batch-dependent weight graph into the pointwise
law. Tests compare the native network's energy and derivatives, including
derivatives of a single point's tangent action with respect to both its
parameters and all eight gradients. Derivatives at the other seven points
were exactly zero.

## Tensor boundary

The material borrows the caller's strided FP64 weights and gradients.
Tracked gradients retain their original graph. Untracked gradients use a
storage-sharing view without modifying the caller's flags. Two reverse
derivatives return PK1 and the action of the self-adjoint Hessian on one
direction per point. No dense fourth-order tensor is built. Differentiation
through the action remains available for training.

The zero-copy claim concerns the simulation-to-material boundary. Evaluation
allocates ordinary tensor intermediates and autograd storage. Initial data
placement, independent NumPy comparisons and explicit acceptance checks
are outside this boundary. Invalid shape or precision fails immediately.
An invalid numerical row gets a false device flag and NaN outputs. A bad
parameter invalidates all rows. Use the aggregate `ok` flag to reject a
whole trial or `checked()` to synchronize once at an observation.

This experiment registers no Step or learned provider, loads no model
artifact and adds no dependency to ordinary imports. It supplies no
ellipticity certificate, stable time step or guarantee outside the verified
state range. The fit uses synthetic labels and provides no physical
calibration or deployment approval.

## Reproduce

Use the installed solver dependencies plus the existing optional `ml`
extra. The driver (`verify_device_energy.py`)
uses seeded inputs. The tests (`test_device_energy.py`) also
check strided input pointers, absence of host conversions, mixed derivatives,
invalid trials and retry.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH=src:. AGENTFEM_TELEMETRY=off
python -m validation.portability.verify_device_energy --device cpu
python -m pytest -q tests/test_device_energy.py
```

Use `--device cuda` for a separate NVIDIA qualification. An unavailable CUDA
provider fails explicitly. These figures use PyTorch 2.13.0 on macOS arm64. See the
[separate single-GPU run](gpu_phase2.md) for CUDA evidence. Against scalar physical references, the matrix alone had maximum
absolute energy and PK1 errors of 8.44e-15 and 1.78e-14. The following
maximum absolute errors use 64 independent deformation gradients, plus two
Tet4 elements for the assembly checks.

| Comparison | Log-cosh | Supplied 3→5→4→1 MLP |
| --- | ---: | ---: |
| Energy against independent invariants and network | 8.66e-15 | 8.66e-15 |
| PK1 contraction against centered energy differences | 2.57e-9 | 2.58e-9 |
| Tangent action against centered differences of PK1 | 4.84e-9 | 4.51e-9 |
| Rotated energy | 7.55e-15 | 7.55e-15 |
| Rotated PK1 | 3.74e-14 | 3.56e-14 |
| Rotated tangent action | 7.11e-14 | 7.82e-14 |
| Major symmetry | 4.27e-14 | 4.27e-14 |
| Assembled gradient against integrated energy derivative | 8.89e-16 | 4.45e-16 |
| Assembled action against integrated energy Hessian action | 4.45e-15 | 7.11e-15 |

The maximum absolute derivative of the squared assembled force with respect
to a network parameter was 0.240 for log-cosh and 0.567 for the supplied
MLP. The log-cosh training target adds `0.12 mu x1²`
to the matrix energy with its analytical PK1. Adam used 128 training points,
six hidden units and 100 updates. On 64 held-out points the sum of mean
squared energy and PK1 errors fell from 0.004951 to 0.00001268, or 0.256%
of its initial value. The acceptance threshold was 5%.
