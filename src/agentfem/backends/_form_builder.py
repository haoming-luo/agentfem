# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit builder host only. Never invoked by form lookup or installation."""

import hashlib
from pathlib import Path
import shutil

import dolfinx
import numpy as np


def _compile(batch, options):
    """Derive export names from the input order, never from directory order."""
    import ffcx.codegeneration.jit
    import ffcx.naming

    objects = list(batch.values())
    expressions = isinstance(objects[0], tuple)
    compile_batch = (ffcx.codegeneration.jit.compile_expressions if expressions
                     else ffcx.codegeneration.jit.compile_forms)
    _, module, _ = compile_batch(  # jit-only: explicit pack builder, never called by the runtime binder
        objects, options=ffcx.get_options({"scalar_type": np.float64}), **options)
    symbols = [
        ffcx.naming.expression_name(expr, module.__name__) if expressions
        else ffcx.naming.form_name(expr, index, module.__name__)
        for index, expr in enumerate(objects)
    ]
    exports = {s for s in dir(module.lib) if s.startswith(("form_", "expression_"))}
    if len(exports) != len(batch) or set(symbols) != exports:
        raise RuntimeError(f"AFM-FORM-PACK: unexpected exports in {module.__name__}.")
    for expr, symbol in zip(objects, symbols, strict=True):
        kernel = getattr(module.lib, symbol)
        if expressions:
            points = np.ascontiguousarray(expr[1], dtype=np.float64)
            shape = (kernel.num_points, kernel.entity_dimension)
            if shape != points.shape or bytes(module.ffi.buffer(kernel.points, points.nbytes)) != points.tobytes():
                raise RuntimeError(f"AFM-FORM-PACK: wrong evaluation points for {symbol}.")
        elif module.ffi.string(kernel.signature).decode() != expr.signature():
            raise RuntimeError(f"AFM-FORM-PACK: wrong signature for {symbol}.")
    return module, symbols


def compile_batches(batches, destination, cache):
    entries = {}
    options = dolfinx.jit.get_options({"cache_dir": cache})
    for batch in batches:
        module, symbols = _compile(batch, options)
        binary = Path(shutil.copy(module.__file__, destination))
        digest = hashlib.sha256(binary.read_bytes()).hexdigest()
        for key, symbol in zip(batch, symbols, strict=True):
            entries[key] = {"module": module.__name__, "symbol": symbol, "sha256": digest}
    return entries
