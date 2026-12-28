# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Validate native operator metadata and files without loading a solver or binary."""

import hashlib
import json
import re


class UnsupportedForm(ValueError):
    """Preserve a machine-readable refusal without falling back to compilation."""

    agentfem_code = "AFM-FORM-UNSUPPORTED"

    def __init__(self, reason):
        super().__init__(f"{self.agentfem_code}: {reason} Run this project on a JIT-enabled target.")


def binding_digest(forms, groups):
    """Include capability membership even when several groups share a kernel."""
    data = json.dumps({"forms": forms, "groups": groups}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def index_bindings(record, *, scopes=None):
    """Validate the physical lookups and index all exports by shared library."""
    forms = record.get("forms")
    groups = record.get("groups")
    if (not isinstance(forms, dict) or not isinstance(groups, dict) or not groups
            or (scopes is not None and groups.keys() != set(scopes))
            or not all(isinstance(keys, list) and keys and all(isinstance(k, str) for k in keys)
                       and keys == sorted(set(keys)) for keys in groups.values())
            or set().union(*groups.values()) != forms.keys()):
        raise RuntimeError("AFM-FORM-PACK: incomplete installed forms.")

    exports = {}
    hashes = {}
    for key, entry in forms.items():
        kind = "expression" if key.startswith("expression:") else "form"
        name = entry.get("module") if isinstance(entry, dict) else None
        if not isinstance(name, str) or not re.fullmatch(rf"libffcx_{kind}s_[0-9a-f]+", name):
            raise RuntimeError("AFM-FORM-PACK: invalid extension name.")
        symbol = entry.get("symbol")
        if not isinstance(symbol, str) or not symbol.startswith(kind + "_"):
            raise RuntimeError("AFM-FORM-PACK: invalid kernel symbol.")
        digest = entry.get("sha256")
        if (not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
                or hashes.setdefault(name, digest) != digest):
            raise RuntimeError("AFM-FORM-INTEGRITY: inconsistent binary digest.")
        table = exports.setdefault(name, {})
        if symbol in table:
            raise RuntimeError("AFM-FORM-PACK: duplicate kernel symbol.")
        table[symbol] = key
    # Original packs have one symbol per binary and no binding digest.
    if ("bindings_sha256" in record or len(exports) != len(forms)) and (
        record.get("bindings_sha256") != binding_digest(forms, groups)
    ):
        raise RuntimeError("AFM-FORM-INTEGRITY: kernel bindings changed.")
    modules = {name: (hashes[name], tuple(sorted(table.items()))) for name, table in exports.items()}
    return forms, modules


def checked_binary(root, name, suffix, digest):
    """Verify one install-owned binary, including on a foreign-platform audit."""
    binary = root / (name + suffix)
    if binary.parent != root or binary.resolve() != binary or not binary.is_file() or (
        hashlib.sha256(binary.read_bytes()).hexdigest() != digest
    ):
        raise RuntimeError("AFM-FORM-INTEGRITY: reinstall the precompiled forms.")
    return binary
