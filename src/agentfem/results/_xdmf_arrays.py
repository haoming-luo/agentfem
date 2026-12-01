# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Explicit tuple/matrix dimensions for portable XDMF field arrays."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def visualization_values(values, value_shape):
    """Separate mesh tuples from arbitrary state components; no numerical change."""
    array = np.asarray(values)
    shape = tuple(value_shape)
    if not shape or int(np.prod(shape)) == 1:
        return array.reshape(-1)
    if shape == (2,) and array.shape[1] == 2:
        return np.pad(array, ((0, 0), (0, 1)))
    if shape in {(2,), (3,), (3, 3)}:
        return array
    matrix_shape = shape if len(shape) == 2 else (1, int(np.prod(shape)))
    return array.reshape((array.shape[0], *matrix_shape))


def normalize_legacy_matrices(source, destination):
    """Return a read-only temporary index for legacy (tuple, component) matrices."""
    import h5py

    source = Path(source).resolve()
    tree = ET.parse(source)
    changed = False
    for attribute in tree.findall('.//Attribute'):
        if attribute.get('AttributeType', '').lower() != 'matrix':
            continue
        item = attribute.find('DataItem')
        if item is None:
            continue
        dimensions = tuple(int(x) for x in item.get('Dimensions', '').split())
        if len(dimensions) != 2:
            continue
        if min(dimensions) <= 0 or item.get('Format', '').upper() != 'HDF' or len(item):
            raise ValueError('Legacy Matrix fields require a direct HDF array with positive dimensions.')
        filename, key = (item.text or '').strip().rsplit(':', 1)
        with h5py.File(source.parent / filename, 'r') as handle:
            if handle[key].shape != dimensions:
                raise ValueError('Legacy Matrix dimensions disagree with the saved HDF array.')
        item.set('Dimensions', f'{dimensions[0]} 1 {dimensions[1]}')
        changed = True
    if not changed:
        return source
    # The temporary index is elsewhere; heavy arrays stay in their original files.
    for item in tree.iter('DataItem'):
        if item.get('Format', '').upper() == 'HDF':
            filename, key = (item.text or '').strip().rsplit(':', 1)
            item.text = f'{(source.parent / filename).resolve()}:{key}'
    tree.write(destination, encoding='utf-8', xml_declaration=True)
    return Path(destination)
