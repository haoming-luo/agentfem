"""The release screen reports possible changes without rewriting user code."""
from tools.audit_public_surface import compare


def test_api_diff_separates_additions_from_changes_and_opaque_calls():
    old = {"modules": ["models", "gone"], "calls": {
        "models.A": {"parameters": [{"default": 1}]},
        "gone.call": {},
        "models.Error": None,
    }}
    current = {"modules": ["models"], "calls": {
        "models.A": {"parameters": [{"default": 2}]},
        "models.B": {},
        "models.Error": None,
    }}
    assert compare(old, current) == {
        "removed_modules": ["gone"], "removed": ["gone.call"],
        "changed": ["models.A"], "added": ["models.B"],
    }
