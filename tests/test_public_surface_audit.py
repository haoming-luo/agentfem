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


def test_optional_keyword_report_cannot_hide_a_changed_or_removed_argument():
    old = {"name": "scale", "kind": "keyword_only", "required": False, "default": 1}
    extra = {**old, "name": "batch"}
    def record(*args):
        return {"modules": ["m"], "calls": {"m.f": {"parameters": list(args)}}}
    baseline = record(old)
    report = compare(baseline, record(extra, old))
    assert report["changed"] == ["m.f"]
    assert report["optional_keywords_only"] == {"m.f": ["batch"]}
    for current in (record(extra), record({**old, "default": 2}, extra),
                    record(old, {**extra, "required": True}),
                    record(old, {**extra, "name": "_executor"}),
                    record(old, {**extra, "kind": "positional_or_keyword"})):
        assert "optional_keywords_only" not in compare(baseline, current)
