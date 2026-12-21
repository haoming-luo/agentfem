# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Per-session state defaults, independent of the Trame server and VTK scene."""

from ._viewer_export import PRESETS, palette_items


def set_viewer_source(state, directory, path, selected):
    """Distinguish runs that publish identically named field files."""
    state.loaded_source = str(path.relative_to(directory.root)) if path else ""
    state.result_name = path.name if path else "Open a local result"
    if path and selected.name == "result.json":
        state.result_name = f"{selected.parent.name} / {path.name}"


def initialize_viewer_state(
    state, info, *, selection, directory, path, selected, reference_geometry, displacement
) -> None:
    """Create fresh controls and file selections for one local viewer session."""

    state.frame = info["frame"]
    state.field = selection
    state.scale = 1.
    state.edges = False
    state.error = ""
    state.legend_title = ""
    state.legend_ticks = []
    state.legend_gradient = ""
    state.legend_color = "#263444"
    state.field_items = [{"title": "Solid color", "value": -1}]
    state.quantity = -1
    state.quantity_items = [{"title": "Solid color", "value": -1}]
    state.component_items = []
    state.browse_root = str(directory.root)
    state.coordinate = ""
    state.station_label = ""
    state.time_label = ""
    state.source_status = ""
    state.frame_count = info["frame_count"]
    set_viewer_source(state, directory, path, selected)
    state.folder = "."
    state.file_items = directory.entries()
    state.file_selection = None
    state.project_items = directory.projects()
    state.project_selection = None
    state.run_items = []
    state.run_selection = None
    if any(item['value'] == '.' for item in state.project_items):
        state.project_selection = '.'
        state.run_items = directory.runs('.')
        if path is not None:
            state.run_selection = next((item['value'] for item in state.run_items
                                        if path.is_relative_to(directory.resolve(item['value']))), None)
    state.playing = False
    state.smooth = False
    state.smooth_available = False
    state.blend = 0.
    state.playback_duration = 3.
    state.scale_status = ""
    state.scale_busy = False
    state.details = False
    state.fixed_range = True
    state.color_mode = "sequential"
    state.range_min = 0.
    state.range_max = 1.
    state.range_busy = False
    state.range_progress = 0
    state.range_notice = ""
    state.range_min_draft = "0"
    state.range_max_draft = "1"
    state.mesh_summary = ""
    state.reference_geometry = bool(reference_geometry)
    state.current_coordinates = False
    state.displacement_field = displacement
    state.displacement_items = []
    state.preset = "scientific"
    state.palette = PRESETS["scientific"]["cmap"]
    state.palette_items = palette_items("sequential")
    state.open_panel = path is None
    state.session_panel = False
    state.playback_panel = False
    state.settings_panel = False
    state.views_panel = False
    state.view_notice = ""
    state.removed_view = None
    state.export_step = 1
    state.export_mode = "image"
    state.export_resolution = "1080p"
    state.export_framing = "current"
    state.camera_motion = "turntable"
    state.axis_request = None
    state.show_path = False
    state.folder_filter = ""
    state.picker_busy = False
    state.new_project_url = ""
    state.path_input = ""
    state.advanced = False
    state.figure_title = ""
    state.field_unit = ""
    state.cell_smoothing = True
    state.smoothing_method = 'average'
    state.cell_selected = False
    state.smoothing_region = ""
    state.smoothing_regions = []
    state.part_field, state.hidden_parts, state.part_ids = "", [], []
    state.clip_axis, state.clip_at = "", 0.
    state.time_unit = ""
    state.transparent = False
    state.export_busy = False
    state.export_panel = False
    state.export_progress = ""
    state.export_image = ""
    state.export_video = ""
    state.export_record = ""
    state.closed = False
    state.close_confirmation = False
    state.view_selection = None
    state.view_items = []


__all__ = ()
