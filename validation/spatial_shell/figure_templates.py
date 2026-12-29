# SPDX-FileCopyrightText: 2026 Haoming Luo and AgentFEM contributors
# SPDX-License-Identifier: Apache-2.0
"""Reusable static scientific panels. Callers supply data, labels, units and provenance."""
import numpy as np

INK, PANEL, TEXT, MUTED = "#091729", "#11253d", "#f0f6ff", "#a9bed4"
CYAN, GOLD, BLUE = "#43e1c4", "#ffb664", "#81adff"


def canvas(title, series, caption):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(12, 6.75), facecolor=INK)
    fig.text(.06, .90, "AgentFEM", fontsize=17, fontweight="bold", color=CYAN)
    fig.text(.94, .90, series, fontsize=12, color=MUTED, ha="right")
    fig.text(.06, .776, title, fontsize=26, fontweight="bold", color=TEXT)
    fig.text(.06, .047, caption, fontsize=11, color=MUTED)
    return fig


def axes(fig, *, xlabel, ylabel):
    ax = fig.add_axes([.131, .219, .788, .46], facecolor=INK)
    ax.tick_params(colors=MUTED, labelsize=12, length=0, pad=10)
    ax.spines[:].set_visible(False)
    ax.set_xlabel(xlabel, color=TEXT, fontsize=13, labelpad=9)
    ax.set_ylabel(ylabel, color=TEXT, fontsize=13, labelpad=12)
    ax.grid(color=MUTED, alpha=.19, lw=.8)
    return ax


def traces(fig, x, curves, *, xlabel, ylabel, equal=False):
    """Unsmoothed, common-axis curves. Use equal aspect for section profiles."""
    ax = axes(fig, xlabel=xlabel, ylabel=ylabel)
    if not curves or len(curves) > 3:
        raise ValueError("Supply one to three aligned curves")
    for (name, y), color in zip(curves.items(), (CYAN, GOLD, BLUE)):
        if not np.isfinite(np.array([x, y])).all() or len(y) < 2:
            raise ValueError("Expected at least two finite samples per curve")
        ax.plot(x, y, lw=2.4, label=name, color=color)
    ax.legend(loc="best", facecolor=PANEL, edgecolor="none", labelcolor=TEXT, fontsize=11)
    if equal:
        ax.set_aspect("equal", adjustable="box")
    return ax


def intervals(fig, records, unit):
    """Independent numeric scales per row. Keep outliers visible and print all endpoints."""
    if not 1 <= len(records) <= 4:
        raise ValueError("Supply one to four measurements per panel")
    fig.text(.06, .688, "GAUGE", fontsize=11, color=MUTED)
    fig.text(.30, .688, f"EXPERIMENTAL RANGE   /   {unit}", fontsize=11, color=MUTED)
    fig.text(.76, .688, f"MODEL   /   {unit}", fontsize=11, color=MUTED)
    fig.text(.94, .688, "CHECK", fontsize=11, color=MUTED, ha="right")
    height = .52 / len(records)
    for i, (name, low, high, value) in enumerate(records):
        if not np.isfinite([low, high, value]).all() or low >= high:
            raise ValueError("Expected finite measurements and increasing limits")
        y = .66-(i+1)*height
        ok = low <= value <= high
        color = CYAN if ok else GOLD
        ax = fig.add_axes([.30, y, .39, height])
        span = max(high, value)-min(low, value)
        ax.set_xlim(min(low, value)-.08*span, max(high, value)+.08*span)
        ax.set_ylim(0., 1.)
        ax.axis("off")
        ax.axhline(.62, color=PANEL, lw=11)
        ax.plot([low, high], [.62, .62], color=MUTED, lw=8, solid_capstyle="butt")
        ax.plot(value, .62, "o", markeredgecolor=INK, markeredgewidth=2, ms=15, color=color)
        for v in (low, high):
            ax.text(v, .22, f"{v:.2f}", ha="center", color=MUTED, fontsize=12)
        for left, text, size, col, align in [
                (.06, name, 16, TEXT, "left"), (.76, f"{value:.3f}", 17, color, "left"),
                (.94, "IN" if ok else "OUT", 12, color, "right")]:
            fig.text(left, y+.62*height, text, fontsize=size, color=col,
                     ha=align, va="center", fontweight="bold")



def _raster(vertices, cells, values, width=1600, height=820):
    """Orthographic projection in camera coordinates, higher Z nearer. Split quads at the centroid."""
    low = vertices[:, :2].min(axis=0)
    high = vertices[:, :2].max(axis=0)
    if min(high-low) <= 0.:
        raise ValueError("Empty projection")
    scale = min((np.array([width, height])-4)/(high-low))
    points = vertices.copy()
    points[:, :2] = (points[:, :2]-.5*(low+high))*scale + .5*np.array([width, height])
    depth = np.full((height, width), -np.inf)
    field = np.full_like(depth, np.nan)
    for poly, value in zip(points[cells], values, strict=True):
        c = poly.mean(axis=0)
        for i, a in enumerate(poly):
            b = poly[i-1]
            u, v = a-c, b-c
            det = u[0]*v[1]-v[0]*u[1]
            if abs(det) < 1.e-12:
                continue
            tri = np.array([a[:2], b[:2], c[:2]])
            x0, y0 = np.ceil(tri.min(axis=0)).astype(int)
            x1, y1 = np.floor(tri.max(axis=0)).astype(int)+1
            tile = np.s_[y0:y1, x0:x1]
            y, x = np.ogrid[tile]
            w1 = ((x-c[0])*v[1]-(y-c[1])*v[0])/det
            w2 = ((y-c[1])*u[0]-(x-c[0])*u[1])/det
            z = c[2]+w1*u[2]+w2*v[2]
            inside = (np.minimum(w1,w2) >= -1.e-10) & (w1+w2 <= 1.+1.e-10)
            visible = inside & (z > depth[tile])
            depth[tile][visible] = z[visible]
            field[tile][visible] = value
    return field


def mesh_map(fig, xyz, cells, values, *, label, limits, azimuth=30., elevation=32.):
    """Opaque, two-sided, unlit cell map with a fixed range and orthographic depth test."""
    lo, hi = limits
    xyz, cells, values = np.asarray(xyz, float), np.asarray(cells), np.asarray(values)
    if not (xyz.ndim == 2 and xyz.shape[1] == 3 and cells.ndim == 2 and cells.shape[1] in (3,4)
            and np.issubdtype(cells.dtype,np.integer) and cells.size and cells.min() >= 0
            and cells.max() < len(xyz) and values.shape == (len(cells),) and np.isfinite(values).all()
            and np.isfinite(xyz).all() and lo < hi and lo <= min(values) <= max(values) <= hi):
        raise ValueError("Check field association, finite geometry and colour limits")
    a, b = np.deg2rad([azimuth, elevation])
    right = np.array([-np.sin(a), np.cos(a), 0.])
    view = np.array([np.cos(b)*np.cos(a), np.cos(b)*np.sin(a), np.sin(b)])
    image = _raster(xyz @ np.column_stack((right, np.cross(view, right), view)), cells, values)
    ax = fig.add_axes([.058, .128, .677, .57], facecolor=INK)
    ax.axis("off")
    layer = ax.imshow(image, origin="lower", interpolation="nearest", cmap="viridis", vmin=lo, vmax=hi)
    cax = fig.add_axes([.77, .19, .016, .44])
    cb = fig.colorbar(layer, cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=TEXT, labelsize=12)
    cb.set_label(label, color=TEXT, size=13, labelpad=10)
