"""Tests for Plotter core plotting methods and layouts."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from general_plot import Plotter, configure_style


def test_plotting_primitives():
    """Core 1D plotting functions render onto axes."""
    fig, axes   = Plotter.get_subplots(2, 2)
    x           = np.linspace(0, 10, 50)
    y           = np.sin(x)

    Plotter.plot(axes[0], x, y, color="C0", label="Sin")
    Plotter.scatter(axes[1], x, y, s=10, color="C1")
    Plotter.errorbar(axes[2], x[:10], y[:10], yerr=0.1, color="C2")
    Plotter.semilogy(axes[3], x, np.exp(x / 5), color="C3")

    assert len(axes[0].get_lines()) == 1
    assert len(axes[1].collections) == 1
    assert axes[3].get_yscale() == "log"

    plt.close(fig)


def test_set_ax_params_and_power_law_guide():
    """Axis styling and log-log power-law guides render correctly."""
    fig, axes   = Plotter.get_subplots(1, 1)
    ax          = axes[0]

    Plotter.set_ax_params(
        ax,
        xlabel="Time (s)",
        ylabel="Amplitude",
        title="Oscillator",
        xlim=(0, 10),
        ylim=(-1.5, 1.5),
        grid=True,
    )
    assert ax.get_xlabel() == "Time (s)"
    assert ax.get_xlim() == (0.0, 10.0)

    ax.set_xscale("log")
    ax.set_yscale("log")
    line    = Plotter.power_law_guide(ax, x_range=(1.0, 10.0), exponent=-2.0, anchor=(1.0, 10.0))
    assert line is not None
    assert len(ax.get_lines()) == 1

    plt.close(fig)


def test_colorbar_and_grid_builder():
    """add_colorbar links to the axes; GridBuilder lays out multi-row panels."""
    fig, axes   = Plotter.get_subplots(1, 1)
    im          = axes[0].imshow(np.random.rand(10, 10), cmap="viridis")
    cbar, cax   = Plotter.add_colorbar(fig, pos=[0.92, 0.15, 0.02, 0.7], mappable=im, label="Intensity")
    assert cbar.ax is cax
    plt.close(fig)

    builder     = Plotter.GridBuilder(figsize=(8, 6))
    builder.add_row(ncols=1, height_ratio=1.0)
    builder.add_row(ncols=2, height_ratio=2.0)
    fig, axes   = builder.build()
    assert len(axes) == 2
    assert len(axes[1]) == 2
    plt.close(fig)


def test_save_fig(tmp_path):
    """save_fig writes one file, or one per format, and can format log axes first."""
    fig, axes   = Plotter.get_subplots(1, 1)
    Plotter.plot(axes[0], [1, 2, 3], [4, 5, 6])
    Plotter.save_fig(str(tmp_path), "out.pdf", format="pdf")
    assert (tmp_path / "out.pdf").exists()

    paths = Plotter.save_fig(tmp_path, "both.pdf", format=("png", "pdf"), fig=fig)
    assert paths == [tmp_path / "both.png", tmp_path / "both.pdf"]
    assert all(path.exists() for path in paths)

    # Regression: a dot inside the name is not a suffix ("+0.35" was cut to "+0").
    paths = Plotter.save_fig(tmp_path, "case_+0.35", format=("png", "pdf"), fig=fig)
    assert paths == [tmp_path / "case_+0.35.png", tmp_path / "case_+0.35.pdf"]

    Plotter.semilogy(axes[0], [1.0, 2.0, 3.0], [1e-3, 2e-3, 3e-3])
    axes[0].set_ylim(1e-3, 3e-3)
    Plotter.save_fig(tmp_path, "log.png", format="png", fig=fig, log_ticks=True)
    assert len(axes[0].get_yticks()) <= 5
    plt.close(fig)


def test_figure_legend_collects_unique_labels():
    """figure_legend puts one legend on the figure and drops repeated labels."""
    fig, axes = Plotter.get_subplots(1, 2)
    for index, ax in enumerate(axes):
        Plotter.plot(ax, [0, 1], [0, 1], label="same")
        Plotter.plot(ax, [0, 1], [1, 2], label=("left", "right")[index])
    legend = Plotter.figure_legend(fig, axes)
    assert [text.get_text() for text in legend.get_texts()] == ["same", "left", "right"]
    plt.close(fig)


def test_set_legend_outside_anchors_right_of_the_axis():
    """outside=True puts the legend at the right edge unless the caller gives an anchor."""
    fig, ax = Plotter.get_subplots(1, 1, single_if_1=True)
    Plotter.plot(ax, [0, 1], [0, 1], label="line")
    legend = Plotter.set_legend(ax, outside=True)
    assert np.allclose(legend.get_bbox_to_anchor()._bbox.bounds[:2], (1.02, 1.0))
    moved = Plotter.set_legend(ax, outside=True, bbox_to_anchor=(1.1, 0.5))
    assert np.allclose(moved.get_bbox_to_anchor()._bbox.bounds[:2], (1.1, 0.5))
    plt.close(fig)


def test_default_color_auto_cycles():
    """Curve primitives default to None color so matplotlib advances the cycle."""
    fig, axes   = Plotter.get_subplots(1, 1)
    ax          = axes[0]
    x           = np.linspace(0, 1, 10)

    Plotter.plot(ax, x, x)
    Plotter.plot(ax, x, x**2)
    Plotter.plot(ax, x, x**3, color="C0")

    colors  = [line.get_color() for line in ax.get_lines()]
    assert len(colors) == 3
    assert colors[0] != colors[1], "plot() should auto-advance the color cycle"
    assert colors[2] == "C0", "explicit color='C0' must be honored"

    fig2, axes2  = Plotter.get_subplots(1, 1)
    ax2          = axes2[0]
    Plotter.scatter(ax2, x, x)
    Plotter.scatter(ax2, x, x**2, c="C1")
    assert ax2.collections[0].get_facecolor() is not None
    assert np.allclose(np.asarray(ax2.collections[1].get_facecolor())[0], Plotter.to_rgba("C1")[:4])

    plt.close(fig)
    plt.close(fig2)


def test_maxelems_thins_curves_and_errorbars():
    """maxelems caps the number of drawn samples, keeping arrays aligned."""
    fig, axes   = Plotter.get_subplots(1, 1)
    ax          = axes[0]
    x           = np.linspace(0, 10, 1000)
    y           = np.sin(x)

    Plotter.plot(ax, x, y, maxelems=50)
    lines       = ax.get_lines()
    assert len(lines[-1].get_xdata()) == 50
    assert len(lines[-1].get_ydata()) == 50

    Plotter.semilogy(ax, x, np.exp(x / 10), maxelems=30)
    assert len(ax.get_lines()[-1].get_xdata()) == 30

    Plotter.loglog(ax, np.geomspace(1, 1000, 500), np.geomspace(1, 100, 500), maxelems=25)
    assert len(ax.get_lines()[-1].get_xdata()) == 25

    # errorbars thin their arrays, including asymmetric (2, N) errors
    Plotter.errorbar(
        ax, x[:200], y[:200],
        yerr=np.vstack([np.full(200, 0.1), np.full(200, 0.2)]),
        maxelems=40,
    )
    n_pts   = len(ax.get_lines()[-1].get_xdata())
    assert 0 < n_pts <= 40

    # without maxelems nothing is thinned
    Plotter.plot(ax, x, y)
    assert len(ax.get_lines()[-1].get_xdata()) == 1000

    plt.close(fig)


# ---------------------------------------------
#! EOF
# ---------------------------------------------


def test_tick_style_shared_between_axes_and_colorbar():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from general_plot import Plotter
    fig, ax = plt.subplots()
    mesh    = Plotter.pcolormesh(ax, np.arange(4), np.arange(3), np.random.rand(3, 4), scale="linear")
    Plotter.set_ax_params(ax)
    cbar, _ = Plotter.add_colorbar(fig, [0.9, 0.1, 0.02, 0.8], mappable=mesh)
    tx, tc  = ax.xaxis.get_major_ticks()[0].tick1line, cbar.ax.yaxis.get_major_ticks()[0].tick2line
    assert tx.get_markersize() == tc.get_markersize() == Plotter.TICK_LENGTH_MAJOR
    assert tx.get_markeredgewidth() == tc.get_markeredgewidth() == Plotter.TICK_WIDTH
    plt.close(fig)


def test_pcolormesh_band_bar_smoke():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from general_plot import Plotter
    fig, ax = plt.subplots()
    z       = np.random.rand(5, 7) + 0.1
    mesh    = Plotter.pcolormesh(ax, np.arange(7), np.linspace(0, 1, 5), z, scale="log")
    assert mesh.get_array().shape == z.shape and mesh.norm.vmin > 0
    Plotter.band(ax, np.arange(7), np.random.rand(20, 7))
    Plotter.bar(ax, [1, 2, 3], [0.5, 0.2, 0.1], log=True)
    plt.close(fig)


def test_add_colorbar_convenience_sizes():
    """Scalar label and tick sizes replace the nested dicts; an explicit dict entry wins."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from general_plot import Plotter
    fig, ax   = plt.subplots()
    mesh      = ax.pcolormesh(np.random.rand(3, 3))
    _, cax    = Plotter.add_colorbar(fig, ax=ax, mappable=mesh, orientation="horizontal", label=r"$C$",
                                     labelsize=9, labelpad=5, labelsize_tick=6, tick_pad=2, tick_length=3)
    tick      = cax.xaxis.majorTicks[0]
    assert cax.xaxis.label.get_fontsize() == 9
    assert cax.xaxis.labelpad == 5
    assert tick.label1.get_fontsize() == 6
    assert tick.get_pad() == 2
    assert tick.tick1line.get_markersize() == 3

    _, cax    = Plotter.add_colorbar(fig, ax=ax, mappable=mesh, orientation="horizontal", label="x",
                                     labelsize=9, labelsize_tick=6, label_kwargs={"fontsize": 11}, tick_params={"labelsize": 7})
    assert cax.xaxis.label.get_fontsize() == 11
    assert cax.xaxis.majorTicks[0].label1.get_fontsize() == 7
    plt.close(fig)


def test_add_colorbar_placement_and_mappable_forms():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    from general_plot import Plotter
    fig, axs = plt.subplots(1, 2)
    norm     = mcolors.LogNorm(1e-3, 1)
    c1, _    = Plotter.add_colorbar(fig, ax=axs, mappable=norm, cmap="Blues", label="a")          # norm only, next to axes
    c2, cax  = Plotter.add_colorbar(fig, [0.95, 0.1, 0.02, 0.8], norm=norm)                       # norm kwarg, explicit position
    c3, _    = Plotter.add_colorbar(fig, ax=axs[0], mappable=np.random.rand(3, 3))                # array
    assert c1.norm is norm and c2.ax is cax
    try:
        Plotter.add_colorbar(fig, mappable=norm)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError without pos and ax")
    plt.close(fig)


def test_set_ticks_keeps_the_limits():
    """A tick (or a replaced label) outside the view must not widen it; the autoscale state is kept."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from general_plot import Plotter
    fig, ax = plt.subplots()
    ax.set_ylim(-2.6, -2.0)
    Plotter.set_ticks(ax, 'y', replace={-1.3: "E/N"})
    assert ax.get_ylim() == (-2.6, -2.0)
    Plotter.set_ticks(ax, 'y', [-2.5, -1.0, 3.0])
    assert ax.get_ylim() == (-2.6, -2.0)
    fig2, ax2 = plt.subplots()
    ax2.plot([0, 1], [0, 1])
    Plotter.set_ticks(ax2, 'x', [0.0, 0.5])
    assert ax2.get_autoscalex_on()
    plt.close(fig)
    plt.close(fig2)


def test_set_ticks_every_replace_hide():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from general_plot import Plotter
    fig, ax = plt.subplots()
    ax.set_xlim(0, 0.5)
    t, lab = Plotter.set_ticks(ax, 'x', step=0.1, every=2, replace={0.4: "x"})
    assert np.allclose(t, np.arange(6) * 0.1) and lab == ["0", "", "0.2", "", "x", ""]
    _, lab = Plotter.set_ticks(ax, 'x', [0, .1, .2], hide=[.1], replace={0.2: "z"})
    assert lab == ["0", "", "z"]
    Plotter.set_ax_params(ax, xtick_opts=dict(step=0.25), xlabel="a", xlabel_coords=(0.5, -0.1))
    assert [l.get_text() for l in ax.get_xticklabels()] == ["0", "0.25", "0.5"]
    assert ax.xaxis.get_label().get_position()[1] == -0.1
    plt.close(fig)


def test_colormap_result_feeds_colorbar_and_pcolormesh():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from general_plot import Plotter
    cm          = Plotter.get_colormap(vmin=1e-3, vmax=1, cmap="Blues", scale="log")
    getcolor, colors, norm = cm                                            # unpacking is unchanged
    assert len(cm) == 3 and cm(0.1) == getcolor(0.1)
    fig, ax = plt.subplots()
    mesh    = Plotter.pcolormesh(ax, np.arange(3), np.arange(2), np.full((2, 3), 0.1), cmap=cm)
    assert mesh.norm is norm
    cbar, _ = Plotter.add_colorbar(fig, ax=ax, mappable=cm)
    assert cbar.norm is norm
    plt.close(fig)


def test_letter_density_inset_log_grid():
    import warnings
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from general_plot import Plotter
    fig, axs = Plotter.get_subplots(1, 2, sizex=6, sizey=3, constrained_layout=True)
    Plotter.label_panels(axs, ["A", "B"])
    assert axs[0].texts[0].get_text() == "(a) A" and axs[1].texts[0].get_text() == "(b) B"
    dens, c = Plotter.density_2d(np.random.rand(5, 100), np.linspace(0, 1, 11))
    assert dens.shape == (10, 5) and np.allclose(dens.sum(axis=0), 1) and len(c) == 10
    ins = Plotter.get_inset(axs[0], [0.5, 0.5, 0.4, 0.4])
    assert ins.get_position().width < axs[0].get_position().width
    Plotter.set_ax_params(axs[1], yscale="log", ylim=(1e-8, 1e4), ydecade_step=4, grid=dict(axis="y", style=":"))
    assert len(axs[1].get_yticks()) >= 3
    fig2, ax2 = plt.subplots(layout="tight")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        Plotter.add_colorbar(fig2, ax=ax2, norm=matplotlib.colors.Normalize(0, 1))
    assert any("tight_layout" in str(x.message) for x in w)
    plt.close("all")



def test_set_ax_params_keeps_the_font_sizes_given_to_get_inset():
    """Regression: set_ax_params reset an inset to the style sizes minus 2.5 pt, so get_inset(fontsize=...) had no effect."""
    configure_style(font_size=8)
    fig, ax = plt.subplots()
    inset   = Plotter.get_inset(ax, position=[0.1, 0.1, 0.4, 0.4], fontsize=7, labelsize_tick=6)
    inset.plot([1, 10], [1, 2])
    Plotter.set_ax_params(inset, xscale="log", ylabel="m")
    fig.canvas.draw()
    assert inset.yaxis.label.get_size() == 7
    assert inset.xaxis.get_ticklabels()[0].get_size() == 6

def test_get_inset_background_style():
    """The inset background accepts an explicit face color and opacity."""
    fig, ax = Plotter.get_subplots(1, 1)
    ins     = Plotter.get_inset(ax, [0.5, 0.5, 0.4, 0.4], facecolor="red", facealpha=0.25)
    assert ins.get_facecolor()[:3] == (1.0, 0.0, 0.0)
    assert ins.patch.get_alpha() == 0.25
    plt.close(fig)


def test_set_ax_params_keeps_unset_properties():
    """A later call changes only what it names: grid, tick size, spines, log formatter and minor locator survive."""
    fig, ax = plt.subplots()
    Plotter.set_ax_params(ax, yscale="log", tick_length_major=7, spine_width=2.0, grid=True)
    fmt, loc = ax.yaxis.get_major_formatter(), ax.yaxis.get_minor_locator()

    Plotter.set_ax_params(ax, xlabel="a")
    assert ax.xaxis._major_tick_kw["grid_alpha"] == 0.3 and ax.xaxis.get_gridlines()[0].get_visible()
    assert ax.xaxis.get_major_ticks()[0].tick1line.get_markersize() == 7
    assert all(sp.get_linewidth() == 2.0 for sp in ax.spines.values())
    assert ax.yaxis.get_major_formatter() is fmt and ax.yaxis.get_minor_locator() is loc

    Plotter.set_ax_params(ax, grid=False, which="y", spine_color="red")
    assert not ax.yaxis.get_gridlines()[0].get_visible()
    assert ax.spines["left"].get_edgecolor()[:3] == (1.0, 0.0, 0.0) and ax.spines["left"].get_linewidth() == 2.0
    plt.close(fig)


def test_helpers_keep_unset_properties():
    """Tick, label, spine and axis helpers change only what they are asked to."""
    fig, ax = plt.subplots()
    ax.set_xlabel("x", fontsize=17)
    Plotter.set_xlabel(ax, "y")
    assert ax.xaxis.get_label().get_fontsize() == 17

    Plotter.set_tickparams(ax, maj_tick_l=9, direction="out")                   # direction passed twice used to raise
    Plotter.set_tickparams(ax, labelsize=7)
    t = ax.xaxis.get_major_ticks()[0]
    assert t.tick1line.get_markersize() == 9 and ax.xaxis._major_tick_kw["tickdir"] == "out"

    Plotter.unset_ticks(ax, xticks=True)
    Plotter.configure_axes(ax, xlabel="a")                                      # tick labels stay hidden
    assert not ax.xaxis.get_major_ticks()[0].label1.get_visible()

    Plotter.unset_spines(ax, left=True)
    Plotter.unset_spines(ax, top=True)
    assert not ax.spines["left"].get_visible() and not ax.spines["top"].get_visible()
    plt.close(fig)


def test_ax_off_is_static_and_takes_one_axis_a_list_or_a_callback():
    """ax_off turns axes off from the class itself, for a single axis, a list or a callback."""
    fig, axes = plt.subplots(1, 3)
    Plotter.ax_off(axes[0])
    assert not axes[0].axison

    Plotter.ax_off([axes[1], axes[2]])                                          # a list turns off each axis
    assert not axes[1].axison and not axes[2].axison

    fig2, ax2 = plt.subplots()
    Plotter.ax_off(lambda off: off(ax2))                                       # a callback receives ax_off
    assert not ax2.axison

    with pytest.raises(TypeError):
        Plotter.ax_off("not an axis")
    plt.close(fig)
    plt.close(fig2)


def test_data_limits_and_mask_below():
    """data_limits uses the finite values (above the floor on a log axis); mask_below blanks values under the floor."""
    series = [np.array([1e-3, 1e-1, np.nan]), np.array([1e-15, 1.0])]
    assert np.allclose(Plotter.data_limits(series, log=True, margin=10.0, floor=1e-12), (1e-4, 10.0))
    assert np.allclose(Plotter.data_limits(series, log=True, margin=10.0), (1e-16, 10.0))
    assert np.allclose(Plotter.data_limits([np.array([0.0, 1.0])], log=False), (-0.08, 1.08))
    assert Plotter.data_limits([np.array([np.nan])]) is None
    masked = Plotter.mask_below([1e-15, 1e-3, np.nan], 1e-12)
    assert np.isnan(masked[0]) and masked[1] == 1e-3 and np.isnan(masked[2])


def test_log_bin_median():
    """Two decades at one bin per decade give two bins (center = geometric mean); x <= 0 and non-finite y are left out."""
    x = np.array([0.0, 1.0, 2.0, 10.0, 20.0, 30.0])
    y = np.array([9.0, 1.0, 3.0, 5.0, 7.0, np.nan])
    center, median, low, high = Plotter.log_bin_median(x, y, 1)
    assert np.allclose(center, [np.sqrt(2.0), np.sqrt(200.0)])
    assert np.allclose(median, [2.0, 6.0]) and np.allclose(low, [1.0, 5.0]) and np.allclose(high, [3.0, 7.0])
    with pytest.raises(ValueError):
        Plotter.log_bin_median([-1.0], [1.0], 1)


def test_suptitle_leaves_room_and_save_fig_returns_the_path(tmp_path):
    """suptitle sets the title and the top margin; save_fig(adjust=False) keeps that margin and returns the file."""
    fig, axes   = Plotter.get_subplots(1, 2, constrained_layout=False)
    title       = Plotter.suptitle(fig, "system", top=0.8)
    assert title.get_text() == "system" and fig.subplotpars.top == 0.8
    path        = Plotter.save_fig(tmp_path, "figure.pdf", fig=fig, adjust=False)
    assert path == tmp_path / "figure.pdf" and path.exists() and fig.subplotpars.top == 0.8
    plt.close(fig)


def test_get_subplots_width_and_height_ratios():
    """width_ratios and height_ratios reach the grid (they were overwritten by None before)."""
    fig, axes   = Plotter.get_subplots(2, 3, sizex=5.4, sizey=3.5, width_ratios=(1.0, 0.1, 1.0), height_ratios=(2.0, 1.0), constrained_layout=False)
    gridspec    = axes[0, 0].get_subplotspec().get_gridspec()
    assert list(gridspec.get_width_ratios()) == [1.0, 0.1, 1.0] and list(gridspec.get_height_ratios()) == [2.0, 1.0]
    widths      = [axes[0, col].get_position().width for col in range(3)]
    assert np.isclose(widths[1] / widths[0], 0.1)
    plt.close(fig)


def test_place_grid_sets_absolute_gaps_and_save_fig_keeps_the_size(tmp_path):
    """place_grid puts margins, per-column gaps and row gap in inches; save_fig(bbox_inches=None) keeps the figure size."""
    fig, axes   = Plotter.get_subplots(2, 3, sizex=6.0, sizey=4.0, constrained_layout=False)
    Plotter.place_grid(fig, axes, width_ratios=(1.0, 0.5, 1.0), col_gaps=(0.2, 0.6), row_gap=0.3, margins=(0.7, 0.1, 0.4, 0.2))
    inches      = lambda ax: np.array(ax.get_position().bounds) * np.array([6.0, 4.0, 6.0, 4.0])
    first, slim, last, below = (inches(axes[0]), inches(axes[1]), inches(axes[2]), inches(axes[3]))
    assert np.isclose(first[0], 0.7) and np.isclose(slim[0] - (first[0] + first[2]), 0.2) and np.isclose(last[0] - (slim[0] + slim[2]), 0.6)
    assert np.isclose(last[0] + last[2], 6.0 - 0.1) and np.isclose(slim[2] / first[2], 0.5)
    assert np.isclose(4.0 - 0.2, first[1] + first[3]) and np.isclose(first[1] - (below[1] + below[3]), 0.3) and np.isclose(below[1], 0.4)
    path        = Plotter.save_fig(tmp_path, "grid.png", format="png", dpi=100, fig=fig, adjust=False, bbox_inches=None)
    assert plt.imread(path).shape[:2] == (400, 600)
    tight       = Plotter.save_fig(tmp_path, "tight.png", format="png", dpi=100, fig=fig, adjust=False)
    assert plt.imread(tight).shape[:2] != (400, 600)                    # the default crops the page to the content
    with pytest.raises(ValueError):
        Plotter.place_grid(fig, axes, width_ratios=(1.0, 1.0, 1.0), col_gaps=3.0)
    plt.close(fig)


def test_whitespace_reports_the_blank_margins_in_inches():
    """whitespace measures the distance of the content from the figure edges; a placed grid with generous margins leaves some."""
    fig, axes   = Plotter.get_subplots(1, 2, sizex=6.0, sizey=3.0, constrained_layout=False)
    Plotter.place_grid(fig, axes, width_ratios=(1.0, 1.0), col_gaps=0.8, margins=(1.0, 1.0, 0.8, 0.8))
    left, right, bottom, top = Plotter.whitespace(fig)
    assert 0.0 < left < 1.0 and 0.0 < right < 1.0 and 0.0 < bottom < 0.8 and 0.0 < top <= 0.8
    Plotter.place_grid(fig, axes, width_ratios=(1.0, 1.0), col_gaps=0.8, margins=(0.0, 0.0, 0.0, 0.0))
    assert Plotter.whitespace(fig)[0] < 0.0                              # the tick labels reach beyond the page
    plt.close(fig)


def test_auto_scale_and_symlog_ticks():
    assert Plotter.auto_scale([1.0, 2.0, 50.0]) == "linear"
    assert Plotter.auto_scale([1e-3, 1.0], [0.5]) == "log"
    assert Plotter.auto_scale([-1.0, 1e3]) == "linear"
    fig, ax = plt.subplots()
    ax.plot([0, 1], [-50.0, 2.0])
    Plotter.set_symlog(ax, "y", linthresh=3.0, ticks=(-100, -10, 0, 10, 100))
    assert ax.get_yscale() == "symlog"
    assert list(ax.get_yticks()) == [-10, 0]
    plt.close(fig)


def test_caption_wraps_to_the_content_width_below_the_panels():
    """caption keeps a paragraph inside the content width, splits it, and places it below the figure."""
    fig, tricks = Plotter.get_subplots(1, 2, sizex=5.0, sizey=3.0, constrained_layout=False)
    tricks[0].plot([0, 1], [0, 1])
    tricks[1].plot([0, 1], [1, 0])
    fig.canvas.draw()
    content     = fig.get_tightbbox(fig.canvas.get_renderer()).width * fig.dpi
    note        = Plotter.caption(fig, "A sentence about the figure. " * 40)
    fig.canvas.draw()
    extent      = note.get_window_extent(fig.canvas.get_renderer())
    assert "\n" in note.get_text()
    assert extent.width <= content + 1.0
    assert note.get_position()[1] < 0.0
    plt.close(fig)


def test_caption_uses_the_legend_font_size_by_default():
    """The caption matches the small text of the figure: its default size is the legend size, not the body size."""
    configure_style("publication")
    fig, ax = Plotter.get_subplots(1, 1, sizex=4.0, sizey=3.0)
    ax.plot([0, 1], [0, 1])
    note    = Plotter.caption(fig, "A caption.")
    assert note.get_fontsize() == plt.rcParams["legend.fontsize"]
    plt.close(fig)


def test_caption_label_is_bold_and_inside_the_paragraph():
    """The label is the first token of the caption text artist, in bold, not a separate text beside the paragraph."""
    fig, ax = Plotter.get_subplots(1, 1, sizex=4.0, sizey=3.0, constrained_layout=False)
    ax.plot([0, 1], [0, 1])
    note    = Plotter.caption(fig, "One long paragraph that wraps. " * 12, label="Fig. 1.")
    assert note.get_text().startswith(r"$\mathbf{Fig.\ 1.}$")
    assert len(fig.texts) == 1
    plt.close(fig)


def test_caption_stays_below_a_legend_outside_the_layout():
    """A legend with set_in_layout(False) is not in the tight box, so the caption must clear it explicitly."""
    fig, ax = Plotter.get_subplots(1, 1, sizex=4.0, sizey=3.0, constrained_layout=False)
    ax.plot([0, 1], [0, 1], label="line")
    legend  = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
    legend.set_in_layout(False)
    fig.canvas.draw()
    bottom  = legend.get_window_extent(fig.canvas.get_renderer()).y0
    note    = Plotter.caption(fig, "A caption under a legend.")
    fig.canvas.draw()
    assert note.get_window_extent(fig.canvas.get_renderer()).y1 < bottom
    plt.close(fig)


def test_caption_letters_the_panel_texts_in_order():
    """Each panel text follows the text with its letter from start on and a full stop, and the tail comes last."""
    fig, ax = Plotter.get_subplots(1, 1, sizex=8.0, sizey=3.0, constrained_layout=False)
    ax.plot([0, 1], [0, 1])
    note    = Plotter.caption(fig, "Training.", panels=["Energy vs update", "Variance vs update."], start=1, tail="Shared settings.")
    assert note.get_text() == "Training. (b) Energy vs update. (c) Variance vs update. Shared settings."
    plt.close(fig)


def test_caption_does_not_split_formulas():
    """A formula between dollars is one token, even when it holds spaces."""
    fig, ax = Plotter.get_subplots(1, 1, sizex=4.0, sizey=3.0, constrained_layout=False)
    ax.plot([0, 1], [0, 1])
    note    = Plotter.caption(fig, r"$E = m c^2$ and text. " * 30)
    assert all("$E = m c^2$" in line for line in note.get_text().split("\n"))
    plt.close(fig)


def test_symmetric_norm_is_symmetric_about_zero_and_keeps_a_floor():
    """The scale is set by the largest magnitude, and an all-zero set keeps a finite range around zero."""
    norm = Plotter.symmetric_norm([0.2, -0.5])
    assert norm.vmin == pytest.approx(-0.5)
    assert norm.vmax == pytest.approx(0.5)
    flat = Plotter.symmetric_norm(np.zeros(3))
    assert flat.vmin < 0.0 < flat.vmax


def test_gate_columns_keep_crossing_spans_apart():
    """Gates whose spans meet take different columns; disjoint gates share one."""
    supports = np.array([[0, 2], [1, 3], [4, 5]])
    columns  = Plotter._gate_columns(supports)
    assert list(columns) == [0, 1, 0]
    adjacent = np.array([[0, 1], [2, 3], [1, 2]])
    assert list(Plotter._gate_columns(adjacent)) == [0, 0, 1]


def test_circuit_annotation_adapts_to_the_size():
    """Angles are annotated only in a small circuit, on few sites."""
    def layer(count):
        return [(np.column_stack([np.arange(count), np.arange(count) + 1]), np.zeros(count))]

    assert Plotter._circuit_annotation(layer(8), n_sites=10)
    assert not Plotter._circuit_annotation(layer(9), n_sites=10)
    assert not Plotter._circuit_annotation(layer(4), n_sites=15)


def test_gates_on_lattice_splits_a_periodic_bond():
    """A bond that closes a periodic direction leaves the cell on both sides instead of crossing it."""
    positions = np.array([[x, y] for y in range(4) for x in range(4)], dtype=float)
    bonds     = np.array([[0, 1], [0, 4]])
    fig, ax   = Plotter.get_subplots(1, 1, sizex=3.0, sizey=3.0, single_if_1=True)
    Plotter.gates_on_lattice(ax, [(np.array([[3, 0]]), np.array([0.5]))], positions,
                             norm=Plotter.symmetric_norm([0.5]), bonds=bonds, period=[4.0, 4.0])
    ends = [line.get_xdata() for line in ax.lines if isinstance(line.get_color(), tuple)]
    assert len(ends) == 2
    assert any(max(piece) > 3.0 for piece in ends)
    assert any(min(piece) < 0.0 for piece in ends)
    low, high = ax.get_xlim()
    assert low < 0.0 and high > 3.0
    plt.close(fig)


def test_gates_on_lattice_arcs_a_long_gate_around_the_sites_between():
    """A gate on two distant sites bows away from the lattice instead of passing over the sites between them."""
    positions = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    bonds     = np.array([[0, 1], [1, 2], [2, 3]])
    fig, ax   = Plotter.get_subplots(1, 1, sizex=3.0, sizey=2.0, single_if_1=True)
    Plotter.gates_on_lattice(ax, [(np.array([[0, 3]]), np.array([0.5]))], positions,
                             norm=Plotter.symmetric_norm([0.5]), bonds=bonds)
    path = max((line for line in ax.lines if isinstance(line.get_color(), tuple)), key=lambda line: len(line.get_xdata()))
    assert len(path.get_xdata()) > 2
    assert np.max(np.abs(path.get_ydata())) > 0.2
    plt.close(fig)


def test_gates_on_lattice_keeps_a_single_site_gate_in_the_limits():
    """A ring on one site is drawn and its position sets the limits even when it stands apart."""
    positions = np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 5.0]])
    fig, ax   = Plotter.get_subplots(1, 1, sizex=3.0, sizey=3.0, single_if_1=True)
    Plotter.gates_on_lattice(ax, [(np.array([[2]]), np.array([0.5]))], positions,
                             norm=Plotter.symmetric_norm([0.5]))
    assert list(ax.get_xlim())[1] > 5.0
    assert len(ax.collections) >= 2
    plt.close(fig)


def test_angle_text_never_writes_a_signed_zero():
    """A tiny or zero angle is written with no sign, at the precision asked for."""
    assert Plotter._angle_text(-0.0001) == "0.00"
    assert Plotter._angle_text(0.0, 3) == "0.000"
    assert Plotter._angle_text(-0.25) == "-0.25"
