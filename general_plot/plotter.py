"""Core Plotter class and GridBuilder for publication-quality scientific visualization."""

from __future__             import annotations

import itertools
import re
import warnings
import string
from math                   import fsum
from pathlib                import Path
from typing                 import Any, Callable, Dict, List, Literal, Optional, Tuple, Union

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.tri as mtri
import numpy as np
from matplotlib.colors      import ListedColormap, LogNorm, Normalize, SymLogNorm
from matplotlib.gridspec    import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches     import Circle, Rectangle
from matplotlib.ticker      import FixedLocator, LogFormatterMathtext, LogLocator, NullFormatter

from .                      import colors as _gp_colors
from .axes                  import AxesList, IgnoredAxis
from .colorbars             import ColorbarMixin, ColormapResult
from .colors                import get_cmap_safe
from .config                import FigureConfig, KPathConfig, KSpaceConfig, PlotStyle, SpectralConfig
from .data_loader           import filter_results as filter_results_impl
from .fitting               import Fitter, thin
from .formatters            import MathTextSciFormatter
from .help                  import PLOTTER_HELP
from .ticks                 import TickMixin, log_ticks as _log_ticks
from .style                 import (
                                HAS_LABELLINES,
                                colorsList,
                                labelLines,
                                linestyleNorm,
                                linestylesCycle,
                                linestylesCycleExtended,
                                linestylesList,
                                markerNorm,
                                markersCycle,
                                markersList,
                            )

# ---------------------------



def panel_letter(index: int) -> str:
    """The letter of panel ``index`` as it is drawn on the panel and named in a caption: 0 gives "(a)"."""
    return f"({chr(97 + index)})"


class Plotter(ColorbarMixin, TickMixin):
    """
    Publication-quality plotting utilities for scientific computing.
    
    This class provides static methods for creating, customizing, and saving
    Matplotlib figures suitable for scientific journals (Nature, Science, PRL, etc.).
    
    All methods are @staticmethod, so you can use them without instantiation::
    
    >>> Plotter.plot(ax, x, y, color='C0', label='Data')
    >>> Plotter.set_legend(ax, style='publication')
    
    Main Categories
    ---------------
    **Plotting Methods**    : plot, scatter, tripcolor_field, semilogy, semilogx, loglog, errorbar, fill_between, band, histogram, density_2d, bar, pcolormesh
    **Axis Setup**          : set_ax_params, set_ticks, set_log_ticks, set_tickparams, setup_log_x, setup_log_y
    **Annotations**         : set_annotate, set_annotate_letter, letter, label_panels, caption, set_arrow
    **Colorbars**           : add_colorbar, get_colormap, get_norm, discrete_colormap
    **Layouts**             : get_subplots, get_grid, get_inset
    **Legends**             : set_legend, set_legend_custom, figure_legend
    **Helpers**             : mask_below, log_bin_median, data_limits, auto_scale, set_symlog, unify_limits
    **Saving**              : save_fig, savefig
    
    For full documentation, call: Plotter.help(); AGENTS.md lists the API by task.
    """

    # Publication-ready default settings
    _PUBLICATION_DEFAULTS = {
        'linewidth'     : 1.3,
        'markersize'    : 4.2,
        'capsize'       : 2.5,
        'fontsize'      : 10,
        'tick_length'   : 4,
        'tick_width'    : 0.9,
    }

    # One tick style for every axis and colorbar, so that all ticks look alike. Matches the rcParams set in style.py.
    TICK_LENGTH_MAJOR   = 4.0
    TICK_LENGTH_MINOR   = 2.0
    TICK_WIDTH          = 0.9
    TICK_DIRECTION      = 'in'

    # Default style of panel letters "(a)", "(b)", ... used by `letter` and `label_panels`.
    LETTER_STYLE        = dict(x=0.04, y=0.95, fontsize=None, va='top')          # fontsize None: font.size of the active style

    @staticmethod
    def _rc_size(key: str) -> float:
        """An rcParams font size in points; named sizes such as 'medium' are resolved against font.size."""
        from matplotlib.font_manager import FontProperties
        return FontProperties(size=plt.rcParams[key]).get_size_in_points()

    @staticmethod
    def default_labelsize(fontsize: Optional[float] = None) -> float:
        """Tick-label size used by `set_ax_params` and `add_colorbar` when none is given.

        Without ``fontsize`` it is ``xtick.labelsize`` of the active style (``configure_style``); with one it is ``fontsize - 1``, the
        ratio of the publication style.
        """
        return Plotter._rc_size('xtick.labelsize') if fontsize is None else fontsize - 1

    def __init__(self, default_cmap='viridis', font_size=12, dpi=200):
        """
        Initialize the Plotter with default parameters.
        
        Parameters
        ----------
        default_cmap : str, default='viridis'
            Default colormap for heatmaps and colorbars.
        font_size : int, default=12
            Default font size for labels and text.
        dpi : int, default=200
            Resolution for rasterized output (PNG, TIFF).
        
        Note
        ----
        Most methods are @staticmethod and don't require instantiation.
        Use the class directly: `Plotter.plot(ax, x, y)`
        """
        self.default_cmap   = default_cmap
        self.font_size      = font_size
        self.dpi            = dpi

    @staticmethod
    def ax_off(ax: Union[plt.Axes, List[plt.Axes], Callable]):
        """
        Turn an axis completely off: no ticks, labels, spines or drawn data (``ax.set_axis_off()``).

        Parameters
        ----------
        ax : matplotlib.axes.Axes, list of Axes, or callable
            One axis; a list or tuple of axes, each turned off; or a callable that receives
            ``Plotter.ax_off`` and applies it to the axes it owns.

        Raises
        ------
        TypeError
            If ``ax`` is none of the above.
        """
        if isinstance(ax, (list, tuple)):
            for a in ax:
                Plotter.ax_off(a)
        elif isinstance(ax, plt.Axes):
            ax.set_axis_off()
        elif callable(ax):
            ax(Plotter.ax_off)
        else:
            raise TypeError("ax must be a matplotlib Axes, list of Axes, or callable that accepts an ax_off function.")

    @staticmethod
    def ax(ax: Union[plt.Axes, List[plt.Axes]], *args, **kwargs):
        """
        Alias for ax method to allow direct calls.
        """
        if isinstance(ax, (list, tuple)):
            return ax[kwargs.get('index', 0)]
        elif isinstance(ax, IgnoredAxis):
            return ax
        elif isinstance(ax, plt.Axes):
            return ax
        elif callable(ax):
            return ax(*args, **kwargs)
        else:
            return ax

    @staticmethod
    def disable(axes, target, *,
        warn    : bool = False,
        hide    : bool = True,
        reason  : Optional[str] = None,
    ) -> AxesList:
        """
        Convenience wrapper for ``AxesList.disable``.

        Parameters
        ----------
        axes : AxesList or list-like of axes
            Axes container to operate on.
        target : selector
            Forwarded to :meth:`AxesList.disable`.
        warn : bool, default=False
            Emit warnings when disabled axes are used.
        hide : bool, default=True
            Hide underlying axes before disabling.
        reason : str, optional
            Optional warning context.

        Returns
        -------
        AxesList
            The modified axes list.
        """
        if isinstance(axes, AxesList):
            return axes.disable(target, warn=warn, hide=hide, reason=reason)
        if isinstance(axes, (list, tuple, np.ndarray)):
            wrapped = AxesList(list(axes))
            return wrapped.disable(target, warn=warn, hide=hide, reason=reason)
        raise TypeError("axes must be an AxesList or list-like of axes.")

    @staticmethod
    def help(topic: str = None):
        """
        Print help information about available plotting methods.
        
        Parameters
        ----------
        topic : str, optional
            Specific topic to get help on. Options:
            - 'plot': Basic plotting methods
            - 'axis': Axis configuration
            - 'color': Colors and colorbars
            - 'layout': Subplots and grids
            - 'save': Saving figures
            - None: Print overview of all topics
        
        Examples
        --------
        >>> Plotter.help()           # Overview
        >>> Plotter.help('plot')     # Plotting methods
        >>> Plotter.help('axis')     # Axis configuration
        """
        if topic is None:
            print(PLOTTER_HELP['overview'])
        elif topic.lower() in PLOTTER_HELP:
            print(PLOTTER_HELP[topic.lower()])
        else:
            print(f"Unknown topic: '{topic}'. Available: plot, axis, color, layout, grid, legend, annotate, style, plotters, helpers, save")

    ###########################################################
    #! Utilities for plotting
    ###########################################################

    @staticmethod
    def plot_style(**kwargs) -> PlotStyle:
        """Return a PlotStyle config instance."""
        return PlotStyle(**kwargs)

    @staticmethod
    def kspace_config(**kwargs) -> KSpaceConfig:
        """Return a KSpaceConfig instance."""
        return KSpaceConfig(**kwargs)

    @staticmethod
    def kpath_config(**kwargs) -> KPathConfig:
        """Return a KPathConfig instance."""
        return KPathConfig(**kwargs)

    @staticmethod
    def spectral_config(**kwargs) -> SpectralConfig:
        """Return a SpectralConfig instance."""
        return SpectralConfig(**kwargs)

    @staticmethod
    def figure_config(**kwargs) -> FigureConfig:
        """Return a FigureConfig instance."""
        return FigureConfig(**kwargs)

    @staticmethod
    def plotters():
        """Expose configuration dataclasses."""
        from . import config
        return config

    @staticmethod
    def fitter():
        """Expose shared fitting/scaling helpers."""
        return Fitter

    @staticmethod
    def math(label: str, *, auto_wrap: bool = True, escape_text: bool = True, **values: Any) -> str:
        r"""
        Build a LaTeX-ready math label from a template.

        This method extends Python ``str.format``-style placeholders with simple
        math filters for scientific labels.

        Parameters
        ----------
        label : str
            Template string. Standard format fields are supported, e.g.
            ``{J:.3g}``, and can be combined with filters, e.g.
            ``{point|vec:.2f}``, ``{kpoint|sym}``.
            Greek-name values (for example ``Gamma`` or ``omega``) are
            automatically rendered as LaTeX variables.
        auto_wrap : bool, default=True
            If True, wrap the final string with ``$...$`` when no dollar sign is
            present in the rendered output.
        escape_text : bool, default=True
            If True, plain substituted strings are LaTeX-escaped by default.
            Use ``|raw`` or ``|tex`` to bypass escaping for a specific field.
        **values : Any
            Values used by template fields.

        Supported filters
        -----------------
        ``raw`` / ``tex``
            Insert value as-is (no escaping).
        ``sym``
            Force symbol conversion for common Greek names
            (e.g. ``Gamma`` -> ``\Gamma``).
        ``num``
            Numeric formatting helper. Uses format spec if provided, otherwise
            ``.6g``.
        ``vec``
            Render iterable as ``\left(v_1, v_2, ...\right)``.
        ``set``
            Render iterable as ``\left\{v_1, v_2, ...\right\}``.

        Returns
        -------
        str
            Rendered LaTeX/mathtext-compatible label.

        Examples
        --------
        >>> Plotter.math(r"\\langle S_i^z \\rangle = {value|num:.3e}", value=1.2e-4)
        '$\\langle S_i^z \\rangle = 1.200e-04$'
        >>> Plotter.math(r"{kx|sym}-{ky|sym} path, q={q|vec:.2f}", kx="Gamma", ky="K", q=[0, 1/3])
        '$\\Gamma-K path, q=\\left(0, 0.33\\right)$'
        >>> Plotter.math(r"E={expr|raw}", expr=r"E_0 + \\Delta")
        '$E=E_0 + \\Delta$'
        """

        greek_map = {
            "alpha": r"\alpha", "beta": r"\beta", "gamma": r"\gamma", "delta": r"\delta",
            "epsilon": r"\epsilon", "zeta": r"\zeta", "eta": r"\eta", "theta": r"\theta",
            "iota": r"\iota", "kappa": r"\kappa", "lambda": r"\lambda", "mu": r"\mu",
            "nu": r"\nu", "xi": r"\xi", "pi": r"\pi", "rho": r"\rho", "sigma": r"\sigma",
            "tau": r"\tau", "upsilon": r"\upsilon", "phi": r"\phi", "chi": r"\chi",
            "psi": r"\psi", "omega": r"\omega",
            # large letters
            "Gamma": r"\Gamma", "Delta": r"\Delta", "Theta": r"\Theta", "Lambda": r"\Lambda",
            "Xi": r"\Xi", "Pi": r"\Pi", "Sigma": r"\Sigma", "Upsilon": r"\Upsilon",
            "Phi": r"\Phi", "Psi": r"\Psi", "Omega": r"\Omega",
            "Gamma'": r"\Gamma^{\prime}", "Kp" : r'K^{\prime}', "M'": r"M^{\prime}",
        }

        tex_escape_map = {
            "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
            "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
            "^": r"\textasciicircum{}",
        }

        def _escape_tex(text: str) -> str:
            return "".join(tex_escape_map.get(ch, ch) for ch in text)

        def _resolve_field(name: str) -> Any:
            current: Any = values
            for token in name.split("."):
                if isinstance(current, dict):
                    if token not in current:
                        raise KeyError(
                            f"Missing key '{token}' while resolving field '{name}'. "
                            f"Available top-level keys: {sorted(values.keys())}"
                        )
                    current = current[token]
                elif isinstance(current, (list, tuple, np.ndarray)) and token.isdigit():
                    current = current[int(token)]
                else:
                    if not hasattr(current, token):
                        raise KeyError(f"Cannot resolve '{token}' in field '{name}'.")
                    current = getattr(current, token)
            return current

        def _fmt_scalar(v: Any, spec: str = "") -> str:
            if isinstance(v, (int, float, np.integer, np.floating)):
                return format(v, spec if spec else ".6g")
            txt = str(v)
            return greek_map.get(txt, txt)

        def _iterable(v: Any) -> bool:
            return isinstance(v, (list, tuple, np.ndarray))

        formatter       = string.Formatter()
        out: List[str]  = []
        has_fields      = False

        for literal_text, field_name, format_spec, conversion in formatter.parse(label):
            out.append(literal_text)
            if field_name is None:
                continue
            has_fields = True

            field_expr = field_name.strip()
            if not field_expr:
                raise ValueError("Empty field expression '{}' is not supported in Plotter.math().")

            name, *filters  = [part.strip() for part in field_expr.split("|")]
            value           = _resolve_field(name)
            if conversion:
                value       = formatter.convert_field(value, conversion)

            raw_mode = False
            for flt in filters:
                if flt in ("raw", "tex"):
                    raw_mode = True
                elif flt == "sym":
                    vtxt        = str(value)
                    value       = greek_map.get(vtxt, vtxt)
                    raw_mode    = True
                elif flt == "num":
                    value       = _fmt_scalar(value, format_spec)
                    format_spec = ""
                elif flt == "vec":
                    if _iterable(value):
                        items   = [_fmt_scalar(v, format_spec) for v in value]
                        value   = r"\left(" + ", ".join(items) + r"\right)"
                    else:
                        value   = r"\left(" + _fmt_scalar(value, format_spec) + r"\right)"
                    format_spec = ""
                    raw_mode    = True
                elif flt == "set":
                    if _iterable(value):
                        items   = [_fmt_scalar(v, format_spec) for v in value]
                        value   = r"\left\{" + ", ".join(items) + r"\right\}"
                    else:
                        value   = r"\left\{" + _fmt_scalar(value, format_spec) + r"\right\}"
                    format_spec = ""
                    raw_mode    = True
                elif flt:
                    raise ValueError(f"Unknown Plotter.math() filter '{flt}'. Supported filters: raw, tex, sym, num, vec, set.")

            if format_spec and not isinstance(value, str):
                value = format(value, format_spec)
            elif format_spec and isinstance(value, str):
                value = format(value, format_spec)

            text = str(value)
            if not raw_mode and text in greek_map:
                text        = greek_map[text]
                raw_mode    = True
            if escape_text and (not raw_mode):
                text        = _escape_tex(text)
            out.append(text)

        rendered = "".join(out)
        if not has_fields:
            stripped = rendered.strip()
            if stripped in greek_map:
                rendered = rendered.replace(stripped, greek_map[stripped], 1)
        if auto_wrap and "$" not in rendered:
            rendered = f"${rendered}$"
        return rendered

    @staticmethod
    def ensure_list(x):
        """Return ``x`` as a list-like container for axis utilities."""
        return x if isinstance(x, (list, tuple, np.ndarray)) else [x]

    @staticmethod
    def place_grid(fig, axes, width_ratios, col_gaps=0.1, row_gap=0.1, margins=(0.1, 0.1, 0.1, 0.1)):
        """Place a grid of axes by absolute distances, for figures without a layout engine (``constrained_layout=False``).

        Unlike ``tight_layout`` and ``subplots_adjust`` the gap after each column is set separately, so a column without tick labels can sit
        close to its neighbour while one with labels gets room. All distances are in inches, so they hold when the figure is saved at its size.

        Parameters
        ----------
        fig : matplotlib.figure.Figure
            The figure that holds the axes.
        axes : sequence of Axes
            The axes in row-major order, flat or nested. The row count is ``len(axes) / len(width_ratios)``.
        width_ratios : sequence of float
            Relative column widths. The rows have equal heights.
        col_gaps : float or sequence of float, default=0.1
            Space after each column except the last, one value or one per gap.
        row_gap : float, default=0.1
            Space between rows.
        margins : (left, right, bottom, top), default=(0.1, 0.1, 0.1, 0.1)
            Space between the grid and the figure edges.
        """
        flat    = [ax for row in axes for ax in (row if hasattr(row, "__len__") else [row])] if hasattr(axes[0], "__len__") else list(axes)
        ncols   = len(width_ratios)
        if len(flat) % ncols:
            raise ValueError(f"{len(flat)} axes do not fill rows of {ncols} columns")
        nrows   = len(flat) // ncols
        gaps    = [float(col_gaps)] * (ncols - 1) if np.isscalar(col_gaps) else [float(g) for g in col_gaps]
        if len(gaps) != ncols - 1:
            raise ValueError(f"col_gaps needs {ncols - 1} values, got {len(gaps)}")
        left, right, bottom, top = margins
        width, height = fig.get_size_inches()
        free_w  = width - left - right - sum(gaps)
        free_h  = height - bottom - top - (nrows - 1) * row_gap
        if free_w <= 0 or free_h <= 0:
            raise ValueError("margins and gaps leave no room for the axes")
        ratios  = np.asarray(width_ratios, dtype=float)
        widths  = free_w * ratios / ratios.sum()
        row_h   = free_h / nrows
        x0      = left + np.concatenate(([0.0], np.cumsum(widths[:-1] + gaps)))
        for index, ax in enumerate(flat):
            row, col = divmod(index, ncols)
            y0 = height - top - (row + 1) * row_h - row * row_gap
            ax.set_position([x0[col] / width, y0 / height, widths[col] / width, row_h / height])

    @staticmethod
    def whitespace(fig):
        """Blank space between the figure edges and the content (axes, tick labels, labels, legends, text), as ``(left, right, bottom, top)`` in inches.

        A negative value means the content reaches beyond the page and is cut off when the figure is saved at its size (``bbox_inches=None``).
        """
        width, height = fig.get_size_inches()
        box = fig.get_tightbbox(fig.canvas.get_renderer())
        return box.x0, width - box.x1, box.y0, height - box.y1

    @staticmethod
    def suptitle(fig, text, top=0.82, **kwargs):
        """Set the figure title and leave room for it: ``top`` is the upper edge of the axes area as a fraction of the figure height.

        For figures without a layout engine (``constrained_layout=False``); the title text is returned. ``kwargs`` go to ``fig.suptitle``.
        """
        title = fig.suptitle(text, **kwargs)
        fig.subplots_adjust(top=top)
        return title

    @staticmethod
    def caption(fig, text, *, panels=None, start=0, tail=None, label=None, pad=0.15, fontsize=None, linespacing=1.3, left=None, right=None, color=None, **kwargs):
        r"""Write ``text`` as a caption under the figure, on the width of its content.

        ``panels`` holds one text per panel. Each follows ``text`` with its letter, "(a)", "(b)", ..., from ``start`` on
        as in ``label_panels``, and ends with a full stop. ``tail`` follows the panel texts.

        The paragraph starts at the left edge of the tight content box and is as wide as that box, so it lines up with the
        tick labels and the panels. It is placed ``pad`` inches below the lowest drawn element, so a legend that hangs
        below the panels stays above it. Call this last, after every panel, title and legend, and save with
        ``bbox_inches='tight'`` so that the caption joins the page.

        Lines break at the drawn width of the text. A formula between ``$`` signs is one token and never splits. An
        explicit ``\n`` starts a new paragraph. ``label`` is the first token of the paragraph, in bold, as ``Fig. 1.``
        or ``(a)``; the whole caption is one text artist, so the label cannot be laid out apart from the text. ``left``
        and ``right`` override the horizontal span as figure fractions. ``fontsize`` defaults to
        ``rcParams['legend.fontsize']``, so the caption matches the other small text of the figure, and ``kwargs`` go to
        ``fig.text``.

        Returns the text artist of the paragraph.

        Examples
        --------
        ``Plotter.caption(fig, 'Energy per site vs step. ...', label='Figure 1.')``

        ``Plotter.caption(fig, 'Training.', panels=['Energy vs update', 'Variance vs update'])`` gives
        "Training. (a) Energy vs update. (b) Variance vs update."
        """
        parts = [text, *(f"{panel_letter(start + index)} {panel}" + ("" if panel.endswith(".") else ".") for index, panel in enumerate(panels or []))]
        text  = " ".join(part.strip() for part in (*parts, tail) if part)
        if fontsize is None:
            fontsize = mpl.rcParams["legend.fontsize"]

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        # A probe measures every candidate line in the drawing font. It is outside the layout and is removed before the return.
        probe = fig.text(0.0, 0.0, "", fontsize=fontsize, color=color)
        probe.set_in_layout(False)

        def drawn_width(value):
            probe.set_text(value)
            return probe.get_window_extent(renderer).width

        width_in, height_in = fig.get_size_inches()
        box                 = fig.get_tightbbox(renderer)                 # in inches
        # A legend with ``set_in_layout(False)``, for example one that hangs below the panels, is not part of the tight box.
        left_in, right_in, bottom_in = box.x0, box.x1, box.y0
        for legend in [*fig.legends, *(ax.get_legend() for ax in fig.axes if ax.get_legend() is not None)]:
            extent = legend.get_window_extent(renderer)
            if not legend.get_visible() or extent.width <= 0 or extent.height <= 0:
                continue
            left_in   = min(left_in, extent.x0 / fig.dpi)
            right_in  = max(right_in, extent.x1 / fig.dpi)
            bottom_in = min(bottom_in, extent.y0 / fig.dpi)
        x0 = left_in / width_in if left is None else left
        x1 = right_in / width_in if right is None else right
        if x1 <= x0:
            probe.remove()
            raise ValueError(f"the caption needs a positive width, got left={x0:.3f} and right={x1:.3f} of the figure")

        available = max((x1 - x0) * fig.bbox.width, 1.0)
        # The label is the first token of the paragraph, so the caption is one text artist and not a label beside a text block.
        label_math = label.replace(" ", r"\ ") if label else ""
        prefix     = rf"$\mathbf{{{label_math}}}$" if label_math else ""

        def wrapped(paragraph):
            lines, line = [], ""
            for token in re.findall(r"\$[^$]*\$|\S+", paragraph):
                trial = f"{line} {token}".strip()
                if line and drawn_width(trial) > available:
                    lines.append(line)
                    line = token
                else:
                    line = trial
            lines.append(line)
            return "\n".join(lines)

        body = "\n".join(wrapped(f"{prefix} {paragraph}".strip()) for paragraph in text.split("\n"))
        y    = (bottom_in - pad) / height_in
        note = fig.text(x0, y, body, ha="left", va="top", fontsize=fontsize, linespacing=linespacing, color=color, **kwargs)
        probe.remove()
        return note

    @staticmethod
    def mask_below(values, floor):
        """``values`` as floats with every entry below ``floor`` (and every NaN) set to NaN, so a log axis draws no clipped spikes."""
        values = np.asarray(values, dtype=float)
        return np.where(values >= floor, values, np.nan)

    @staticmethod
    def log_bin_median(x, y, bins_per_decade):
        """Median and range of ``y`` in bins of equal width in ``log10 x``: ``(x_center, median, low, high)``, one entry per non-empty bin.

        A smoothed view of a curve that jumps from step to step: the median shows the trend and ``[low, high]`` the spread inside a bin.
        Points with ``x <= 0`` or a non-finite ``y`` (for example values blanked by ``mask_below``) are left out. ``x_center`` is the geometric
        mean of the ``x`` in the bin. A bin with one point has ``low = median = high``.
        """
        x, y    = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        keep    = (x > 0) & np.isfinite(y)
        if not keep.any():
            raise ValueError("log_bin_median needs at least one point with x > 0 and a finite y")
        x, y    = x[keep], y[keep]
        index   = np.floor((np.log10(x) - np.log10(x.min())) * bins_per_decade).astype(int)
        order   = np.argsort(index, kind="stable")
        groups  = np.split(order, np.flatnonzero(np.diff(index[order])) + 1)
        return (np.array([np.exp(np.mean(np.log(x[g]))) for g in groups]), np.array([np.median(y[g]) for g in groups]), np.array([y[g].min() for g in groups]), np.array([y[g].max() for g in groups]))

    @staticmethod
    def data_limits(series, log=True, margin=2.5, floor=None):
        """Axis limits of the arrays in ``series`` from their finite values; None when none is usable.

        A log axis uses the positive values (and those at or above ``floor`` when given) and widens the range by the factor ``margin``;
        a linear axis pads it by 8% of its width.
        """
        arrays = [np.asarray(values, dtype=float) for values in series]
        values = np.concatenate([values[np.isfinite(values)] for values in arrays]) if arrays else np.array([])
        if log:
            values = values[values > 0.0]
            if floor is not None:
                values = values[values >= floor]
            return (float(values.min() / margin), float(values.max() * margin)) if values.size else None
        if values.size == 0:
            return None
        lo, hi = float(values.min()), float(values.max())
        pad = 0.08 * (hi - lo) if hi > lo else 0.05 * max(abs(hi), 1.0)
        return lo - pad, hi + pad

    @staticmethod
    def auto_scale(*series, decades=2.0):
        """'log' when the finite values of all ``series`` are positive and span more than ``decades`` decades, else 'linear'."""
        values = np.concatenate([np.ravel(np.asarray(values, dtype=float)) for values in series])
        values = values[np.isfinite(values)]
        if values.size == 0 or values.min() <= 0.0:
            return 'linear'
        return 'log' if values.max() > 10.0 ** decades * values.min() else 'linear'

    @staticmethod
    def set_symlog(ax, which='y', linthresh=1.0, ticks=None):
        """Symmetric log axis, linear within +-``linthresh``: residuals near zero stay visible next to ones orders of magnitude larger.

        ``ticks`` are kept where they fall inside the current limits, so call it after plotting.
        """
        axis = ax.yaxis if which == 'y' else ax.xaxis
        (ax.set_yscale if which == 'y' else ax.set_xscale)('symlog', linthresh=linthresh)
        if ticks is not None:
            lo, hi = ax.get_ylim() if which == 'y' else ax.get_xlim()
            axis.set_ticks([t for t in ticks if lo <= t <= hi])
            axis.set_major_formatter(mpl.ticker.FormatStrFormatter('%g'))

    @staticmethod
    def unify_limits(axes, which='y'):
        """Set all axes to the shared x or y limits."""

        # Unify the limits of the given axes for either 'x' or 'y' axis.
        axes    = Plotter.ensure_list(axes)
        if which == 'y':
            limits  = [ax.get_ylim() for ax in axes]
            min_l   = min(lim[0] for lim in limits)
            max_l   = max(lim[1] for lim in limits)
            for ax in axes:
                ax.set_ylim(min_l, max_l)
        elif which == 'x':
            limits  = [ax.get_xlim() for ax in axes]
            min_l   = min(lim[0] for lim in limits)
            max_l   = max(lim[1] for lim in limits)
            for ax in axes:
                ax.set_xlim(min_l, max_l)

    @staticmethod
    def resolve_planar_limits(
        points,
        *,
        limits          : Optional[Union[tuple, list, np.ndarray]] = None,
        x_limits        : Optional[Union[tuple, list, np.ndarray]] = None,
        y_limits        : Optional[Union[tuple, list, np.ndarray]] = None,
        xmin            : Optional[float] = None,
        xmax            : Optional[float] = None,
        ymin            : Optional[float] = None,
        ymax            : Optional[float] = None,
        limit_to_pi     : bool = False,
        pad_fraction    : float = 0.08,
    ) -> Tuple[tuple, tuple]:
        """
        Resolve visible ``(xlim, ylim)`` for planar data.

        Parameters
        ----------
        points : array-like
            Planar sample points shaped like ``(N, 2)`` or ``(N, D)``.
        limits : sequence, optional
            Explicit bounds. Length 2 means shared ``(min, max)`` for both axes.
            Length 4 means ``(xmin, xmax, ymin, ymax)``.
        x_limits, y_limits : sequence, optional
            Explicit bounds for each axis separately.
        xmin, xmax, ymin, ymax : float, optional
            Scalar axis bound overrides. These take precedence over inferred
            limits and can refine ``limits`` / ``x_limits`` / ``y_limits``.
        limit_to_pi : bool, default=False
            If True and ``limits`` is not provided, use ``[-pi, pi]`` on both axes.
        pad_fraction : float, default=0.08
            Relative padding applied when limits are inferred from ``points``.
        """
        if limits is not None:
            resolved = tuple(float(v) for v in limits)
            if len(resolved) == 2:
                return (resolved[0], resolved[1]), (resolved[0], resolved[1])
            if len(resolved) == 4:
                return (resolved[0], resolved[1]), (resolved[2], resolved[3])
            raise ValueError("limits must have length 2 or 4.")

        if limit_to_pi:
            xlim, ylim = (-np.pi, np.pi), (-np.pi, np.pi)
        else:
            pts = np.asarray(points, dtype=float)
            if pts.ndim != 2 or pts.shape[1] < 2:
                raise ValueError("points must be shaped like (N, 2) or (N, D) with D >= 2.")

            mins = np.min(pts[:, :2], axis=0)
            maxs = np.max(pts[:, :2], axis=0)
            span = np.maximum(maxs - mins, 1e-12)
            pad = float(pad_fraction) * span
            xlim, ylim = (mins[0] - pad[0], maxs[0] + pad[0]), (mins[1] - pad[1], maxs[1] + pad[1])

        if x_limits is not None:
            resolved = tuple(float(v) for v in x_limits)
            if len(resolved) != 2:
                raise ValueError("x_limits must have length 2.")
            xlim = (resolved[0], resolved[1])
        if y_limits is not None:
            resolved = tuple(float(v) for v in y_limits)
            if len(resolved) != 2:
                raise ValueError("y_limits must have length 2.")
            ylim = (resolved[0], resolved[1])

        xlim = (
            float(xmin) if xmin is not None else float(xlim[0]),
            float(xmax) if xmax is not None else float(xlim[1]),
        )
        ylim = (
            float(ymin) if ymin is not None else float(ylim[0]),
            float(ymax) if ymax is not None else float(ylim[1]),
        )
        return xlim, ylim

    ###########################################################

    @staticmethod
    def _resolve_style(color, ls=None, marker=None):
        """Resolve indexed color/linestyle/marker specs to concrete values.

        Accepts integer indices into the module-level ``colorsList``,
        ``linestylesList``, and ``markersList`` (wrapping via modulo), strings
        passed to the normalizers, or pass-through values.

        Returns
        -------
        tuple
            (color, ls, marker) with every value resolved.
        """
        if isinstance(color, int):
            color = colorsList[color % len(colorsList)]
        if isinstance(ls, int):
            ls = linestylesList[ls % len(linestylesList)]
        if isinstance(marker, int):
            marker = markersList[marker % len(markersList)]
        return color, linestyleNorm(ls), markerNorm(marker)

    @staticmethod
    def _label_cond(label, label_cond=True):
        """Return False when *label* is absent (empty/None), else *label_cond*."""
        if label is None or label == '':
            return False
        return label_cond

    @staticmethod
    def markers():
        ''' Markers with common options for line and scatter plots.'''
        return markersList
    @staticmethod
    def markersC():
        ''' Markers cycle with common options for line and scatter plots.'''
        return markersCycle

    @staticmethod
    def colors():
        ''' Colors with common options for line and scatter plots.'''
        return colorsList

    @staticmethod
    def linestyles():
        ''' Linestyles with solid and dashed options.'''
        return linestylesList
    @staticmethod
    def linestylesC():
        ''' Linestyles cycle with solid and dashed options.'''
        return linestylesCycle
    @staticmethod
    def linestylesCE():
        ''' Extended linestyles cycle with more options for dashed lines.'''
        return linestylesCycleExtended

    ###########################################################
    #! Color Utilities
    ###########################################################

    # ------------------------------------------------------------------
    # Named Palettes registry
    # Carefully curated for scientific publication use. All entries have
    # been verified against colorblindness simulators where noted.
    # ------------------------------------------------------------------
    _PALETTES: Dict[str, List[str]] = _gp_colors.DEFAULT_PALETTES

    @staticmethod
    def palette(name: str = 'tableau', n: Optional[int] = None) -> List[str]:
        """
        Return a named color palette as a list of hex strings.

        Parameters
        ----------
        name : str, default='tableau'
            Palette name. Built-in options:

            =============== =====================================================
            Name            Description
            =============== =====================================================
            ``wong``        Wong (2011) 8-color CBF palette (Nature Methods)
            ``okabe``       Okabe & Ito – identical to ``wong``
            ``tol``         Paul Tol's muted 10-color qualitative set
            ``tol_bright``  Paul Tol's bright 7-color high-contrast set
            ``ibm``         IBM Carbon 5-color accessible palette
            ``colorblind``  seaborn *colorblind* 10-color cycle
            ``deep``        seaborn *deep* 10-color perceptual palette
            ``muted``       seaborn *muted* toned-down palette
            ``tableau``     Matplotlib default Tableau-10 cycle
            ``classic``     Matplotlib pre-2.0 default cycle
            ``nature``      Nature/BioRxiv warm editorial palette
            ``science``     Science journal-inspired muted palette
            ``pastel``      Soft pastel tones for presentations
            ``sunset``      9-stop cool→warm diverging gradient
            =============== =====================================================

        n : int, optional
            Return exactly ``n`` colors. When ``n > len(palette)`` colors are
            repeated cyclically.

        Returns
        -------
        list[str]
            Hex color strings.

        Examples
        --------
        >>> Plotter.palette('wong')           # 8 colorblind-safe colors
        >>> Plotter.palette('nature', n=4)    # first 4 of nature palette
        >>> Plotter.palette('deep', n=12)     # 12 colors (cycles)
        """
        return _gp_colors.palette(name, n=n)

    @staticmethod
    def palette_cycle(name: str = 'tableau') -> itertools.cycle:
        """
        Return an infinite ``itertools.cycle`` over a named palette.

        Parameters
        ----------
        name : str
            Same keys as :meth:`palette`.

        Examples
        --------
        >>> cyc   = Plotter.palette_cycle('wong')
        >>> color = next(cyc)
        """
        return _gp_colors.palette_cycle(name)

    @staticmethod
    def colorsC(palette: str = 'tableau') -> itertools.cycle:
        """
        Return a color cycle for a named palette.

        Alias for :meth:`palette_cycle`.

        Examples
        --------
        >>> cyc = Plotter.colorsC('wong')
        >>> c1  = next(cyc)
        """
        return Plotter.palette_cycle(palette)

    @staticmethod
    def colorsN(n: int, palette: str = 'tableau') -> List[str]:
        """
        Return exactly ``n`` colors from a named palette (cycling if needed).

        Parameters
        ----------
        n : int
        palette : str
            Named palette (see :meth:`palette`).

        Examples
        --------
        >>> c5 = Plotter.colorsN(5, 'wong')
        """
        return Plotter.palette(palette, n=n)

    @staticmethod
    def set_color_cycle(ax, palette: Union[str, List] = 'tableau') -> None:
        """
        Set the Matplotlib color cycle on one or more axes.

        This makes subsequent ``ax.plot(...)`` calls auto-pick colors from the
        selected palette in order.

        Parameters
        ----------
        ax : axes or list of axes
        palette : str or list of colors, default='tableau'
            Named palette string (see :meth:`palette`) or an explicit list of
            any Matplotlib-compatible color specs.

        Examples
        --------
        >>> Plotter.set_color_cycle(ax, 'wong')
        >>> ax.plot(x1, y1)   # first wong color
        >>> ax.plot(x2, y2)   # second wong color
        """
        colors = Plotter.palette(palette) if isinstance(palette, str) else list(palette)
        cycler = mpl.cycler(color=colors)
        for a in Plotter.ensure_list(ax):
            a.set_prop_cycle(cycler)

    @staticmethod
    def apply_palette(axes, palette: str = 'tableau') -> None:
        """
        Apply a named color palette as the default color cycle for one or
        more axes. Shorthand for :meth:`set_color_cycle`.

        Examples
        --------
        >>> fig, axes = Plotter.get_subplots(1, 3)
        >>> Plotter.apply_palette(axes, 'wong')
        """
        Plotter.set_color_cycle(axes, palette)

    # ------------------------------------------------------------------
    # Color Conversion
    # ------------------------------------------------------------------

    @staticmethod
    def to_rgba(color, alpha: Optional[float] = None) -> Tuple[float, float, float, float]:
        """
        Convert any Matplotlib-compatible color spec to an ``(r, g, b, a)`` tuple.

        Parameters
        ----------
        color : color spec
            Named string, hex, RGB/RGBA tuple, ``'C0'``-style, etc.
        alpha : float, optional
            Override the alpha channel (0–1).

        Returns
        -------
        tuple[float, float, float, float]

        Examples
        --------
        >>> Plotter.to_rgba('C0')
        >>> Plotter.to_rgba('#E64B35', alpha=0.5)
        """
        return _gp_colors.to_rgba(color, alpha=alpha)

    @staticmethod
    def to_hex(color, keep_alpha: bool = False) -> str:
        """
        Convert any Matplotlib-compatible color spec to a hex string.

        Parameters
        ----------
        color : color spec
        keep_alpha : bool, default=False
            If True, return an 8-character ``#RRGGBBAA`` string.

        Examples
        --------
        >>> Plotter.to_hex('C0')              # '#1f77b4'
        >>> Plotter.to_hex((0.2, 0.4, 0.6, 0.8), keep_alpha=True)
        """
        return _gp_colors.to_hex(color, keep_alpha=keep_alpha)

    # ------------------------------------------------------------------
    # Color Manipulation (HLS-based, perceptually motivated)
    # ------------------------------------------------------------------

    @staticmethod
    def adjust_color(
        color,
        *,
        lighten     : float = 0.0,
        darken      : float = 0.0,
        saturate    : float = 0.0,
        desaturate  : float = 0.0,
        alpha       : Optional[float] = None,
    ) -> Tuple[float, float, float, float]:
        """
        Perceptually adjust a color in HLS space.

        Each parameter shifts the corresponding channel by a *fraction of the
        remaining headroom*, so operations compose gracefully and values are
        always clamped to [0, 1].

        Parameters
        ----------
        color : color spec
            Any Matplotlib-compatible color.
        lighten : float, default=0.0
            Push lightness toward 1 (white). 0 = no change, 1 = white.
        darken : float, default=0.0
            Push lightness toward 0 (black). 0 = no change, 1 = black.
        saturate : float, default=0.0
            Push saturation toward 1. 0 = no change, 1 = fully saturated.
        desaturate : float, default=0.0
            Push saturation toward 0 (grey). 0 = no change, 1 = grey.
        alpha : float, optional
            Override alpha channel (0–1).

        Returns
        -------
        tuple[float, float, float, float]
            Adjusted RGBA color.

        Examples
        --------
        >>> Plotter.adjust_color('C0', lighten=0.3)
        >>> Plotter.adjust_color('#E64B35', darken=0.4)
        >>> Plotter.adjust_color('C2', desaturate=0.5, alpha=0.7)
        """
        return _gp_colors.adjust_color(
            color,
            lighten=lighten,
            darken=darken,
            saturate=saturate,
            desaturate=desaturate,
            alpha=alpha,
        )

    @staticmethod
    def lighten(color, amount: float = 0.3) -> Tuple[float, float, float, float]:
        """
        Return a lightened version of *color* (push lightness toward white).

        Parameters
        ----------
        color : color spec
        amount : float, default=0.3
            0 = no change, 1 = white.

        Examples
        --------
        >>> fill = Plotter.lighten('C0', 0.5)
        >>> Plotter.fill_between(ax, x, y1, y2, color=fill)
        """
        return _gp_colors.lighten(color, amount=amount)

    @staticmethod
    def darken(color, amount: float = 0.3) -> Tuple[float, float, float, float]:
        """
        Return a darkened version of *color* (push lightness toward black).

        Parameters
        ----------
        color : color spec
        amount : float, default=0.3
            0 = no change, 1 = black.

        Examples
        --------
        >>> edge = Plotter.darken('C0', 0.25)
        """
        return _gp_colors.darken(color, amount=amount)

    @staticmethod
    def desaturate(color, amount: float = 0.5) -> Tuple[float, float, float, float]:
        """
        Return a desaturated (greyed-out) version of *color*.

        Parameters
        ----------
        color : color spec
        amount : float, default=0.5
            0 = original, 1 = fully grey.

        Examples
        --------
        >>> faded = Plotter.desaturate('C1', 0.6)
        """
        return _gp_colors.desaturate(color, amount=amount)

    @staticmethod
    def with_alpha(color, a: float = 0.5) -> Tuple[float, float, float, float]:
        """
        Return *color* with a modified alpha channel.

        Parameters
        ----------
        color : color spec
        a : float
            New alpha value (0–1).

        Examples
        --------
        >>> Plotter.fill_between(ax, x, y1, y2, color=Plotter.with_alpha('C0', 0.25))
        """
        return _gp_colors.with_alpha(color, a=a)

    @staticmethod
    def blend(
        c1,
        c2,
        t   : float = 0.5,
        *,
        n   : Optional[int] = None,
    ) -> Union[Tuple[float, float, float, float], List[Tuple[float, float, float, float]]]:
        """
        Linearly interpolate between two colors in linear RGB space.

        Parameters
        ----------
        c1, c2 : color spec
            Start and end colors.
        t : float, default=0.5
            Blend position: 0 → ``c1``, 1 → ``c2``. Ignored when ``n`` is set.
        n : int, optional
            If provided, return ``n`` evenly-spaced colors from ``c1`` to ``c2``
            (inclusive of both endpoints).

        Returns
        -------
        tuple or list[tuple]
            Single RGBA tuple when ``n`` is None; list of ``n`` tuples otherwise.

        Examples
        --------
        >>> mid      = Plotter.blend('red', 'blue')
        >>> gradient = Plotter.blend('#E64B35', '#4DBBD5', n=7)
        """
        return _gp_colors.blend(c1, c2, t=t, n=n)

    # ------------------------------------------------------------------
    # Sampling colors from a continuous colormap
    # ------------------------------------------------------------------

    @staticmethod
    def n_colors(
        n       : int,
        cmap    : Union[str, mpl.colors.Colormap] = 'viridis',
        vmin    : float = 0.0,
        vmax    : float = 1.0,
        *,
        as_hex  : bool = False,
    ) -> List:
        """
        Sample ``n`` evenly-spaced colors from a colormap.

        Ideal for encoding a continuous parameter (temperature, time, β …) as
        line colors when you want a smooth gradient rather than a categorical
        palette.

        Parameters
        ----------
        n : int
            Number of colors to sample.
        cmap : str or Colormap, default='viridis'
            Source colormap.
        vmin, vmax : float, default 0.0, 1.0
            Fraction range to sample from (allows using only a sub-range of the
            colormap, e.g. ``vmin=0.1, vmax=0.9`` avoids the near-white ends of
            sequential maps).
        as_hex : bool, default=False
            If True, return hex strings instead of RGBA tuples.

        Returns
        -------
        list[tuple] or list[str]

        Examples
        --------
        >>> colors = Plotter.n_colors(5, 'plasma')
        >>> for c, (x, y) in zip(colors, datasets):
        ...     Plotter.plot(ax, x, y, color=c)

        >>> # Avoid extreme ends of the colormap
        >>> colors = Plotter.n_colors(8, 'RdBu_r', vmin=0.1, vmax=0.9)
        """
        return _gp_colors.n_colors(n, cmap=cmap, vmin=vmin, vmax=vmax, as_hex=as_hex)

    @staticmethod
    def cmap_colors(
        cmap    : Union[str, mpl.colors.Colormap],
        values  : np.ndarray,
        *,
        vmin    : Optional[float] = None,
        vmax    : Optional[float] = None,
        norm    : Optional[mpl.colors.Normalize] = None,
        scale   : str = 'linear',
    ) -> List[Tuple]:
        """
        Map an array of scalar values to RGBA colors via a colormap.

        Convenience wrapper around :meth:`get_colormap` when you only need
        the list of colors (not the full ``getcolor / norm / mappable`` bundle).

        Parameters
        ----------
        cmap : str or Colormap
        values : array-like
            Scalar values to map.
        vmin, vmax : float, optional
            Color limits. Default to ``min / max(values)``.
        norm : Normalize, optional
            Explicit normalization. Takes precedence over ``scale``.
        scale : {'linear', 'log', 'symlog'}, default='linear'

        Returns
        -------
        list[tuple]
            RGBA tuples, one per value.

        Examples
        --------
        >>> beta_values = np.linspace(0.1, 2.0, 8)
        >>> colors      = Plotter.cmap_colors('plasma', beta_values)
        >>> for val, c in zip(beta_values, colors):
        ...     Plotter.plot(ax, x, data[val], color=c, label=rf'$\\beta={val:.1f}$')
        """
        getcolor, _, _ = Plotter.get_colormap(
                            values  = np.asarray(values),
                            vmin    = vmin,
                            vmax    = vmax,
                            cmap    = cmap,
                            norm    = norm,
                            scale   = scale,
                        )
        return [getcolor(v) for v in values]

    ###########################################################
    #! Filter results
    ###########################################################

    @staticmethod
    def filter_results(results, filters=None, get_params_fun: Optional[Callable] = None, *, tol=1e-9):
        """Filter experiment or simulation results by matching parameter values."""
        return filter_results_impl(
            results=results,
            filters=filters,
            get_params_fun=get_params_fun,
            tol=tol,
        )

    ###########################################################

    @staticmethod
    def get_figsize(columnwidth, wf=0.5, hf=None, aspect_ratio=None):
        r"""
        Parameters:
            - wf [float]:  width fraction in columnwidth units
            - hf [float]:  height fraction in columnwidth units. If None, it will be calculated based on aspect_ratio.
            - aspect_ratio [float]: Aspect ratio (height/width). If None, defaults to golden ratio.
            - columnwidth [float]: width of the column in latex. Get this from LaTeX using \showthe\columnwidth
        Returns:  [fig_width, fig_height]: that should be given to matplotlib
        """
        if aspect_ratio is None:
            aspect_ratio = (5.**0.5 - 1.0) / 2.0  # golden ratio
        if hf is None:
            hf = aspect_ratio

        fig_width_pt    = columnwidth * wf
        inches_per_pt   = 1.0 / 72.27  # Convert pt to inch
        fig_width       = fig_width_pt * inches_per_pt  # width in inches
        fig_height      = fig_width * hf  # height in inches
        return [fig_width, fig_height]

    ###########################################################

    @staticmethod
    def get_color(color,
                alpha     = None,
                edgecolor = (0,0,0,1),
                facecolor = (1,1,1,0)):
        '''
        Get a dictionary with color properties for matplotlib patches.
        Parameters:
            - color [str or tuple]: Color to use, can be a named color or an RGB tuple.
            - alpha [float]: Transparency level (0 to 1).
            - edgecolor [tuple]: Edge color as an RGB tuple.
            - facecolor [tuple]: Face color as an RGB tuple.
        Returns:
            - dictionary [dict]: Dictionary with color properties.
        '''
        dictionary = dict(facecolor = facecolor, edgecolor = edgecolor, color=color)
        if alpha is not None:
            dictionary['alpha'] = alpha
        return dictionary

    ####################### C O L O R S #######################


    ###########################################################




    ##################################################

    @staticmethod
    def set_annotate(ax, elem: str, x: float = 0, y: float = 0, fontsize=None, xycoords='axes fraction', cond=True, zorder=50, boxaround=True, **kwargs):
        '''
        Make an annotation on the plot.
        - ax        : axis to annotate on
        - elem      : annotation string
        - x         : x coordinate (ignored if xycoords='best')
        - y         : y coordinate (ignored if xycoords='best')
        - fontsize  : fontsize of the annotation
        - xycoords  : how to interpret the coordinates (from MPL), or 'best' to find the best corner
        - cond      : condition to make the annotation
        '''
        if not cond:
            return

        # Take the default fontsize if not specified
        if fontsize is None:
            fontsize = plt.rcParams['font.size']

        if xycoords == 'best':
            offset_x = 0.05  # Horizontal offset to prevent overlap with axes
            offset_y = 0.05  # Vertical offset to prevent overlap with axes

            corners = {
                "upper left": (0.05 + offset_x, 0.95 - offset_y),
                "upper right": (0.95 - offset_x, 0.95 - offset_y),
                "lower left": (0.05 + offset_x, 0.05 + offset_y),
                "lower right": (0.95 - offset_x, 0.05 + offset_y)
            }

            fig                 = ax.figure
            renderer            = fig.canvas.get_renderer()

            # Get the data bounding box
            data_bbox           = ax.transAxes.transform_bbox(ax.get_position())  # Use axis fraction for bounds

            # Track text extents for all corners
            text_extents        = {}
            adjusted_corners    = {}
            for corner, (cx, cy) in corners.items():
                text = ax.annotate(
                    elem, xy=(cx, cy), fontsize=fontsize,
                    xycoords='axes fraction', alpha=0, zorder=zorder, **kwargs
                )
                bbox = text.get_window_extent(renderer=renderer)
                text_extents[corner] = bbox

                # Adjust corner coordinates to ensure text stays within the plot
                x_adjust = min(max(0, cx - bbox.width / fig.get_size_inches()[0] + offset_x), 0.95)
                y_adjust = min(max(0, cy - bbox.height / fig.get_size_inches()[1] + offset_y), 0.95)
                adjusted_corners[corner] = (x_adjust + offset_x, y_adjust + offset_y)
                text.remove()

            # Find the best corner without overlap
            best_corner = None
            for corner, bbox in text_extents.items():
                if not data_bbox.overlaps(bbox):  # Check for overlap
                    best_corner = corner
                    break

            # If no corner avoids overlap, default to upper left and add a white background
            if best_corner is None:
                best_corner = "upper left"
            kwargs['bbox'] = dict(facecolor='white', edgecolor='none', boxstyle='round,pad=0.3', alpha=0.85)

            # Now we check for inset axes and avoid placement below them
            insets = [inset for inset in ax.figure.get_axes() if inset != ax]
            for inset_ax in insets:
                if inset_ax != ax:
                    inset_bbox = inset_ax.get_position()

                    # Adjust placement based on inset location (avoid placement below the inset)
                    if best_corner == "upper left" and inset_bbox.y0 > 0.5:
                        best_corner = "upper right"  # Change position to upper right
                    elif best_corner == "lower left" and inset_bbox.y1 < 0.5:
                        best_corner = "lower right"  # Change position to lower right


            # Annotate in the selected corner
            cx, cy = adjusted_corners[best_corner]
            ax.annotate(
                elem, xy=(cx, cy), fontsize=fontsize,
                xycoords='axes fraction', zorder=zorder, **kwargs)
            return

        if boxaround:
            kwargs['bbox'] = dict(facecolor='white', edgecolor='none', boxstyle='round,pad=0.3', alpha=0.85)
        ax.annotate(elem, xy=(x, y), fontsize=fontsize, xycoords=xycoords, zorder=zorder, **kwargs)

    @staticmethod
    def set_annotate_letter(
        ax          : plt.Axes,
        iter        : int,
        x           : float = 0,
        y           : float = 0,
        fontsize    = None,
        xycoords    = 'axes fraction',
        addit       = '',
        condition   = True,
        zorder      = 50,
        boxaround   = False,
        fontweight  = 'normal',
        color       = 'black',
        **kwargs
        ):
        """
        Annotate plot with the letter.
        
        Params:
        -----------
        ax: matplotlib.axes.Axes
            axis to annotate on
        iter: 
            iteration number
        x: 
            x coordinate
        y: 
            y coordinate
        fontsize: 
            fontsize; None takes font.size of the active style
        xycoords: 
            how to interpret the coordinates (from MPL)
        addit: 
            additional string to add after the letter
        condition: 
            condition to make the annotation
        zorder: 
            zorder of the annotation
        boxaround: 
            whether to put a box around the annotation
        fontweight: 
            weight of the text ('bold', 'normal', etc.)
        kwargs: 
            additional arguments for annotation
            - color : color of the text
            - weight: weight of the text
            
        Example:
        --------
        >>> Plotter.set_annotate_letter(ax, 0, x=0.1, y=0.9, fontsize=14, addit=' Test', color='red')
        """
        ax = Plotter.ax(ax)
        Plotter.set_annotate(ax, elem = panel_letter(iter) + addit, x = x, y = y, color = color, fontweight = fontweight,
                fontsize = fontsize, cond = condition, xycoords = xycoords, zorder = zorder, boxaround = boxaround, **kwargs)

    @staticmethod
    def letter(ax, index: int, text: str = '', **kwargs):
        """
        Panel letter "(a)", "(b)", ... followed by `text`, in the shared style `Plotter.LETTER_STYLE`.

        Parameters
        ----------
        index : int
            0 gives "(a)".
        text : str
            Text after the letter. A leading space is added.
        **kwargs
            Override entries of `LETTER_STYLE` (x, y, fontsize, va, ...) or pass to `set_annotate_letter`.
        """
        style = {**Plotter.LETTER_STYLE, **kwargs}
        Plotter.set_annotate_letter(ax, iter=index, addit=(' ' + text) if text else '', **style)

    @staticmethod
    def label_panels(axes, texts=None, *, start: int = 0, **kwargs):
        """
        Letter every axis in `axes` with `letter`; `texts` is an optional list of strings, one per axis.
        """
        axes = list(np.ravel(list(axes), order='C')) if not isinstance(axes, mpl.axes.Axes) else [axes]
        for i, a in enumerate(axes):
            Plotter.letter(a, start + i, texts[i] if texts is not None else '', **kwargs)

    @staticmethod
    def set_arrow(  ax,
                    start_T     : str,
                    end_T       : str,
                    xystart     : float,
                    xystart_T   : float,
                    xyend       : float,
                    xyend_T     : float,
                    arrowprops  = dict(arrowstyle="->"),
                    startcolor  = 'black',
                    endcolor    = 'black',
                    **kwargs):
        '''
        @staticmethod
        
        Make an annotation on the plot.
        - ax        :   axis to annotate on
        - start_T   :   start text
        - end_T     :   end text
        - xystart   :   x coordinate start
        - xystart_T :   x coordinate start text
        - xyend     :   x coordinate end
        - xyend_T   :   x coordinate end text
        - arrowprops:   properties of the arrow
        - startcolor:   color of the arrow at the start
        - endcolor  :   color of the arrow in the end
        - kwargs    :   additional arguments for annotation
        '''
        ax.annotate(start_T,
                xy           =   xystart,
                xytext       =   xystart_T,
                arrowprops   =   arrowprops,
                color        =   startcolor)

        ax.annotate(end_T,
                    xy       =   xyend,
                    xytext   =   xyend_T,
                    color    =   endcolor)

    @staticmethod
    def callout(ax, text: str, xy, xytext=None, *, xycoords: str = 'data', textcoords: Optional[str] = None, arrowstyle: str = '->',
        color: str = 'black', lw: float = 1.0, boxaround: bool = True, box_alpha: float = 0.85, zorder: int = 20, **kwargs,
    ):
        """Add a compact callout (text + optional arrow) to an axis."""
        ax = Plotter.ax(ax)
        if xytext is None:
            xytext = xy
        if textcoords is None:
            textcoords = xycoords

        bbox = None
        if boxaround:
            bbox = dict(facecolor='white', edgecolor='none', boxstyle='round,pad=0.25', alpha=box_alpha)

        arrowprops = None
        if xytext != xy:
            arrowprops = dict(arrowstyle=arrowstyle, color=color, lw=lw)

        return ax.annotate(text, xy=xy, xytext=xytext, xycoords=xycoords, textcoords=textcoords,
            color=color, arrowprops=arrowprops, bbox=bbox, zorder=zorder, **kwargs,
        )

    @staticmethod
    def highlight_box(
        ax, x: float, y: float, width: float, height: float,
        *,
        coords: str = 'data', edgecolor='crimson', facecolor='none', lw: float = 1.3, ls='-', alpha: float = 0.95, zorder: int = 15,
        **kwargs,
    ):
        """Draw a highlighted rectangular region in data or axes coordinates."""
        ax          = Plotter.ax(ax)
        transform   = ax.transAxes if str(coords).lower().startswith('axes') else ax.transData
        rect = Rectangle(
            (x, y),
            width,
            height,
            transform=transform,
            edgecolor=edgecolor,
            facecolor=facecolor,
            lw=lw,
            ls=ls,
            alpha=alpha,
            zorder=zorder,
            **kwargs,
        )
        ax.add_patch(rect)
        return rect

    @staticmethod
    def highlight_circle(
        ax,
        x: float,
        y: float,
        radius: float,
        *,
        coords: str = 'data',
        edgecolor='darkorange',
        facecolor='none',
        lw: float = 1.3,
        ls='-',
        alpha: float = 0.95,
        zorder: int = 15,
        **kwargs,
    ):
        """Draw a highlighted circular region in data or axes coordinates."""
        ax = Plotter.ax(ax)
        transform = ax.transAxes if str(coords).lower().startswith('axes') else ax.transData
        circ = Circle(
            (x, y),
            radius,
            transform=transform,
            edgecolor=edgecolor,
            facecolor=facecolor,
            lw=lw,
            ls=ls,
            alpha=alpha,
            zorder=zorder,
            **kwargs,
        )
        ax.add_patch(circ)
        return circ

    ##################### F I T S #####################

    @staticmethod
    def plot_fit(   ax,
                    funct,
                    x,
                    maxelems = None,
                    **kwargs):
        """ 
        @staticmethod
        
        Plots the fitting function provided by the user on a given axis using 
        the **kwargs provider afterwards.
        - ax        :   axis to annotate on
        - funct     :   function to use for the fitting
        - x         :   arguments to the function
        - maxelems  :   maximum number of points to draw (thin x/y together)
        """
        y = funct(x)
        if maxelems is not None:
            x, y = thin(np.asarray(x), np.asarray(y), max_points=maxelems)
        ax.plot(x, y, **kwargs)

    #################### L I N E S ####################

    @staticmethod
    def hline(  ax      : mpl.axes.Axes,
                val     : float,
                ls      = '--',
                lw      = 2.0,
                color   = 'black',
                label   = None,
                zorder  = 10,
                label_cond = True,
                **kwargs):
        '''
        horizontal line plotting
        '''

        color, ls, _        = Plotter._resolve_style(color, ls)
        label_cond          = Plotter._label_cond(label, label_cond)

        ax.axhline(val, ls = ls,  lw = lw,
                label = label if (label is not None and len(label) != 0 and label_cond) else None,
                color = color,
                zorder = zorder,
                **kwargs)

    @staticmethod
    def vline(  ax,
                val         : float,
                ls          = '--',
                lw          = 2.0,
                color       = 'black',
                label       = None,
                zorder      = 10,
                label_cond   = True,
                **kwargs):
        '''
        vertical line plotting
        '''
        color, ls, _        = Plotter._resolve_style(color, ls)
        label_cond          = Plotter._label_cond(label, label_cond)

        ax.axvline(val,
                ls      = ls,
                lw      = lw,
                label   = label if (label is not None and len(label) != 0 and label_cond) else None,
                color   = color,
                zorder  = zorder,
                **kwargs)

    ################## S C A T T E R ##################

    @staticmethod
    def scatter(ax, x, y, *,
        s           =   10,
        c           =   None,
        marker      =   'o',
        alpha       =   1.0,
        label       =   None,
        edgecolor   =   None,
        zorder      =   5,
        label_cond   =   True,
        linewidths  =   1.0,
        cmap        =   None,
        norm        =   None,
        vmin        =   None,
        vmax        =   None,
        plotnonfinite = False,
        clip_on     =   True,
        rasterized  =   False,
        maxelems    =   None,
        **kwargs):
        """
        Creates a scatter plot on the provided axis, styled for Nature-like plots.

        Parameters:
            ax (matplotlib.axes.Axes): The axis on which to draw the scatter plot.
            x (array-like): The x-coordinates of the points.
            y (array-like): The y-coordinates of the points.
            s (float or array-like, optional): The size of the points (default: 10).
            c (color or array-like, optional): The color of the points. When None,
                matplotlib picks the next color from the cycle (default: None).
            marker (str, optional): The shape of the points (default: 'o').
            alpha (float, optional): The transparency of the points (0.0 to 1.0, default: 1.0).
            label (str, optional): The label for the points (default: None).
            edgecolor (str or array-like, optional): The edge color of the points (default: 'white').
            zorder (int, optional): The drawing order of the points (default: 5).
            maxelems (int, optional): Maximum number of points to draw. When set,
                x/y are thinned together to at most this many evenly spaced samples
                (default: None, i.e. all points are drawn).
            **kwargs: Additional keyword arguments passed to `matplotlib.axes.Axes.scatter`.

        Example:
            scatter(ax, x_data, y_data, s=20, c='red', alpha=0.5, label='Sample Data')
        """
        if isinstance(x, (float, int)):
            x = [x]
        if isinstance(y, (float, int)):
            y = [y]

        if maxelems is not None:
            arrays  = [np.asarray(x), np.asarray(y)]
            for per_point in (s, alpha):
                if isinstance(per_point, (list, tuple, np.ndarray)):
                    arrays.append(np.asarray(per_point))
            arrays  = thin(*arrays, max_points=maxelems)
            x, y    = arrays[0], arrays[1]
            idx     = 2
            if isinstance(s, (list, tuple, np.ndarray)):
                s = arrays[idx]
                idx += 1
            if isinstance(alpha, (list, tuple, np.ndarray)):
                alpha = arrays[idx]
                idx += 1

        # override the color if it is provided in the kwargs
        if 'color' in kwargs:
            c = None

        if 'edgecolors' in kwargs:
            edgecolor = None

        # resolve indexed color/marker to concrete values
        color_resolved, _, marker = Plotter._resolve_style(c, marker=marker)
        c = color_resolved

        label_cond = Plotter._label_cond(label, label_cond)

        ax.scatter(
            x, y, linewidths=linewidths,
            s=s, c=c, marker=marker,
            alpha=alpha, label=label if label_cond else '', edgecolor=edgecolor, zorder=zorder,
            cmap=cmap, norm=norm, vmin=vmin, vmax=vmax, plotnonfinite=plotnonfinite,
            clip_on=clip_on, rasterized=rasterized, **kwargs
        )

    @staticmethod
    def tripcolor_field(
        ax,
        points,
        values,
        *,
        triangles=None,
        mask=None,
        shading: str = "gouraud",
        **kwargs,
    ):
        """
        Plot a scalar field sampled on irregular planar points using triangulation.

        This helper is meant for 2D scattered data where `imshow` is not
        appropriate because the samples do not lie on a regular rectangular grid.
        Matplotlib first builds a triangulation of the point cloud and then
        interpolates values inside each triangle.

        Typical use cases:
        - real-space lattice-site scalar fields
        - Brillouin-zone data on irregular planar k-point sets
        - any scattered 2D measurement data

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Target axis.
        points : array-like
            Sample positions shaped like `(N, 2)` or `(N, D)` with `D >= 2`.
            Only the first two Cartesian components are used.
        values : array-like
            Scalar values of length `N`.
        triangles : array-like, optional
            Explicit connectivity passed to `matplotlib.tri.Triangulation`.
        mask : array-like of bool, optional
            Triangle mask. `True` hides the corresponding triangle.
        shading : {'flat', 'gouraud'}, default='gouraud'
            Interpolation mode inside triangles.
        **kwargs
            Forwarded to `Axes.tripcolor`.

        Returns
        -------
        matplotlib.collections.Collection | None
            The created artist, or `None` if fewer than three points are given.
        """
        pts = np.asarray(points, dtype=float)
        vals = np.asarray(values)
        if pts.ndim != 2 or pts.shape[1] < 2:
            raise ValueError("points must be shaped like (N, 2) or (N, D) with D >= 2.")
        if len(pts) != len(vals):
            raise ValueError("points and values must have the same length.")
        if len(pts) < 3:
            return None

        tri = mtri.Triangulation(pts[:, 0], pts[:, 1], triangles=triangles)
        if mask is not None:
            tri.set_mask(np.asarray(mask, dtype=bool))
        return ax.tripcolor(tri, vals, shading=shading, **kwargs)

    #################### C I R C U I T S ####################

    @staticmethod
    def symmetric_norm(values, *, floor: float = 1.0e-3) -> mpl.colors.Normalize:
        """Linear normalization symmetric about zero, for a signed quantity such as a rotation angle.

        Parameters
        ----------
        values : array-like
            The signed values. The limit is the largest magnitude present, so zero sits at the centre of the colormap.
        floor : float, default=1e-3
            Smallest limit. An all-zero set keeps a finite, symmetric scale and draws as the neutral colour.

        Returns
        -------
        matplotlib.colors.Normalize
            With ``vmin = -limit`` and ``vmax = limit``.
        """
        values = np.asarray(values, dtype=float)
        limit  = float(np.max(np.abs(values))) if values.size else 0.0
        limit  = max(limit, float(floor))
        return mpl.colors.Normalize(-limit, limit)

    @staticmethod
    def _gate_arrays(layers):
        """Normalize a sequence of ``(supports, angles)`` pairs to integer supports of shape ``(n_gates, k)`` and float angles."""
        arrays = []
        for supports, angles in layers:
            angles   = np.asarray(angles, dtype=float).ravel()
            supports = np.asarray(supports, dtype=np.int64)
            if angles.size:
                supports = supports.reshape(angles.size, -1)
            arrays.append((supports, angles))
        return arrays

    @staticmethod
    def _circuit_annotation(layers, maximum: int = 8, n_sites: int | None = None) -> bool:
        """Whether the angles of ``layers`` are written beside their gates: at most ``maximum`` gates, and at most 14 sites if given."""
        count = sum(int(angles.size) for _, angles in Plotter._gate_arrays(layers))
        return count <= maximum and (n_sites is None or n_sites <= 14)

    @staticmethod
    def _gate_columns(supports: np.ndarray) -> np.ndarray:
        """Column of every gate of a layer: the first column whose earlier gate spans do not cross its own span.

        A gate occupies the closed interval from its first to its last site, so two gates share a column only when those intervals do not
        meet. Gates on nonadjacent sites therefore stay apart and their bands never overlap.
        """
        low, high = supports.min(axis=1), supports.max(axis=1)
        columns   = np.zeros(len(low), dtype=np.int64)
        taken: list[list[tuple[int, int]]] = []
        for gate in np.lexsort((high, low)):
            for index, spans in enumerate(taken):
                if all(high[gate] < first or low[gate] > last for first, last in spans):
                    spans.append((int(low[gate]), int(high[gate])))
                    columns[gate] = index
                    break
            else:
                columns[gate] = len(taken)
                taken.append([(int(low[gate]), int(high[gate]))])
        return columns

    @staticmethod
    def circuit_size(layers, n_sites: int, *, annotate=None) -> tuple[float, float]:
        """Width and height of a circuit in units of the distance between two wires.

        Parameters
        ----------
        layers : sequence of (supports, angles)
            The layers, the first applied first to a ket.
        n_sites : int
            Number of wires.
        annotate : bool, optional
            Whether the angle is written beside every gate. ``None`` writes it when the circuit holds at most 8 gates.

        Returns
        -------
        (float, float)
            Width and height for ``Axes.set_aspect("equal")``.
        """
        layers   = Plotter._gate_arrays(layers)
        annotate = Plotter._circuit_annotation(layers, n_sites=n_sites) if annotate is None else bool(annotate)
        pitch    = 1.45 if annotate else 1.05
        columns  = sum(int(Plotter._gate_columns(supports).max()) + 1 if angles.size else 1 for supports, angles in layers)
        return max(columns - 1, 0) * pitch + (1.9 if annotate else 1.3), n_sites + 0.6

    @staticmethod
    def circuit(ax, layers, n_sites: int, *, norm=None, cmap: str = "RdBu_r", annotate=None,
                layer_labels=None, site_labels: bool = True, max_annotation: int = 8):
        """Draw a sequence of rotation layers as a circuit: one wire per site, time from left to right.

        A gate is a box on every site of its support, joined by a pale band, in the colour of its angle. The gates of one layer act on
        disjoint sites, but their bands can cross the wires of other gates, so a layer takes as many columns as its gates need to stay
        apart. The horizontal axis numbers the layers and the vertical axis the sites.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The panel. Its limits, ticks, aspect and frame are set here.
        layers : sequence of (supports, angles)
            The layers, the first applied first to a ket. ``supports`` has shape ``(n_gates, k)``, one gate per row, and ``angles`` one
            value per gate, in radians.
        n_sites : int
            Number of wires.
        norm : matplotlib.colors.Normalize, optional
            Colour scale of ``angle / pi``. ``None`` takes ``symmetric_norm`` of the angles of ``layers``.
        cmap : str, default="RdBu_r"
            Diverging colormap; zero is the neutral colour.
        annotate : bool, optional
            Write ``angle / pi`` beside every gate. ``None`` writes it when the circuit holds at most ``max_annotation`` gates.
        layer_labels : sequence of str, optional
            Tick label of every layer. Default: ``1, 2, ...``.
        site_labels : bool, default=True
            Write the site number on the vertical axis.
        max_annotation : int, default=8
            Largest circuit, in gates, that is annotated by default.

        Returns
        -------
        matplotlib.cm.ScalarMappable
            The colour scale, in units of pi.
        """
        from matplotlib.patches import FancyBboxPatch, Rectangle

        layers     = Plotter._gate_arrays(layers)
        annotate   = Plotter._circuit_annotation(layers, max_annotation, n_sites) if annotate is None else bool(annotate)
        pitch      = 1.45 if annotate else 1.05
        box        = 0.55
        edge       = "0.25"
        label_size = Plotter._rc_size("legend.fontsize")
        values     = np.concatenate([angles / np.pi for _, angles in layers]) if any(a.size for _, a in layers) else np.zeros(0)
        norm       = Plotter.symmetric_norm(values) if norm is None else norm
        scale      = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        decimals   = 2 if values.size == 0 or np.max(np.abs(values)) >= 0.01 else 3

        width, _ = Plotter.circuit_size(layers, n_sites, annotate=annotate)
        left     = -0.85
        ax.hlines(np.arange(n_sites), left, left + width, color="0.75", lw=0.6, zorder=0)
        start, centers = 0.0, []
        for index, (supports, angles) in enumerate(layers):
            columns = Plotter._gate_columns(supports) if angles.size else np.zeros(0, dtype=np.int64)
            n_cols  = int(columns.max()) + 1 if columns.size else 1
            for support, angle, column in zip(supports, angles, columns, strict=True):
                x         = start + float(column) * pitch
                color     = scale.to_rgba(angle / np.pi)
                low, high = int(support.min()), int(support.max())
                if high > low:
                    ax.add_patch(FancyBboxPatch((x - box / 2.0, low - box / 2.0), box, high - low + box,
                                                boxstyle="round,pad=0.04,rounding_size=0.10", facecolor=(*color[:3], 0.30),
                                                edgecolor=edge, lw=0.5, zorder=2))
                for site in support:
                    ax.add_patch(Rectangle((x - box / 2.0, site - box / 2.0), box, box, facecolor=color, edgecolor=edge, lw=0.6, zorder=3))
                if annotate:
                    ax.annotate(Plotter._angle_text(angle / np.pi, decimals), (x + box / 2.0, (low + high) / 2.0), xytext=(3, 0),
                                textcoords="offset points", ha="left", va="center", fontsize=label_size, color="0.15", zorder=4,
                                bbox=dict(facecolor="white", edgecolor="none", pad=0.1))
            if index:
                ax.axvline(start - pitch / 2.0, color="0.85", lw=0.6, ls=(0, (1, 2)), zorder=1)
            centers.append(start + (n_cols - 1) * pitch / 2.0)
            start  += n_cols * pitch
        ax.set_xlim(left, left + width)
        ax.set_ylim(n_sites - 0.35, -0.65)
        ax.set_aspect("equal")
        ax.set_xticks(centers)
        ax.set_xticklabels(layer_labels if layer_labels is not None else [str(index + 1) for index in range(len(layers))])
        ax.set_yticks(np.arange(n_sites) if site_labels else [])
        ax.tick_params(axis="both", which="both", length=0, labelsize=label_size)
        ax.minorticks_off()
        for side in ax.spines.values():
            side.set_visible(False)
        return scale

    @staticmethod
    def _lattice_segments(first, second, period):
        """Pieces of a bond from ``first`` to ``second``: one straight line, or two halves that leave the cell when it wraps."""
        first, second = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
        step          = second - first
        short         = step - np.where((period > 0) & (np.abs(step) > period / 2.0), np.sign(step) * period, 0.0)
        if np.allclose(short, step):
            return [(first, second)]
        return [(first, first + short / 2.0), (second, second - short / 2.0)]

    @staticmethod
    def _lattice_distance(first, second, period) -> float:
        """Length of the shortest bond from ``first`` to ``second``, the periodic image taken into account."""
        step  = np.asarray(second, dtype=float) - np.asarray(first, dtype=float)
        short = step - np.where((period > 0) & (np.abs(step) > period / 2.0), np.sign(step) * period, 0.0)
        return float(np.hypot(*short))

    @staticmethod
    def _gate_arc(first, second, positions, avoid, bow: float = 0.22) -> np.ndarray:
        """Points of an arc from ``first`` to ``second`` that bows away from the nearest site not on the gate.

        A gate on two distant sites would otherwise pass over the sites between them, so the arc keeps the sites of the lattice clear.
        """
        start, end = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
        step       = end - start
        length     = float(np.hypot(*step))
        normal     = np.array([-step[1], step[0]]) / length
        middle     = (start + end) / 2.0
        control    = middle
        if avoid.size:
            best = -np.inf
            for sign in (1.0, -1.0):
                candidate = middle + sign * bow * length * normal
                clear     = float(np.min(np.hypot(*(np.asarray(positions)[avoid] - candidate).T)))
                if clear > best:
                    best, control = clear, candidate
        else:
            control = middle + bow * length * normal
        weight = np.linspace(0.0, 1.0, 33)[:, None]
        return (1.0 - weight) ** 2 * start + 2.0 * (1.0 - weight) * weight * control + weight**2 * end

    @staticmethod
    def _angle_text(value, decimals: int = 2) -> str:
        """A rotation angle in units of pi with its sign, and never a signed zero."""
        if abs(value) < 0.5 * 10.0**-decimals:
            return f"{0.0:.{decimals}f}"
        return f"{value:+.{decimals}f}"

    @staticmethod
    def _bond_scale(positions, bonds, period):
        """Length of the shortest lattice bond, which sets which gates are short enough to draw straight."""
        if bonds is not None:
            lengths = [Plotter._lattice_distance(positions[first], positions[second], period)
                       for first, second in np.asarray(bonds, dtype=np.int64).reshape(-1, 2)]
        else:
            lengths = [Plotter._lattice_distance(positions[first], positions[second], period)
                       for first in range(len(positions)) for second in range(first + 1, len(positions))]
        return min(lengths) if lengths else None

    @staticmethod
    def _gate_pieces(first, second, positions, period, typical, support):
        """Pieces of the path of a gate from ``first`` to ``second``.

        A short gate is a straight line or two halves at a periodic boundary. A gate much longer than a bond bows around the sites
        between its ends, so it never passes over them.
        """
        pieces = Plotter._lattice_segments(positions[first], positions[second], period)
        length = Plotter._lattice_distance(positions[first], positions[second], period)
        if len(pieces) == 1 and typical and length > 1.6 * typical:
            avoid = np.setdiff1d(np.arange(len(positions)), support)
            return [Plotter._gate_arc(positions[first], positions[second], positions, avoid)]
        return pieces

    @staticmethod
    def lattice_limits(layers, positions, *, bonds=None, period=None, margin: float = 0.06):
        """The x and y limits that hold every site and every gate of ``layers``, for one shared frame across panels."""
        positions = np.asarray(positions, dtype=float)
        period    = np.zeros(2) if period is None else np.asarray(period, dtype=float)
        typical   = Plotter._bond_scale(positions, bonds, period)
        points    = [positions]
        for supports, _ in Plotter._gate_arrays(layers):
            for support in supports:
                for first, second in zip(support[:-1], support[1:], strict=True):
                    points.extend(Plotter._gate_pieces(first, second, positions, period, typical, support))
        corners   = np.concatenate([np.atleast_2d(point) for point in points])
        low, high = corners.min(axis=0), corners.max(axis=0)
        span      = max(float(np.max(high - low)), 1.0)
        return (low[0] - margin * span, high[0] + margin * span), (low[1] - margin * span, high[1] + margin * span)

    @staticmethod
    def gates_on_lattice(ax, layers, positions, *, norm, cmap: str = "RdBu_r", bonds=None, period=None,
                         annotate: bool = False, site_labels: bool = True, lw: float = 3.2, halo: float = None,
                         bond_color: str = "0.85", site_color: str = "0.25", site_size: float = 14.0, limits=None):
        """Draw the gates of one or more layers on their lattice.

        The bonds of the lattice are thin neutral lines, the sites are small neutral markers, and a gate is a thick line in the colour of
        its angle from the first site of its support to the last. A gate on one site is a ring. A gate much longer than a bond bows
        around the sites between its ends. A bond that closes a periodic direction leaves the cell on one side and returns on the other,
        so the drawing never joins two sites across the whole lattice.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The panel. Its aspect, limits and frame are set here.
        layers : sequence of (supports, angles)
            The gates to draw, for example one layer per call. ``supports`` has shape ``(n_gates, k)`` and ``angles`` one value per gate.
        positions : numpy.ndarray
            Cartesian coordinates of the sites, shape ``(n_sites, 2)``.
        norm : matplotlib.colors.Normalize
            Colour scale of ``angle / pi``. Pass the scale of ``circuit`` to keep one meaning of colour across the figure.
        cmap : str, default="RdBu_r"
            Diverging colormap; zero is the neutral colour.
        bonds : array-like, optional
            Pairs of sites, shape ``(n_bonds, 2)``, the connectivity of the lattice. ``None`` draws the sites alone.
        period : sequence of float, optional
            Period along each axis; zero leaves that direction open.
        annotate : bool, default=False
            Write ``angle / pi`` above every gate.
        site_labels : bool, default=True
            Write the number of every site.
        lw, halo : float
            Width of a gate and of the thin dark outline under it, which keeps a gate of zero angle visible. ``halo`` defaults to ``lw + 1.3``.
        bond_color, site_color : str
            Colour of the lattice bonds and of the site markers.
        site_size : float
            Area of a site marker in points squared.
        limits : tuple, optional
            ``(xlim, ylim)`` shared by the panels of a figure, for example from ``lattice_limits``. ``None`` fits the layers drawn here.

        Returns
        -------
        matplotlib.cm.ScalarMappable
            The colour scale, in units of pi.
        """
        positions  = np.asarray(positions, dtype=float)
        period     = np.zeros(2) if period is None else np.asarray(period, dtype=float)
        halo       = float(lw + 1.3) if halo is None else float(halo)
        scale      = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        label_size = Plotter._rc_size("legend.fontsize")
        arrays     = Plotter._gate_arrays(layers)
        angles     = np.concatenate([a for _, a in arrays]) if any(a.size for _, a in arrays) else np.zeros(0)
        decimals   = 2 if angles.size == 0 or np.max(np.abs(angles)) >= 0.01 * np.pi else 3
        typical    = Plotter._bond_scale(positions, bonds, period)

        if bonds is not None:
            for first, second in np.asarray(bonds, dtype=np.int64).reshape(-1, 2):
                for start, end in Plotter._lattice_segments(positions[first], positions[second], period):
                    ax.plot([start[0], end[0]], [start[1], end[1]], color=bond_color, lw=0.7, solid_capstyle="round", zorder=0)
        for supports, values in arrays:
            for support, angle in zip(supports, values, strict=True):
                color = scale.to_rgba(angle / np.pi)
                if len(support) == 1:
                    ax.scatter(*positions[support[0]], s=4.0 * site_size, facecolors="none", edgecolors=[color], linewidths=2.0, zorder=2)
                    continue
                for first, second in zip(support[:-1], support[1:], strict=True):
                    pieces = [np.atleast_2d(piece) for piece in Plotter._gate_pieces(first, second, positions, period, typical, support)]
                    for piece in pieces:
                        ax.plot(piece[:, 0], piece[:, 1], color="0.25", lw=halo, solid_capstyle="round", zorder=1)
                        ax.plot(piece[:, 0], piece[:, 1], color=color, lw=lw, solid_capstyle="round", zorder=2)
                    if annotate and len(pieces) == 1:
                        middle = pieces[0][len(pieces[0]) // 2]
                        ax.annotate(Plotter._angle_text(angle / np.pi, decimals), middle, xytext=(0, 4), textcoords="offset points",
                                    ha="center", va="bottom", fontsize=label_size, color="0.15", zorder=5,
                                    bbox=dict(facecolor="white", edgecolor="none", pad=0.1))
        ax.scatter(positions[:, 0], positions[:, 1], s=site_size, color=site_color, zorder=4)
        if site_labels:
            for site, (x, y) in enumerate(positions):
                ax.annotate(str(site), (x, y), xytext=(3, 3), textcoords="offset points", fontsize=label_size, color="0.4", zorder=5,
                            bbox=dict(facecolor="white", edgecolor="none", pad=0.15))
        xlim, ylim = Plotter.lattice_limits(layers, positions, bonds=bonds, period=period) if limits is None else limits
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal")
        ax.set_axis_off()
        return scale

    #################### P L O T S ####################

    @staticmethod
    def plot(  ax, *args,
                y               = None,
                x               = None,
                ls              = '-',
                lw              = 2.0,
                color           = None,
                # label
                label           = None,
                label_cond      = True,
                # marker
                marker          = None,
                ms              = None,
                # other
                zorder          = 5,
                drawstyle       = 'default',
                markevery       = None,
                clip_on         = True,
                rasterized      = False,
                antialiased     = True,
                solid_capstyle  = None,
                solid_joinstyle = None,
                maxelems        = None,
                **kwargs):
        '''
        plot the data
        '''
        ax  = Plotter.ax(ax)
        if len(args) == 1:
            y = args[0]
        elif len(args) >= 2:
            x = args[0]
            y = args[1]

        if 'linestyle' in kwargs:
            ls = linestyleNorm(kwargs['linestyle'])
            kwargs.pop('linestyle')

        if 'linewidth' in kwargs:
            lw = kwargs['linewidth']
            kwargs.pop('linewidth')

        if 'markersize' in kwargs:
            ms = kwargs['markersize']
            kwargs.pop('markersize')

        if 'c' in kwargs:
            color = kwargs['c']
            kwargs.pop('c')

        if label is None or label == '':
            label_cond = False

        if x is None and y is None:
            x = [None]
            y = [None]
        elif x is None:
            x = np.arange(len(y))
        elif y is None:
            raise ValueError("y cannot be None if x is provided.")

        if maxelems is not None:
            x, y = thin(np.asarray(x), np.asarray(y), max_points=maxelems)

        # use the defaults
        color, ls, marker   = Plotter._resolve_style(color, ls, marker)

        line_style_kwargs = {}
        if solid_capstyle is not None:
            line_style_kwargs["solid_capstyle"] = solid_capstyle
        if solid_joinstyle is not None:
            line_style_kwargs["solid_joinstyle"] = solid_joinstyle

        if x is None and y is None:
            x = [None]
            y = [None]
        elif x is None:
            x = np.arange(len(y))
        elif y is None:
            raise ValueError("y cannot be None if x is provided.")

        ax.plot(
            x, y,
            ls=ls,
            lw=lw,
            color=color,
            label=label if label_cond else '',
            zorder=zorder,
            marker=marker,
            ms=ms,
            drawstyle=drawstyle,
            markevery=markevery,
            clip_on=clip_on,
            rasterized=rasterized,
            antialiased=antialiased,
            **line_style_kwargs,
            **kwargs
        )

    @staticmethod
    def phase_spans(ax, phases, alpha=0.06, label_y=1.01, fontsize=8, **text_kwargs):
        """
        Draw ``(start, length, label, color)`` phase spans and labels.
        """
        ax      = Plotter.ax(ax)
        artists = []
        for start, length, label, color in phases:
            if not length:
                continue
            artists.append(ax.axvspan(start, start + length, color=color, alpha=alpha))
            artists.append(ax.text(start + length / 2, label_y, label, transform=ax.get_xaxis_transform(), ha='center', fontsize=fontsize, **text_kwargs))
        return artists

    @staticmethod
    def plot_with_uncertainty(ax, x, y, error, color=None, alpha=0.15, **plot_kwargs):
        """Plot a line and shade ``y +/- error`` using the same color."""
        ax          = Plotter.ax(ax)
        Plotter.plot(ax, x, y, color=color, **plot_kwargs)
        line_color  = ax.lines[-1].get_color() if color is None else color
        return Plotter.fill_between(ax, x, np.asarray(y) - error, np.asarray(y) + error, color=line_color, alpha=alpha)

    @staticmethod
    def fill_between(
        ax,
        x,
        y1,
        y2,
        color       =   'blue',
        alpha       =   0.5,
        where       =   None,
        interpolate =   False,
        step        =   None,
        linewidth   =   0.0,
        edgecolor   =   None,
        zorder      =   4,
        clip_on     =   True,
        rasterized  =   False,
        **kwargs):
        """
        Fills the area between two curves on the provided axis.

        Parameters:
            ax (matplotlib.axes.Axes): The axis on which to fill the area.
            x (array-like): The x-coordinates of the points.
            y1 (array-like): The y-coordinates of the first curve.
            y2 (array-like): The y-coordinates of the second curve.
            color (str, optional): The color of the filled area (default: 'blue').
            alpha (float, optional): The transparency of the filled area (0.0 to 1.0, default: 0.5).
            **kwargs: Additional keyword arguments passed to `matplotlib.axes.Axes.fill_between`.

        Example:
            fill_between(ax, x_data, y1_data, y2_data, color='red', alpha=0.3)
        """
        ax = Plotter.ax(ax)
        return ax.fill_between(
            x, y1, y2, color=color, alpha=alpha,
            where=where, interpolate=interpolate, step=step,
            linewidth=linewidth, edgecolor=edgecolor,
            zorder=zorder, clip_on=clip_on, rasterized=rasterized,
            **kwargs
        )

    # ################ LOG SCALE PLOTS ################

    @staticmethod
    def semilogy(ax, x, y, ls='-', lw=1.5, color=None, label=None, marker=None, ms=None, label_cond=True, zorder=5, maxelems=None, **kwargs):
        """
        Plot with logarithmic y-axis.
        
        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Axis to plot on.
        x, y : array-like
            Data to plot.
        ls : str, default='-'
            Line style.
        lw : float, default=1.5
            Line width.
        color : str or int, optional
            Line color. If None, matplotlib picks the next color from the cycle.
            If int, uses colorsList[color].
        label : str, optional
            Legend label.
        marker : str, optional
            Marker style.
        ms : float, optional
            Marker size.
        maxelems : int, optional
            Maximum number of points to draw. When set, x/y are thinned together
            to at most this many evenly spaced samples (default: None).
        **kwargs
            Additional arguments passed to ax.semilogy.
        
        Examples
        --------
        >>> Plotter.semilogy(ax, x, np.exp(-x), color='C0', label=r'$e^{-x}$')
        """
        ax      = Plotter.ax(ax)
        color   = color     or kwargs.pop('c', None)
        ls      = ls        or kwargs.pop('linestyle', '-')
        lw      = lw        or kwargs.pop('linewidth', 1.5)
        ms      = ms        or kwargs.pop('markersize', None)
        marker  = marker    or kwargs.pop('marker', None)

        if maxelems is not None:
            x, y = thin(np.asarray(x), np.asarray(y), max_points=maxelems)

        color, ls, marker   = Plotter._resolve_style(color, ls, marker)
        label_cond          = Plotter._label_cond(label, label_cond)

        ax.semilogy(x, y, ls=ls, lw=lw, color=color, label=label if label_cond else '', marker=marker, ms=ms, zorder=zorder, **kwargs)

    @staticmethod
    def semilogx(ax, x, y, ls='-', lw=1.5, color=None, label=None, marker=None, ms=None, label_cond=True, zorder=5, maxelems=None, **kwargs):
        """
        Plot with logarithmic x-axis.
        
        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Axis to plot on.
        x, y : array-like
            Data to plot.
        ls : str, default='-'
            Line style.
        lw : float, default=1.5
            Line width.
        color : str or int, optional
            Line color. If None, matplotlib picks the next color from the cycle.
            If int, uses colorsList[color].
        label : str, optional
            Legend label.
        marker : str, optional
            Marker style.
        ms : float, optional
            Marker size.
        maxelems : int, optional
            Maximum number of points to draw. When set, x/y are thinned together
            to at most this many evenly spaced samples (default: None).
        **kwargs
            Additional arguments passed to ax.semilogx.
        
        Examples
        --------
        >>> Plotter.semilogx(ax, np.logspace(-3, 3, 100), y, color='C1')
        """
        ax = Plotter.ax(ax)
        color, ls, marker   = Plotter._resolve_style(color, ls, marker)
        label_cond          = Plotter._label_cond(label, label_cond)

        if maxelems is not None:
            x, y = thin(np.asarray(x), np.asarray(y), max_points=maxelems)

        ax.semilogx(x, y, ls=ls, lw=lw, color=color, label=label if label_cond else '', marker=marker, ms=ms, zorder=zorder, **kwargs)

    @staticmethod
    def loglog(ax, x, y, ls='-', lw=1.5, color=None, label=None, marker=None, ms=None, label_cond=True, zorder=5, maxelems=None, **kwargs):
        """
        Plot with logarithmic x and y axes.
        
        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Axis to plot on.
        x, y : array-like
            Data to plot (must be positive).
        ls : str, default='-'
            Line style.
        lw : float, default=1.5
            Line width.
        color : str or int, optional
            Line color. If None, matplotlib picks the next color from the cycle.
            If int, uses colorsList[color].
        label : str, optional
            Legend label.
        marker : str, optional
            Marker style.
        ms : float, optional
            Marker size.
        maxelems : int, optional
            Maximum number of points to draw. When set, x/y are thinned together
            to at most this many evenly spaced samples (default: None).
        **kwargs
            Additional arguments passed to ax.loglog.
        
        Examples
        --------
        >>> # Power law: y = x^(-2)
        >>> x = np.logspace(0, 3, 50)
        >>> Plotter.loglog(ax, x, x**(-2), label=r'$x^{-2}$', color='C2')
        """
        ax                  = Plotter.ax(ax)
        color, ls, marker   = Plotter._resolve_style(color, ls, marker)
        label_cond          = Plotter._label_cond(label, label_cond)

        if maxelems is not None:
            x, y = thin(np.asarray(x), np.asarray(y), max_points=maxelems)

        ax.loglog(x, y, ls=ls, lw=lw, color=color, label=label if label_cond else '', marker=marker, ms=ms, zorder=zorder, **kwargs)

    # -------------------- ERROR BARS --------------------

    @staticmethod
    def errorbar(ax, x, y, yerr=None, xerr=None, fmt='o', color=None, capsize=2, capthick=1.0, elinewidth=1.0, markersize=5, label=None, label_cond=True, alpha=1.0, zorder=5,
                 ecolor=None, errorevery=1, barsabove=False, uplims=False, lolims=False, xuplims=False, xlolims=False,
                 clip_on=True, rasterized=False, maxelems=None, **kwargs):
        """
        Plot data with error bars.
        
        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Axis to plot on.
        x, y : array-like
            Data points.
        yerr : float or array-like, optional
            Vertical error bars. Can be:
            - scalar: symmetric error for all points
            - 1D array: symmetric errors
            - 2D array (2, N): asymmetric [lower, upper] errors
        xerr : float or array-like, optional
            Horizontal error bars (same format as yerr).
        fmt : str, default='o'
            Format string for markers ('' for no markers, just error bars).
        color : str or int, optional
            Color for markers and error bars. If None, matplotlib picks the next
            color from the cycle. If int, uses colorsList[color].
        capsize : float, default=2
            Length of error bar caps.
        capthick : float, default=1.0
            Thickness of error bar caps.
        elinewidth : float, default=1.0
            Width of error bar lines.
        markersize : float, default=5
            Size of markers.
        label : str, optional
            Legend label.
        alpha : float, default=1.0
            Transparency.
        maxelems : int, optional
            Maximum number of points to draw. When set, x/y (and any array-valued
            yerr/xerr) are thinned together to at most this many evenly spaced
            samples (default: None).
        **kwargs
            Additional arguments passed to ax.errorbar.
        
        Examples
        --------
        >>> # Symmetric error
        >>> Plotter.errorbar(ax, x, y, yerr=sigma, label='Data')
        
        >>> # Asymmetric error
        >>> Plotter.errorbar(ax, x, y, yerr=[lower_err, upper_err])
        
        >>> # Error band without markers
        >>> Plotter.errorbar(ax, x, y, yerr=sigma, fmt='', elinewidth=2)
        """
        if maxelems is not None:
            arrays  = [np.asarray(x), np.asarray(y)]
            asym    = []  # (kind, name) for asymmetric (2, N) error arrays
            for name, err in (("yerr", yerr), ("xerr", xerr)):
                if isinstance(err, (list, tuple, np.ndarray)):
                    arr = np.asarray(err)
                    if arr.ndim == 2 and arr.shape[0] == 2:
                        asym.append((name, arr))
                        continue
                    arrays.append(arr)
            arrays  = thin(*arrays, max_points=maxelems)
            x, y    = arrays[0], arrays[1]
            idx     = 2
            if isinstance(yerr, (list, tuple, np.ndarray)) and not any(n == "yerr" for n, _ in asym):
                yerr = arrays[idx]
                idx += 1
            if isinstance(xerr, (list, tuple, np.ndarray)) and not any(n == "xerr" for n, _ in asym):
                xerr = arrays[idx]
                idx += 1
            for name, arr in asym:
                thin_rows = thin(arr[0], arr[1], max_points=maxelems)
                thinned   = np.vstack([thin_rows[0], thin_rows[1]])
                if name == "yerr":
                    yerr = thinned
                else:
                    xerr = thinned

        color, _, _         = Plotter._resolve_style(color)
        label_cond          = Plotter._label_cond(label, label_cond)

        ax.errorbar(x, y, yerr=yerr, xerr=xerr,
                    fmt=fmt, color=color,
                    capsize=capsize, capthick=capthick,
                    elinewidth=elinewidth, markersize=markersize,
                    label=label if label_cond else '',
                    alpha=alpha, zorder=zorder,
                    ecolor=ecolor, errorevery=errorevery, barsabove=barsabove,
                    uplims=uplims, lolims=lolims, xuplims=xuplims, xlolims=xlolims,
                    clip_on=clip_on, rasterized=rasterized, **kwargs)

    # -------------------- HISTOGRAM --------------------

    @staticmethod
    def histogram(ax, data, bins=50, density=True, histtype='stepfilled', alpha=0.7, color='C0', edgecolor='black',
                linewidth=1.0, label=None, orientation='vertical', cumulative=False, log=False, label_cond=True, zorder=5,
                weights=None, range=None, align='mid', rwidth=None, stacked=False, hatch=None,
                **kwargs):
        """
        Plot a histogram.
        
        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Axis to plot on.
        data : array-like
            Input data.
        bins : int or array-like, default=50
            Number of bins or bin edges.
        density : bool, default=True
            If True, normalize to form a probability density.
        histtype : str, default='stepfilled'
            Type of histogram: 'bar', 'barstacked', 'step', 'stepfilled'.
        alpha : float, default=0.7
            Transparency.
        color : str, default='C0'
            Fill color.
        edgecolor : str, default='black'
            Edge color.
        linewidth : float, default=1.0
            Edge line width.
        label : str, optional
            Legend label.
        orientation : str, default='vertical'
            'vertical' or 'horizontal'.
        cumulative : bool, default=False
            If True, plot cumulative histogram.
        log : bool, default=False
            If True, use log scale for counts axis.
        **kwargs
            Additional arguments passed to ax.hist.
        
        Returns
        -------
        n : array
            Histogram values.
        bins : array
            Bin edges.
        patches : list
            Patch objects.
        
        Examples
        --------
        >>> # Basic histogram
        >>> Plotter.histogram(ax, data, bins=30, label='Distribution')
        
        >>> # Step histogram (unfilled)
        >>> Plotter.histogram(ax, data, histtype='step', linewidth=2)
        
        >>> # Cumulative distribution
        >>> Plotter.histogram(ax, data, cumulative=True, density=True)
        """
        color, _, _         = Plotter._resolve_style(color)
        label_cond          = Plotter._label_cond(label, label_cond)

        return ax.hist(data, bins=bins, density=density,
                    histtype=histtype, alpha=alpha,
                    color=color, edgecolor=edgecolor,
                    linewidth=linewidth,
                    label=label if label_cond else '',
                    orientation=orientation,
                    cumulative=cumulative, log=log,
                    weights=weights, range=range, align=align, rwidth=rwidth, stacked=stacked, hatch=hatch,
                    zorder=zorder, **kwargs)

    ###################################################


    @staticmethod
    def _edges(c):
        """Cell edges from monotonic cell centers (midpoints, extrapolated at the ends)."""
        c = np.asarray(c, dtype=float)
        if len(c) == 1:
            return np.array([c[0] - 0.5, c[0] + 0.5])
        mid = 0.5 * (c[1:] + c[:-1])
        return np.concatenate([[c[0] - (mid[0] - c[0])], mid, [c[-1] + (c[-1] - mid[-1])]])

    @staticmethod
    def pcolormesh(ax, x, y, z, *, cmap='viridis', scale='linear', vmin=None, vmax=None, norm=None, centers: bool = True, rasterized: bool = True, zorder=1, **kwargs):
        """
        Heatmap of `z[iy, ix]` on a rectilinear grid.

        Parameters
        ----------
        x, y : array-like
            Cell centers (`centers=True`, lengths nx, ny) or cell edges (`centers=False`, lengths nx+1, ny+1).
        z : array-like, shape (ny, nx)
            Values.
        cmap, scale, vmin, vmax, norm
            Colormap and normalization. `norm` overrides `scale`, `vmin`, `vmax`; see `get_norm`.
            `cmap` may also be the result of `get_colormap`, which supplies both colormap and norm.
        centers : bool
            Interpretation of x and y.

        Returns
        -------
        matplotlib.collections.QuadMesh, suitable for `add_colorbar(..., mappable=mesh)`.
        """
        ax      = Plotter.ax(ax)
        z       = np.asarray(z)
        if isinstance(cmap, ColormapResult):
            cmap, norm  = cmap.cmap, (cmap.norm if norm is None else norm)
        if centers:
            x, y        = Plotter._edges(x), Plotter._edges(y)
        if norm is None:
            fin         = z[np.isfinite(z)]
            norm        = Plotter.get_norm(scale, vmin, vmax, data=fin[fin > 0] if scale == 'log' else fin)
        return ax.pcolormesh(x, y, z, cmap=cmap, norm=norm, rasterized=rasterized, zorder=zorder, **kwargs)

    @staticmethod
    def density_2d(values, bins, *, normalize: bool = True):
        """
        Histogram of the samples at every x position, as a matrix for `pcolormesh`.

        Parameters
        ----------
        values : array-like, shape (n_x, n_samples) or (n_x, ...)
            Samples at each x. Trailing axes are flattened.
        bins : int or array-like
            Bin edges (or number of bins, then over the range of the data) along the value axis.
        normalize : bool
            If True, each column sums to 1, i.e. P(value | x).

        Returns
        -------
        dens : np.ndarray, shape (n_bins, n_x)
        centers : np.ndarray, shape (n_bins,)
            Bin centers, to pass as the y argument of `pcolormesh`.
        """
        values  = np.asarray(values)
        values  = values.reshape(values.shape[0], -1)
        if np.isscalar(bins):
            bins = np.linspace(np.nanmin(values), np.nanmax(values), int(bins) + 1)
        bins    = np.asarray(bins, dtype=float)
        dens    = np.array([np.histogram(v, bins=bins)[0] for v in values]).T.astype(float)
        if normalize:
            dens /= np.maximum(dens.sum(axis=0, keepdims=True), 1.0)
        return dens, 0.5 * (bins[1:] + bins[:-1])

    @staticmethod
    def band(ax, x, y, *, q=(5, 95), axis: int = 0, color='C0', alpha=0.3, lw=1.3, ls='-', label=None, zorder=5):
        """
        Median line with a percentile band of `y` along `axis` (the sample axis).

        Parameters
        ----------
        x : array-like
            Abscissa, length `y.shape[1 - axis]`.
        y : array-like, 2D
            Samples along `axis`.
        q : (float, float)
            Lower and upper percentile of the band.
        """
        y       = np.asarray(y)
        lo, hi  = np.percentile(y, q, axis=axis)
        Plotter.fill_between(ax, x, lo, hi, color=color, alpha=alpha, zorder=zorder - 1)
        return Plotter.plot(ax, x, np.median(y, axis=axis), color=color, lw=lw, ls=ls, label=label, zorder=zorder)

    @staticmethod
    def bar(ax, x, height, *, width=0.8, color='C0', alpha=1.0, edgecolor=None, linewidth=0.0, bottom=0.0, label=None, label_cond=True,
            orientation='vertical', log=False, zorder=3, **kwargs):
        """
        Bar chart. `orientation='horizontal'` draws horizontal bars (`height` is then the bar length).

        Parameters
        ----------
        x : array-like
            Bar positions.
        height : array-like
            Bar heights.
        width : float
            Bar width in data units (thickness for horizontal bars).
        log : bool
            Log scale on the value axis.

        Returns
        -------
        matplotlib.container.BarContainer
        """
        ax          = Plotter.ax(ax)
        color, _, _ = Plotter._resolve_style(color)
        label_cond  = Plotter._label_cond(label, label_cond)
        kw          = dict(left=bottom) if orientation == 'horizontal' else dict(bottom=bottom)
        if orientation == 'horizontal':
            out     = ax.barh(x, height, height=width, color=color, alpha=alpha, edgecolor=edgecolor, linewidth=linewidth,
                              label=label if label_cond else '', log=log, zorder=zorder, **kw, **kwargs)
        else:
            out     = ax.bar(x, height, width=width, color=color, alpha=alpha, edgecolor=edgecolor, linewidth=linewidth,
                             label=label if label_cond else '', log=log, zorder=zorder, **kw, **kwargs)
        return out

    ###################################################

    @staticmethod
    def contourf(ax, x, y, z, **kwargs):
        '''
        contourf plotting
        '''
        cs = ax.contourf(x, y, z, **kwargs)
        return cs

    @staticmethod
    def grid(ax, **kwargs):
        '''
        grid plotting
        
        Kwargs include:
        - which : {'major', 'minor', 'both'}, optional, default: 'major'
            - Specifies which grid lines to apply the settings to.
        - axis : {'both', 'x', 'y'}, optional, default: 'both
            - Specifies which axis to apply the grid settings to.
        - color : color, optional
            - Color of the grid lines.
        - linestyle : str, optional
            - Style of the grid lines (e.g., '-', '--', '-.', ':').
        - linewidth : float, optional
            - Width of the grid lines.
        - alpha : float, optional
            - Transparency of the grid lines (0.0 to 1.0).
        '''
        return ax.grid(**kwargs)

    #################### T I C K S ####################




    @staticmethod
    def set_margins(ax, x=None, y=None) -> None:
        """
        Data margins as fractions of the data span, separately per side.

        ``x=(left, right)`` and ``y=(bottom, top)``; a single number is used on both sides, ``None`` leaves that axis
        unchanged. The span is the tight data range of ``ax`` and of every axis sharing it (so one call fits a shared
        row), measured in decades on a log axis. The limits are recomputed from the data each time, so repeated calls
        do not add up.
        """
        ax = Plotter.ax(ax)
        for axis, margins in (('x', x), ('y', y)):
            if margins is None:
                continue
            low_margin, high_margin = (margins, margins) if np.isscalar(margins) else margins
            ax.relim()
            ax.autoscale(enable=True, axis=axis, tight=True)
            low, high   = getattr(ax, f'get_{axis}lim')()
            log         = getattr(ax, f'get_{axis}scale')() == 'log'
            if log:
                low, high = np.log10(low), np.log10(high)
            span        = high - low
            low, high   = low - low_margin * span, high + high_margin * span
            getattr(ax, f'set_{axis}lim')((10**low, 10**high) if log else (low, high))

    @staticmethod
    def _set_limits(ax, axis: str, lim) -> None:
        """
        Set ``(low, high)`` limits of ``axis`` ('x' or 'y') under its current scale.

        A ``None`` side follows the data: the axis is autoscaled from the plotted data first (positive data only on a
        log axis, so a log axis never gets a non-positive limit), then only the given side is fixed.
        """
        low, high = lim
        if low is None or high is None:
            ax.relim()
            ax.autoscale(enable=True, axis=axis)
        getattr(ax, f'set_{axis}lim')(low, high)

    @staticmethod
    def set_ax_params(
            ax,
            # Axis specification
            which                   : str                                                           = 'both',
            # Labels
            xlabel                  : Optional[str]                                                 = None,
            ylabel                  : Optional[str]                                                 = None,
            title                   : Optional[str]                                                 = None,
            # Label styling
            fontsize                : Optional[int]                                                 = None,
            labelsize_title         : Optional[int]                                                 = None,
            labelsize_tick          : Optional[int]                                                 = None,
            labelpad                : Optional[Union[float, dict]]                                  = None,
            title_pad               : float                                                         = 10.0,
            # Label positions
            xlabel_position         : Optional[Literal['top', 'bottom']]                            = None,
            ylabel_position         : Optional[Literal['left', 'right']]                            = None,
            xlabel_pos              : Optional[Literal['top', 'bottom']]                            = None,
            ylabel_pos              : Optional[Literal['left', 'right']]                            = None,
            xlabel_coords           : Optional[Tuple[float, float]]                                 = None,
            ylabel_coords           : Optional[Tuple[float, float]]                                 = None,
            # Axis limits and scales
            xlim                    : Optional[tuple]                                               = None,
            ylim                    : Optional[tuple]                                               = None,
            xscale                  : Optional[Literal['linear', 'log', 'symlog']]                  = None,
            yscale                  : Optional[Literal['linear', 'log', 'symlog']]                  = None,
            # Ticks and tick labels
            xticks                  : Optional[Union[list, np.ndarray]]                             = None,
            yticks                  : Optional[Union[list, np.ndarray]]                             = None,
            xticklabels             : Optional[list]                                                = None,
            yticklabels             : Optional[list]                                                = None,
            xtick_opts              : Optional[dict]                                                = None,
            ytick_opts              : Optional[dict]                                                = None,
            xtickpos                : Optional[Literal['top', 'bottom', 'both', 'default', 'none']] = None,
            ytickpos                : Optional[Literal['left', 'right', 'both', 'default', 'none']] = None,
            xtick_pos               : Optional[Literal['top', 'bottom', 'both', 'default', 'none']] = None,
            ytick_pos               : Optional[Literal['left', 'right', 'both', 'default', 'none']] = None,
            tick_length_major       : Optional[float]                                               = None,
            tick_length_minor       : Optional[float]                                               = None,
            maj_tick_l              : Optional[float]                                               = None,
            min_tick_l              : Optional[float]                                               = None,
            tick_width              : Optional[float]                                               = None,
            tick_direction          : Optional[Literal['in', 'out', 'inout']]                       = None,
            # Inset
            is_inset                : Optional[bool]                                                = None,
            # Minor ticks
            show_minor_ticks        : bool                                                          = True,
            minor_tick_locator      : Optional[str]                                                 = 'auto',   # 'auto' or 'log' for log scale
            # Grid
            grid                    : Union[bool, dict, None]                                       = None,     # None: leave the grid as it is
            grid_axis               : Literal['both', 'x', 'y']                                     = 'both',   
            grid_which              : Literal['major', 'minor', 'both']                             = 'major',
            grid_style              : str                                                           = '--',
            grid_color              : Optional[str]                                                 = None,
            grid_alpha              : float                                                         = 0.3,
            grid_linewidth          : float                                                         = 0.8,
            # Spines
            show_spines             : Union[bool, dict, None]                                       = None,           # None / unset spine_*: library default on the first call only
            spine_width             : Optional[float]                                               = None,
            spine_color             : Optional[str]                                                 = None,
            # Aspect ratio                      
            aspect                  : Optional[Union[str, float]]                                   = None,
            # Tight layout                      
            tight_layout            : bool                                                          = False,
            # Legend                        
            legend                  : bool                                                          = False,
            legend_kwargs           : Optional[dict]                                                = None,
            # Advanced options                      
            invert_xaxis            : bool                                                          = False,
            invert_yaxis            : bool                                                          = False,
            auto_formatter          : bool                                                          = True,
            # label condition                           
            label_cond              : bool                                                          = True,
            label_pos               : Optional[Union[dict, str, tuple, list]]                       = None,
            tick_pos                : Optional[Union[dict, str, tuple, list]]                       = None,
            xdecade_step            : Optional[int]                                                 = None,
            ydecade_step            : Optional[int]                                                 = None,
            every                   : Optional[Union[int, dict, tuple]]                             = None,
            xevery                  : Optional[int]                                                 = None,
            yevery                  : Optional[int]                                                 = None,
            x_every                 : Optional[int]                                                 = None,
            y_every                 : Optional[int]                                                 = None,
            replace                 : Optional[Union[dict, Tuple[dict, dict]]]                      = None,
            xtick_replace           : Optional[dict]                                                = None,
            ytick_replace           : Optional[dict]                                                = None,
            hide                    : Optional[Union[list, np.ndarray, dict]]                       = None,
            xtick_hide              : Optional[Union[list, np.ndarray]]                             = None,
            ytick_hide              : Optional[Union[list, np.ndarray]]                             = None,
            step                    : Optional[Union[float, dict]]                                  = None,
            xstep                   : Optional[float]                                               = None,
            ystep                   : Optional[float]                                               = None,
            **kwargs
        ):
        r"""
        Comprehensive axis configuration method for publication-quality plots.
        
        This method provides centralized control over all major axis properties
        with sensible defaults and advanced options for fine-tuning. It integrates
        with other Plotter methods for a cohesive styling experience.
        
        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The axis object to modify.
        which : {'both', 'x', 'y'}, default='both'
            Specifies which axes to update. Allows independent configuration
            of x and y axes.
        
        **Labels and Titles**
        
        xlabel, ylabel : str, optional
            Axis labels. Set to '' to hide labels while maintaining formatting.
        title : str, optional
            Axis title.
        fontsize : int, optional
            Default font size for labels (overridable per-element).
        labelsize_title : int, optional
            Font size for title. If None, ``axes.titlesize`` of the active style, or `fontsize` when that is given.
        labelsize_tick : int, optional
            Font size of the major and minor tick labels. If None, ``xtick.labelsize`` and ``ytick.labelsize`` of the active style, or
            `fontsize` - 1 when that is given (no lower floor).
        labelpad : float or dict, optional
            Padding between label and axis. None uses matplotlib auto-spacing. Can be {'x': val, 'y': val}.
        title_pad : float, default=8.0
            Vertical padding between title and plot area.
        
        **Label Positioning**
        
        xlabel_position, ylabel_position : {'top', 'bottom'} and {'left', 'right'}, optional
            Positions of x- and y-axis labels. Aliases: `xlabel_pos`, `ylabel_pos`.
        label_pos : dict, tuple or str, optional
            Centralized label position: dict `{'x': 'top', 'y': 'right'}`, tuple `('top', 'right')`,
            or string `'top'` / `'right'`.
        
        **Axis Limits and Scales**
        
        xlim, ylim : tuple, optional
            Axis limits as (min, max). Use None for auto limits.
        xscale, yscale : {'linear', 'log', 'symlog'}, default='linear'
            Axis scale type. 'symlog' uses symmetric log scaling.
        is_inset : bool, optional
            Whether to format as an inset axis (smaller default font size, tick lengths, and spine width).
            Automatically detected if omitted.
        
        **Tick Configuration**
        
        xticks, yticks : list or np.ndarray, optional
            Explicit major tick positions. Leave None for matplotlib auto-ticks.
        xticklabels, yticklabels : list, optional
            Custom major tick labels. Must match length of ticks if provided. An empty string hides
            only that label; the corresponding tick mark remains.
        xtickpos, ytickpos : {'top', 'bottom', 'left', 'right', 'both', 'default', 'none'}, optional
            Position of ticks and their labels on x- and y-axes. Aliases: `xtick_pos`, `ytick_pos`.
        tick_pos : dict, tuple or str, optional
            Centralized tick position: dict `{'x': 'top', 'y': 'right'}`, tuple `('top', 'right')`,
            or string `'top'` / `'right'` / `'both'`.
        every, xevery, yevery : int or dict, optional
            Show only every `every`-th tick label. On log axes, sets decade step automatically.
        replace, xtick_replace, ytick_replace : dict, optional
            Replace tick labels at specific positions: `{pos: "new_label"}` (e.g. `{0: "0"}`, `{1e-6: "min"}`).
        hide, xtick_hide, ytick_hide : list or array-like, optional
            Hide tick labels at specific positions while keeping the tick mark.
        step, xstep, ystep : float or dict, optional
            Tick spacing anchored at zero (e.g. `step=0.2`).
        xdecade_step, ydecade_step : int, optional
            For log axes: major ticks at every `step`-th power of ten with $10^n$ labels, minor ticks at 2..9.
        xtick_opts, ytick_opts : dict, optional
            Additional keyword arguments forwarded to `Plotter.set_ticks`. Use `hide_ticks` to remove
            selected major marks; use `show_minor_ticks=False` to remove minor marks as well.
        grid : bool or dict
            A dict switches the grid on and sets `axis`, `which`, `style`, `color`, `alpha`, `linewidth` in one place.
        xlabel_coords, ylabel_coords : (float, float), optional
            Position of the axis label in axes fractions, as in `Plotter.set_label_cords`.
        tick_length_major, tick_length_minor, tick_width, tick_direction : float, float, float, str, optional
            Tick style. None uses publication style defaults (scaled down automatically for insets).
        maj_tick_l, min_tick_l : float, optional
            Aliases for `tick_length_major` and `tick_length_minor`.
        show_minor_ticks : bool, default=True
            Whether to show minor tick marks. This does not affect explicitly positioned major ticks.
        minor_tick_locator : {'auto', 'log'}, default='auto'
            How to locate minor ticks. 'log' uses LogLocator for log scales.
        
        **Grid Configuration**
        
        grid : bool, default=False
            Enable gridlines.
        grid_axis : {'both', 'x', 'y'}, default='both'
            Which axes to show grid on.
        grid_which : {'major', 'minor', 'both'}, default='major'
            Which ticks to grid on.
        grid_style : str, default='--'
            Line style ('-', '--', '-.', ':').
        grid_color : str, optional
            Grid color. If None, uses current axes color scheme.
        grid_alpha : float, default=0.3
            Transparency of gridlines (0=transparent, 1=opaque).
        grid_linewidth : float, default=0.8
            Width of gridlines in points.
        
        **Spine Configuration**
        
        show_spines : bool or dict, default=True
            Visibility of spines. 
            - True: show all spines
            - False: hide all spines
            - dict: {'top': bool, 'bottom': bool, 'left': bool, 'right': bool}
        spine_width : float, default=1.0
            Width of spines in points.
        spine_color : str, default='black'
            Color of spines.
        
        **Appearance**
        
        aspect : str or float, optional
            Aspect ratio ('equal', 'auto') or numeric value.
        tight_layout : bool, default=False
            Apply tight layout after configuration.
        
        **Legend**
        
        legend : bool, default=False
            Whether to display legend using set_legend().
        legend_kwargs : dict, optional
            Arguments to pass to set_legend() if legend=True.
        
        **Advanced Options**
        
        invert_xaxis, invert_yaxis : bool, default=False
            Invert the direction of the axes.
        auto_formatter : bool, default=True
            Automatically apply scientific notation formatter for large/small numbers.
        **kwargs
            Additional keyword arguments passed to matplotlib functions.
        
        Examples
        --------
        **Example 1: Basic publication-ready plot**
        
        >>> ax = plt.gca()
        >>> Plotter.set_ax_params(
        ...     ax,
        ...     xlabel=r'$x$ (nm)',
        ...     ylabel=r'Energy (eV)',
        ...     title='Band Structure',
        ...     xlim=(0, 10),
        ...     ylim=(-5, 5),
        ...     grid=True
        ... )
        
        **Example 2: Log-scale with custom ticks**
        
        >>> Plotter.set_ax_params(
        ...     ax,
        ...     xlabel='Frequency (Hz)',
        ...     ylabel='Magnitude',
        ...     yscale='log',
        ...     yticks=[1, 10, 100, 1000],
        ...     yticklabels=['1', '10', '100', '1 k'],
        ...     grid=True,
        ...     grid_which='both',
        ...     minor_tick_locator='log'
        ... )
        
        **Example 3: Detailed styling**
        
        >>> Plotter.set_ax_params(
        ...     ax,
        ...     xlabel='Temperature (K)',
        ...     ylabel=r'$\rho$ (Ω·cm)',
        ...     title='Resistivity vs Temperature',
        ...     fontsize=12,
        ...     labelsize_title=14,
        ...     labelsize_tick=10,
        ...     xlim=(0, 300),
        ...     ylim=(0, None),  # auto max
        ...     grid=True,
        ...     grid_style='--',
        ...     grid_alpha=0.4,
        ...     show_spines={'top': False, 'right': False},
        ...     spine_width=1.5,
        ...     tick_length_major=6,
        ...     legend=True,
        ...     tight_layout=True
        ... )
        
        **Example 4: Custom tick labels and positions**
        
        >>> import numpy as np
        >>> Plotter.set_ax_params(
        ...     ax,
        ...     xticks=np.linspace(0, 2*np.pi, 5),
        ...     xticklabels=['0', 'π/2', 'π', '3π/2', '2π'],
        ...     xlabel=r'Phase',
        ...     ylabel=r'$\sin(\phi)$'
        ... )
        
        **Example 5: Asymmetric spines (Nature style)**
        
        >>> Plotter.set_ax_params(
        ...     ax,
        ...     xlabel='Parameter',
        ...     ylabel='Value',
        ...     show_spines={'left': True, 'bottom': True, 'top': False, 'right': False},
        ...     grid=False,
        ...     tick_direction='out'
        ... )
        
        Notes
        -----
        - Arguments that are not passed leave the axis unchanged. The library defaults for tick size, tick width, tick direction,
          minor ticks and spines are applied only on the first call for a given axis. Later calls change only what they name.
          `grid=False` switches the grid off. `grid=None` keeps it. Log-axis minor locator and formatter are set only when the scale is passed.
        - Set `labelsize_*` to None to auto-scale relative to `fontsize`
        - Grid is best used with light colors and low alpha (0.2-0.4)
        - For log scales, minor_tick_locator='log' is recommended
        - Use `which='x'` or `which='y'` for independent axis control
        - Integrates with Plotter.set_legend() for unified styling
        
        See Also
        --------
        set_legend : Configure legend appearance
        set_tickparams : Alternative tick configuration method
        grid : Add gridlines to axis
        """
        ax = Plotter.ax(ax)

        first       = not getattr(ax, '_gp_styled', False)          # library defaults are applied once per axis
        first_tick  = not getattr(ax, '_gp_ticks_styled', False)    # tick defaults are shared with `set_tickparams`
        ax._gp_styled = ax._gp_ticks_styled = True

        if is_inset is None:
            is_inset = getattr(ax, '_is_inset', False) or (getattr(ax, '_axes_locator', None) is not None)

        if isinstance(label_cond, (bool, int)):
            label_cond_x            = label_cond
            label_cond_y            = label_cond
        elif isinstance(label_cond, dict):
            label_cond_x            = label_cond.get('x', label_cond.get('X', label_cond.get('both', True)))
            label_cond_y            = label_cond.get('y', label_cond.get('Y', label_cond.get('both', True)))
        else:
            label_cond_x            = True
            label_cond_y            = True

        # Resolve label positions
        xlabel_position = xlabel_pos or xlabel_position
        ylabel_position = ylabel_pos or ylabel_position
        if isinstance(label_pos, dict):
            xlabel_position = label_pos.get('x', label_pos.get('X', xlabel_position))
            ylabel_position = label_pos.get('y', label_pos.get('Y', ylabel_position))
        elif isinstance(label_pos, (list, tuple)) and len(label_pos) == 2:
            xlabel_position = xlabel_position or label_pos[0]
            ylabel_position = ylabel_position or label_pos[1]
        elif isinstance(label_pos, str):
            if label_pos in ('top', 'bottom'):
                xlabel_position = xlabel_position or label_pos
            elif label_pos in ('left', 'right'):
                ylabel_position = ylabel_position or label_pos

        # Resolve tick positions
        xtickpos = xtick_pos or xtickpos
        ytickpos = ytick_pos or ytickpos
        if isinstance(tick_pos, dict):
            xtickpos = tick_pos.get('x', tick_pos.get('X', xtickpos))
            ytickpos = tick_pos.get('y', tick_pos.get('Y', ytickpos))
        elif isinstance(tick_pos, (list, tuple)) and len(tick_pos) == 2:
            xtickpos = xtickpos or tick_pos[0]
            ytickpos = ytickpos or tick_pos[1]
        elif isinstance(tick_pos, str):
            if tick_pos in ('top', 'bottom'):
                xtickpos = xtickpos or tick_pos
            elif tick_pos in ('left', 'right'):
                ytickpos = ytickpos or tick_pos
            elif tick_pos in ('both', 'default', 'none'):
                xtickpos = xtickpos or tick_pos
                ytickpos = ytickpos or tick_pos

        if xtickpos is not None:
            ax.xaxis.set_ticks_position(xtickpos)
        if ytickpos is not None:
            ax.yaxis.set_ticks_position(ytickpos)

        # Resolve 'every' tick stepping across linear and log axes
        xevery = x_every or xevery
        yevery = y_every or yevery
        if isinstance(every, dict):
            xevery = every.get('x', every.get('X', xevery))
            yevery = every.get('y', every.get('Y', yevery))
        elif isinstance(every, (list, tuple)) and len(every) == 2:
            xevery = xevery or every[0]
            yevery = yevery or every[1]
        elif isinstance(every, int):
            xevery = xevery or every
            yevery = yevery or every

        if xevery is not None:
            if xscale == 'log':
                xdecade_step = xdecade_step or xevery
            else:
                xtick_opts = dict(xtick_opts or {})
                xtick_opts.setdefault('every', xevery)

        if yevery is not None:
            if yscale == 'log':
                ydecade_step = ydecade_step or yevery
            else:
                ytick_opts = dict(ytick_opts or {})
                ytick_opts.setdefault('every', yevery)

        # Resolve 'replace' and 'hide' options
        xt_rep = xtick_replace
        yt_rep = ytick_replace
        if isinstance(replace, dict):
            if any(k in ('x', 'X', 'y', 'Y') for k in replace.keys()):
                xt_rep = xt_rep or replace.get('x', replace.get('X', None))
                yt_rep = yt_rep or replace.get('y', replace.get('Y', None))
            else:
                xt_rep = xt_rep or replace
                yt_rep = yt_rep or replace

        xt_hide = xtick_hide
        yt_hide = ytick_hide
        if isinstance(hide, dict):
            xt_hide = xt_hide or hide.get('x', hide.get('X', None))
            yt_hide = yt_hide or hide.get('y', hide.get('Y', None))
        elif isinstance(hide, (list, tuple, np.ndarray)):
            xt_hide = xt_hide or hide
            yt_hide = yt_hide or hide

        # Resolve 'step'
        xs = xstep
        ys = ystep
        if isinstance(step, dict):
            xs = xs or step.get('x', step.get('X', None))
            ys = ys or step.get('y', step.get('Y', None))
        elif isinstance(step, (int, float)):
            xs = xs or step
            ys = ys or step

        if xt_rep is not None:
            xtick_opts = dict(xtick_opts or {})
            xtick_opts['replace'] = xt_rep
        if yt_rep is not None:
            ytick_opts = dict(ytick_opts or {})
            ytick_opts['replace'] = yt_rep

        if xt_hide is not None:
            xtick_opts = dict(xtick_opts or {})
            xtick_opts['hide'] = xt_hide
        if yt_hide is not None:
            ytick_opts = dict(ytick_opts or {})
            ytick_opts['hide'] = yt_hide

        if xs is not None:
            xtick_opts = dict(xtick_opts or {})
            xtick_opts['step'] = xs
        if ys is not None:
            ytick_opts = dict(ytick_opts or {})
            ytick_opts['step'] = ys

        # Resolve font sizes and tick lengths (with inset scaling if applicable)
        base_label = Plotter._rc_size('axes.labelsize')
        base_tick  = Plotter._rc_size('xtick.labelsize')
        if is_inset:
            # the sizes given to get_inset; an inset made otherwise takes the label and tick sizes of the style minus 2.5 pt
            default_fs = getattr(ax, '_inset_fontsize', max(6.0, base_label - 2.5))
            default_ts = getattr(ax, '_inset_ticksize', max(5.0, base_tick - 2.5))
        else:
            default_fs = base_label
            default_ts = base_tick

        fontsize_given      = fontsize is not None
        labelsize_tick_given = labelsize_tick is not None
        if fontsize is None:
            fontsize = default_fs
        if labelsize_title is None:
            labelsize_title = Plotter._rc_size('axes.titlesize') if (fontsize is None or not is_inset) else fontsize
        if labelsize_tick is None:
            labelsize_tick = (fontsize - 1.0) if (fontsize is not None and not is_inset and fontsize != base_label) else default_ts

        tick_sizes          = {'x': labelsize_tick, 'y': labelsize_tick}
        set_major           = first_tick or maj_tick_l is not None or tick_length_major is not None or tick_width is not None or tick_direction is not None
        set_minor           = first_tick or min_tick_l is not None or tick_length_minor is not None or tick_width is not None or tick_direction is not None
        set_size            = first_tick or fontsize_given or labelsize_tick_given
        tick_length_major   = maj_tick_l if maj_tick_l is not None else (tick_length_major if tick_length_major is not None else (2.5 if is_inset else Plotter.TICK_LENGTH_MAJOR))
        tick_length_minor   = min_tick_l if min_tick_l is not None else (tick_length_minor if tick_length_minor is not None else (1.2 if is_inset else Plotter.TICK_LENGTH_MINOR))
        tick_width          = tick_width if tick_width is not None else (0.75 if is_inset else Plotter.TICK_WIDTH)
        tick_direction      = tick_direction or Plotter.TICK_DIRECTION

        # Resolve labelpad
        if labelpad is None:
            x_labelpad = None
            y_labelpad = None
        elif isinstance(labelpad, (int, float)):
            x_labelpad = float(labelpad)
            y_labelpad = float(labelpad)
        elif isinstance(labelpad, dict):
            x_labelpad = labelpad.get('x', labelpad.get('X', None))
            y_labelpad = labelpad.get('y', labelpad.get('Y', None))
        else:
            x_labelpad = None
            y_labelpad = None

        effective_xscale = xscale or ax.get_xscale()
        effective_yscale = yscale or ax.get_yscale()

        # ===== X-AXIS CONFIGURATION =====
        if 'x' in which or 'both' in which:
            # Scale first, so that limits (and a None side of them) follow the final scale
            if xscale is not None:
                ax.set_xscale(xscale)
            effective_xscale = xscale or ax.get_xscale()

            # Limits
            if xlim is not None:
                Plotter._set_limits(ax, 'x', xlim)

            # Label position
            if xlabel_position in ['top', 'bottom']:
                ax.xaxis.set_label_position(xlabel_position)

            # Label
            if xlabel is not None and label_cond_x and xlabel != '':
                kw_x = {} if x_labelpad is None else {'labelpad': x_labelpad}
                ax.set_xlabel(
                    xlabel,
                    fontsize=fontsize,
                    **kw_x
                )

            # Decade-aligned log ticks (before custom set_ticks so replace/hide can act on them)
            if xdecade_step and effective_xscale == 'log':
                Plotter._setup_log_axis(ax.xaxis, ax.get_xlim(), xdecade_step,
                                        length_major=tick_length_major, length_minor=tick_length_minor, width=tick_width)

            # Ticks
            if xtick_opts:
                opts = dict(xtick_opts)
                if xticks is not None and 'ticks' not in opts:
                    opts['ticks'] = xticks
                if xticklabels is not None and 'labels' not in opts:
                    opts['labels'] = xticklabels
                Plotter.set_ticks(ax, 'x', **opts)
            elif xticks is not None or xticklabels is not None:
                Plotter._set_ticks_labelled(ax, 'x', xticks, xticklabels)

            # Minor ticks
            if show_minor_ticks and xscale == 'log' and minor_tick_locator == 'auto':
                ax.xaxis.set_minor_locator(plt.LogLocator(base=10.0, subs='all', numticks=100))

            # Inversion
            if invert_xaxis:
                ax.invert_xaxis()

        # ===== Y-AXIS CONFIGURATION =====
        if 'y' in which or 'both' in which:
            # Scale first, so that limits (and a None side of them) follow the final scale
            if yscale is not None:
                ax.set_yscale(yscale)
            effective_yscale = yscale or ax.get_yscale()

            # Limits
            if ylim is not None:
                Plotter._set_limits(ax, 'y', ylim)

            # Label position
            if ylabel_position in ['left', 'right']:
                ax.yaxis.set_label_position(ylabel_position)

            # Label
            if ylabel is not None and label_cond_y and ylabel != '':
                kw_y = {} if y_labelpad is None else {'labelpad': y_labelpad}
                ax.set_ylabel(
                    ylabel,
                    fontsize=fontsize,
                    **kw_y
                )

            # Decade-aligned log ticks (before custom set_ticks so replace/hide can act on them)
            if ydecade_step and effective_yscale == 'log':
                Plotter._setup_log_axis(ax.yaxis, ax.get_ylim(), ydecade_step,
                                        length_major=tick_length_major, length_minor=tick_length_minor, width=tick_width)

            # Ticks
            if ytick_opts:
                opts = dict(ytick_opts)
                if yticks is not None and 'ticks' not in opts:
                    opts['ticks'] = yticks
                if yticklabels is not None and 'labels' not in opts:
                    opts['labels'] = yticklabels
                Plotter.set_ticks(ax, 'y', **opts)
            elif yticks is not None or yticklabels is not None:
                Plotter._set_ticks_labelled(ax, 'y', yticks, yticklabels)

            # Minor ticks
            if show_minor_ticks and yscale == 'log' and minor_tick_locator == 'auto':
                ax.yaxis.set_minor_locator(plt.LogLocator(base=10.0, subs='all', numticks=100))

            # Inversion
            if invert_yaxis:
                ax.invert_yaxis()

        # ===== TITLE CONFIGURATION =====
        if title is not None and title != '':
            ax.set_title(
                title,
                fontsize=labelsize_title,
                pad=title_pad
            )

        # ===== TICK CONFIGURATION =====
        if set_major or kwargs:
            ax.tick_params(
                axis='both',
                which='major',
                length=tick_length_major,
                width=tick_width,
                direction=tick_direction,
                **kwargs
            )
        if set_size:
            for axis_name, size in tick_sizes.items():
                ax.tick_params(axis=axis_name, which='both', labelsize=size)
        if show_minor_ticks and set_minor:
            ax.tick_params(
                axis='both',
                which='minor',
                length=tick_length_minor,
                width=tick_width,
                direction=tick_direction
            )

        # ===== LABEL COORDINATES (axes fraction) =====
        if xlabel_coords is not None:
            Plotter.set_label_cords(ax, 'x', *xlabel_coords)
        if ylabel_coords is not None:
            Plotter.set_label_cords(ax, 'y', *ylabel_coords)
        # No minor ticks at all, also after the decade setup above, which installs its own minor locator.
        if not show_minor_ticks:
            for axis_name, axis in (('x', ax.xaxis), ('y', ax.yaxis)):
                if axis_name in which or 'both' in which:
                    axis.set_minor_locator(mticker.NullLocator())

        # ===== GRID CONFIGURATION =====
        if isinstance(grid, dict):          # grid=dict(axis='x', which='both', style=':', color='gray', alpha=0.3, linewidth=0.8)
            go              = dict(grid)
            grid            = True
            grid_axis       = go.get('axis', grid_axis)
            grid_which      = go.get('which', grid_which)
            grid_style      = go.get('style', grid_style)
            grid_color      = go.get('color', grid_color)
            grid_alpha      = go.get('alpha', grid_alpha)
            grid_linewidth  = go.get('linewidth', grid_linewidth)
        if grid is None:
            pass
        elif grid:
            grid_kw = {
                "axis": grid_axis,
                "which": grid_which,
                "linestyle": grid_style,
                "alpha": grid_alpha,
                "linewidth": grid_linewidth,
            }
            if grid_color is not None:
                grid_kw["color"] = grid_color
            ax.grid(True, **grid_kw)
        else:
            ax.grid(False)

        # ===== SPINE CONFIGURATION =====
        # Each spine property is set when passed, or on the first call (library default); otherwise it is left alone.
        spine_config = {'left': True, 'bottom': True, 'top': True, 'right': True}
        if isinstance(show_spines, dict):
            spine_config.update(show_spines)
        elif show_spines is not None:
            spine_config = {k: bool(show_spines) for k in spine_config}
        set_vis     = first or show_spines is not None
        set_width   = first or spine_width is not None
        set_color   = first or spine_color is not None
        width       = spine_width if spine_width is not None else (0.85 if is_inset else 1.0)
        color       = spine_color if spine_color is not None else 'black'

        for spine_name, visible in spine_config.items():
            spine = ax.spines.get(spine_name)
            if spine is None:
                continue
            if set_vis:
                spine.set_visible(visible)
            if set_width and spine.get_visible():
                spine.set_linewidth(width)
            if set_color and spine.get_visible():
                spine.set_color(color)

        # ===== ASPECT RATIO =====
        if aspect is not None:
            ax.set_aspect(aspect)

        # ===== AUTO-FORMATTER =====
        if auto_formatter:
            try:
                from matplotlib.ticker import LogFormatterSciNotation
                # Apply scientific notation for very large/small numbers if no custom ticks/locator specified
                if xscale == 'log' and not xdecade_step and not xtick_opts and xticks is None:
                    ax.xaxis.set_major_formatter(LogFormatterSciNotation())
                if yscale == 'log' and not ydecade_step and not ytick_opts and yticks is None:
                    ax.yaxis.set_major_formatter(LogFormatterSciNotation())
            except Exception:
                pass  # Graceful fallback if formatter not available

        # ===== LEGEND =====
        if legend:
            legend_kw = legend_kwargs or {}
            Plotter.set_legend(ax, **legend_kw)

        # ===== TIGHT LAYOUT =====
        if tight_layout:
            try:
                ax.figure.tight_layout()
            except Exception:
                pass  # Some backends don't support tight_layout

    # Concise alias for set_ax_params
    set = set_ax_params

    @staticmethod
    def set_log_ticks(ax, which='y', ticks=None, labels=None, *, hide=None, hide_ticks=None,
                      every=None, offset=0, fmt='{:g}', tol=1e-9, show_minor_ticks=True,
                      minor_subs='all'):
        """Set major ticks and minor ticks on one logarithmic axis.

        Empty labels and `hide` suppress text but keep major marks. `hide_ticks` removes major marks.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Target axis.
        which : {'x', 'y'}
            Axis to configure.
        ticks : array-like, optional
            Major tick positions. None keeps the axis locator's positions.
        labels : list of str, optional
            Major tick labels, in the same order as `ticks`.
        hide : array-like, optional
            Positions whose labels are hidden while their major marks remain.
        hide_ticks : array-like, optional
            Major tick positions to remove, along with their labels.
        every : int, optional
            Keep a label on every `every`-th major tick.
        offset : int, default=0
            Starting offset for `every`.
        fmt : str, default='{:g}'
            Format string for labels when `labels` is omitted.
        tol : float, default=1e-9
            Relative matching tolerance used by `hide` and `hide_ticks`.
        show_minor_ticks : bool, default=True
            Whether to show logarithmic minor marks on this axis.
        minor_subs : array-like or {'auto', 'all'}, default='all'
            Minor tick positions within each decade, passed to `LogLocator`.

        Returns
        -------
        ticks, labels
            The remaining major tick positions and their labels.
        """
        if which not in ('x', 'y'):
            raise ValueError("which must be 'x' or 'y'")
        ax = Plotter.ax(ax)
        axis = ax.xaxis if which == 'x' else ax.yaxis
        (ax.set_xscale if which == 'x' else ax.set_yscale)('log')
        if show_minor_ticks:
            axis.set_minor_locator(mticker.LogLocator(base=10.0, subs=minor_subs, numticks=100))
            axis.set_minor_formatter(mticker.NullFormatter())
        else:
            axis.set_minor_locator(mticker.NullLocator())
        return Plotter.set_ticks(ax, which, ticks, labels=labels, hide=hide, hide_ticks=hide_ticks,
                                 every=every, offset=offset, fmt=fmt, tol=tol)

    @staticmethod
    def set_xlabel(
        ax,
        xlabel,
        fontsize=None,
        labelpad=0,
        loc=None,
        x=None,
        y=None,
        coords: str = "axes",
        transform=None,
        **kwargs,
    ):
        """
        Set x-axis label with optional alignment and explicit coordinates.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Target axis.
        xlabel : str
            Label text.
        fontsize : int, optional
            Label font size.
        labelpad : float, default=0
            Padding in points.
        loc : {'left', 'center', 'right'}, optional
            Matplotlib label location argument.
        x, y : float, optional
            Explicit label coordinates (if either is provided).
        coords : {'axes', 'data'}, default='axes'
            Coordinate system used for ``x``/``y`` when ``transform`` is not provided.
        transform : matplotlib transform, optional
            Explicit transform for label coordinates.
        **kwargs
            Forwarded to ``ax.set_xlabel``.
        """
        ax = Plotter.ax(ax)
        if loc is not None:
            kwargs.setdefault("loc", loc)
        if fontsize is not None:                                # None would reset the size of an existing label
            kwargs['fontsize'] = fontsize
        ax.set_xlabel(xlabel, labelpad=labelpad if labelpad != 0 else None, **kwargs)

        if x is not None or y is not None:
            x0, y0 = ax.xaxis.get_label().get_position()
            x_set = x0 if x is None else x
            y_set = y0 if y is None else y
            t = transform
            if t is None:
                t = ax.transData if str(coords).lower() == "data" else ax.transAxes
            ax.xaxis.set_label_coords(x_set, y_set, transform=t)

    @staticmethod
    def set_ylabel(
        ax,
        ylabel,
        fontsize=None,
        labelpad=0,
        loc=None,
        x=None,
        y=None,
        coords: str = "axes",
        transform=None,
        **kwargs,
    ):
        """
        Set y-axis label with optional alignment and explicit coordinates.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Target axis.
        ylabel : str
            Label text.
        fontsize : int, optional
            Label font size.
        labelpad : float, default=0
            Padding in points.
        loc : {'bottom', 'center', 'top'}, optional
            Matplotlib label location argument.
        x, y : float, optional
            Explicit label coordinates (if either is provided).
        coords : {'axes', 'data'}, default='axes'
            Coordinate system used for ``x``/``y`` when ``transform`` is not provided.
        transform : matplotlib transform, optional
            Explicit transform for label coordinates.
        **kwargs
            Forwarded to ``ax.set_ylabel``.
        """
        ax = Plotter.ax(ax)
        if loc is not None:
            kwargs.setdefault("loc", loc)
        if fontsize is not None:                                # None would reset the size of an existing label
            kwargs['fontsize'] = fontsize
        ax.set_ylabel(ylabel, labelpad=labelpad if labelpad != 0 else None, **kwargs)

        if x is not None or y is not None:
            x0, y0 = ax.yaxis.get_label().get_position()
            x_set = x0 if x is None else x
            y_set = y0 if y is None else y
            t = transform
            if t is None:
                t = ax.transData if str(coords).lower() == "data" else ax.transAxes
            ax.yaxis.set_label_coords(x_set, y_set, transform=t)

    @staticmethod
    def set_ax_labels(  ax,
                        fontsize    =   None,
                        xlabel      =   "",
                        ylabel      =   "",
                        title       =   "",
                        xPad        =   0,
                        yPad        =   0,
                        xloc        =   None,
                        yloc        =   None,
                        xcoords     : str = "axes",
                        ycoords     : str = "axes",
                        x_pos       =   None,
                        y_pos       =   None):
        '''
        Sets the labels of the x and y axes
        '''
        ax = Plotter.ax(ax)
        if xlabel != "":
            x_kwargs = {}
            if isinstance(x_pos, (tuple, list)) and len(x_pos) == 2:
                x_kwargs.update({"x": x_pos[0], "y": x_pos[1], "coords": xcoords})
            Plotter.set_xlabel(
                ax,
                xlabel,
                fontsize=fontsize,
                labelpad=xPad,
                loc=xloc,
                **x_kwargs,
            )
        if ylabel != "":
            y_kwargs = {}
            if isinstance(y_pos, (tuple, list)) and len(y_pos) == 2:
                y_kwargs.update({"x": y_pos[0], "y": y_pos[1], "coords": ycoords})
            Plotter.set_ylabel(
                ax,
                ylabel,
                fontsize=fontsize,
                labelpad=yPad,
                loc=yloc,
                **y_kwargs,
            )
        # check the title
        if len(title) != 0:
            ax.set_title(title)

    @staticmethod
    def set_label_cords(ax,
                        which   : str,
                        inX     = 0.0,
                        inY     = 0.0,
                        **kwargs):
        '''
        Sets the coordinates of the labels
        '''
        if 'x' in which:
            ax.xaxis.set_label_coords(inX, inY, **kwargs)
        if 'y' in which:
            ax.yaxis.set_label_coords(inX, inY, **kwargs)




    @staticmethod
    def set_smart_lim(
        ax,
        *,
        which           : str = "both",             # "x", "y", or "both"
        data            : Union[np.ndarray, None] = None, # 1-D or 2-D; if None infer from artists
        margin_p        : float = 0,                # log_scale moves
        margin_m        : float = 1,                # log_scale moves
        xlim            : Union[tuple, None] = None,      # x limits
        ylim            : Union[tuple, None] = None,      # y limits
        ):
        """
        Auto-compute robust axis limits and apply them to *ax*.
        """
        if which not in ["x", "y", "both"]:
            raise ValueError(f"Invalid axis: {which}. Use 'x', 'y', or 'both'.")

        if which == 'y' or which == 'both':
            if data is not None:
                d_max   = np.max(data)
                d_max   = np.ceil(np.log10(d_max))
                d_min   = np.floor(np.log10(np.min(data[data > 0])))
                d_lim   = (10**(d_min-margin_m), 10**(d_max+margin_p))
                d_lim   = ylim if ylim is not None else d_lim
            else:
                d_lim   = ylim
            ax.set_ylim(d_lim)

        if which == 'x' or which == 'both':
            if data is not None:
                d_max   = np.max(data)
                d_max   = np.ceil(np.log10(d_max))
                d_min   = np.floor(np.log10(np.min(data[data > 0])))
                d_lim   = (10**(d_min-margin_m), 10**(d_max+margin_p))
                d_lim   = xlim if xlim is not None else d_lim
            else:
                d_lim   = xlim
            ax.set_xlim(d_lim)
        return d_lim

    #################### L A B E L ####################

    @staticmethod
    def hide_unused_panels(axes: plt.Axes, n_panels: int):
        """Hide unused panels in a subplot grid."""
        if n_panels > 1:
            for idx in range(n_panels, len(axes.flatten())):
                axes.flatten()[idx].set_visible(False)

    @staticmethod
    def labellines(ax,
                    align       = False,
                    xvals       = None,
                    yoffsets    = [],
                    zorder      = 2,
                    **kwargs):
        """
        Add labels to lines with a given slope. Uses labelLines package. 
        Args:
            - ax: Matplotlib axis object.
            - align: Align the label with the slope of the line.
            - xvals: The x values to place the labels at.
            - yoffsets: The y offsets for the labels.
            - zorder: The zorder of the labels.
        """
        if not HAS_LABELLINES or labelLines is None:
            raise ImportError("labellines package is required for Plotter.labellines. Install with: pip install labellines")
        labelLines(ax.get_lines(),
                   align    =   align,
                   xvals    =   xvals,
                   yoffsets =   yoffsets,
                   zorder   =   zorder,
                   **kwargs)

    #################### U N S E T ####################

    @staticmethod
    def unset_spines(ax,
                     top: bool = True,
                     right: bool = True,
                     bottom: Optional[bool] = None,
                     left: Optional[bool] = None):
        """
        Remove specified spines from the axis for cleaner publication-style plots.
        
        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The axes to modify.
        top : bool, default=True
            If True, REMOVE the top spine. If False, KEEP it.
        right : bool, default=True
            If True, REMOVE the right spine. If False, KEEP it.
        bottom : bool, optional
            If True, REMOVE the bottom spine. If False, show it. None (default) leaves it as it is.
        left : bool, optional
            If True, REMOVE the left spine. If False, show it. None (default) leaves it as it is.
        
        Examples
        --------
        # Nature-style (remove top and right, keep left and bottom) - DEFAULT
        >>> Plotter.unset_spines(ax)
        
        # Remove all spines (frameless plot)
        >>> Plotter.unset_spines(ax, top=True, right=True, bottom=True, left=True)
        
        # Keep all spines
        >>> Plotter.unset_spines(ax, top=False, right=False, bottom=False, left=False)
        
        # Only keep bottom spine (minimal style)
        >>> Plotter.unset_spines(ax, top=True, right=True, bottom=False, left=True)
        
        Notes
        -----
        The default settings (top=True, right=True) produce the classic 
        "Nature" or "Science" journal style with only left and bottom spines.
        """
        # True means REMOVE, so we set_visible(not param)
        for name, remove in (('top', top), ('right', right), ('bottom', bottom), ('left', left)):
            if remove is not None:                      # None leaves the spine as it is
                ax.spines[name].set_visible(not remove)

    @staticmethod
    def unset_ticks(ax,
                    xticks: bool = False,
                    yticks: bool = False,
                    xlabel: bool = False,
                    ylabel: bool = False,
                    remove_labels_only: bool = True):
        """
        Remove tick labels (and optionally tick marks) from the axis.
        
        Useful for creating clean shared-axis plots where inner panels
        don't need redundant tick labels.
        
        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The axes to modify.
        xticks : bool, default=False
            If True, REMOVE x-tick labels. If False, KEEP them.
        yticks : bool, default=False
            If True, REMOVE y-tick labels. If False, KEEP them.
        xlabel : bool, default=False
            If True, also REMOVE the x-axis label.
        ylabel : bool, default=False
            If True, also REMOVE the y-axis label.
        remove_labels_only : bool, default=True
            If True, only remove the text labels, keeping tick marks visible.
            If False, remove both the tick marks and labels.
        
        Examples
        --------
        # Remove x-tick labels for stacked plots with shared x-axis
        >>> for ax in axes[:-1]:  # All except bottom
        ...     Plotter.unset_ticks(ax, xticks=True, xlabel=True)
        
        # Remove all tick labels (keep tick marks)
        >>> Plotter.unset_ticks(ax, xticks=True, yticks=True)
        
        # Remove tick marks AND labels (completely clean)
        >>> Plotter.unset_ticks(ax, xticks=True, yticks=True, remove_labels_only=False)
        
        # Remove y-ticks and y-axis label for side-by-side shared y-axis
        >>> for ax in axes[1:]:  # All except leftmost
        ...     Plotter.unset_ticks(ax, yticks=True, ylabel=True)
        
        Notes
        -----
        This function is commonly used in combination with sharex/sharey in 
        multi-panel figures to avoid redundant labels.
        """
        if xticks:
            if remove_labels_only:
                ax.tick_params(axis='x', which='both', labelbottom=False)
            else:
                ax.tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)

        if yticks:
            if remove_labels_only:
                ax.tick_params(axis='y', which='both', labelleft=False)
            else:
                ax.tick_params(axis='y', which='both', left=False, right=False, labelleft=False)

        if xlabel:
            ax.set_xlabel('')

        if ylabel:
            ax.set_ylabel('')

    @staticmethod
    def unset_all(ax, spines: bool = True, ticks: bool = True, labels: bool = True):
        """
        Completely strip an axis of spines, ticks, and labels.
        
        Useful for image plots, heatmaps, or decorative panels where
        axis elements are not needed.
        
        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The axes to modify.
        spines : bool, default=True
            If True, remove all spines.
        ticks : bool, default=True
            If True, remove all tick marks and labels.
        labels : bool, default=True
            If True, remove axis labels.
        
        Examples
        --------
        # Completely clean axis (for images/heatmaps)
        >>> Plotter.unset_all(ax)
        
        # Keep only spines (box around plot)
        >>> Plotter.unset_all(ax, spines=False)
        """
        if spines:
            Plotter.unset_spines(ax, top=True, right=True, bottom=True, left=True)
        if ticks:
            Plotter.unset_ticks(ax, xticks=True, yticks=True, remove_labels_only=False)
        if labels:
            ax.set_xlabel('')
            ax.set_ylabel('')

    @staticmethod
    def unset_ticks_and_spines(ax, xticks: bool = True, yticks: bool = True, top: bool = True, right: bool = True, bottom: Optional[bool] = None, left: Optional[bool] = None):
        """
        Convenience method to remove both ticks and spines in one call.
        
        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The axes to modify.
        xticks : bool, default=True
            If True, REMOVE x-tick labels.
        yticks : bool, default=True
            If True, REMOVE y-tick labels.
        top, right, bottom, left : bool
            If True, REMOVE the corresponding spine.
            Defaults remove top and right (Nature-style).
        
        Examples
        --------
        # Clean Nature-style with no tick labels
        >>> Plotter.unset_ticks_and_spines(ax)
        
        # Only remove top/right spines, keep all ticks
        >>> Plotter.unset_ticks_and_spines(ax, xticks=False, yticks=False)
        """
        Plotter.unset_spines(ax, top=top, right=right, bottom=bottom, left=left)
        Plotter.unset_ticks(ax, xticks=xticks, yticks=yticks)

    ################### F O R M A T ###################

    @staticmethod
    def set_formater(ax, formater = "%.1e", axis = 'xy'):
        """Alias of :meth:`set_formatter` (historical misspelling)."""
        Plotter.set_formatter(ax, formatter=formater, axis=axis)

    @staticmethod
    def set_formatter(ax, formatter = "%.1e", axis = 'xy'):
        """Set the scientific-notation formatter on the requested axes."""
        if 'y' in axis:
            ax.yaxis.set_major_formatter(MathTextSciFormatter(formatter))
        if 'x' in axis:
            ax.xaxis.set_major_formatter(MathTextSciFormatter(formatter))

    @staticmethod
    def set_standard_formater(ax, axis = 'xy'):
        """Alias of :meth:`set_standard_formatter` (historical misspelling)."""
        Plotter.set_standard_formatter(ax, axis=axis)

    @staticmethod
    def set_standard_formatter(ax, axis = 'xy'):
        """Set standard ``%g`` major/minor formatters on the requested axes."""
        fmt = mticker.FuncFormatter(lambda x, pos: "%g" % x)
        if 'x' in axis:
            ax.xaxis.set_minor_formatter(fmt)
            ax.xaxis.set_major_formatter(fmt)
        if 'y' in axis:
            ax.yaxis.set_minor_formatter(fmt)
            ax.yaxis.set_major_formatter(fmt)

    #################### G R I D S ####################
    #
    # Grid Layout System for Complex Multi-Panel Figures
    # ===================================================
    #
    # This section provides comprehensive tools for creating complex figure layouts
    # with fine control over panel sizes, spacing, and nesting.
    #
    # KEY CONCEPTS:
    # - GridSpec: Define a grid layout with rows/columns and spacing
    # - Subplots: Individual axes within the grid
    # - Nesting: GridSpecFromSubplotSpec allows grids within grids
    #
    # COMMON WORKFLOWS:
    #
    # 1. Simple grid (equal panels):
    #    >>> fig, axes = Plotter.make_grid(2, 3, figsize=(10, 8))
    #
    # 2. Unequal panel widths:
    #    >>> fig, axes = Plotter.make_grid(1, 3, width_ratios=[2, 1, 1])
    #    # First panel is 2x wider than others
    #
    # 3. Complex nested layouts:
    #    >>> builder = Plotter.GridBuilder(figsize=(12, 8))
    #    >>> builder.add_row(ncols=1, height_ratio=1)
    #    >>> builder.add_row(ncols=3, height_ratio=2)
    #    >>> fig, axes = builder.build()
    #
    ##########################################

    # GridBuilder class for complex nested layouts
    class GridBuilder:
        """
        Builder class for creating complex figure layouts with nested grids.
        
        Use this when you need different numbers of columns in different rows,
        or complex nested arrangements that can't be achieved with a simple grid.
        
        Parameters
        ----------
        figsize : tuple, default=(10, 8)
            Figure size in inches (width, height).
        
        Examples
        --------
        Create a layout with varying column counts per row::
        
        >>> builder = Plotter.GridBuilder(figsize=(12, 8))
        >>> builder.add_row(ncols=1, height_ratio=1)     # Header row (1 panel)
        >>> builder.add_row(ncols=3, height_ratio=2)     # Main row (3 panels)
        >>> builder.add_row(ncols=2, height_ratio=1.5)   # Footer row (2 panels)
        >>> fig, axes = builder.build(wspace=0.2, hspace=0.3)
        >>> # axes = [[ax00], [ax10, ax11, ax12], [ax20, ax21]]
        
        Access axes::
        
        >>> header_ax = axes[0][0]
        >>> main_left, main_center, main_right = axes[1]
        >>> footer_left, footer_right = axes[2]
        """

        def __init__(self, figsize=(10, 8)):
            self.figsize    = figsize
            self.rows       = []

        def add_row(self, ncols: int, height_ratio: float = 1.0,
                    width_ratios: List[float] = None):
            """
            Add a row to the layout.
            
            Parameters
            ----------
            ncols : int
                Number of columns in this row.
            height_ratio : float, default=1.0
                Relative height of this row compared to others.
            width_ratios : list of float, optional
                Relative widths of columns within this row.
                If None, columns are equal width.
            
            Returns
            -------
            self : GridBuilder
                For method chaining.
            """
            if width_ratios is not None and len(width_ratios) != ncols:
                raise ValueError(f"width_ratios length ({len(width_ratios)}) must match ncols ({ncols})")
            self.rows.append({
                'ncols'         : ncols,
                'height_ratio'  : height_ratio,
                'width_ratios'  : width_ratios or [1.0] * ncols
            })
            return self

        def build(self, wspace: float = 0.2, hspace: float = 0.2,
                  left: float = 0.1, right: float = 0.95,
                  top: float = 0.95, bottom: float = 0.1):
            """
            Build the figure with the specified layout.
            
            Parameters
            ----------
            wspace : float, default=0.2
                Horizontal space between columns within rows.
            hspace : float, default=0.2
                Vertical space between rows.
            left, right, top, bottom : float
                Figure margins (fraction of figure size).
            
            Returns
            -------
            fig : matplotlib.figure.Figure
                The created figure.
            axes : list of lists
                2D list of axes, where axes[row][col] gives the axis
                at that position.
            """
            fig = plt.figure(figsize=self.figsize)

            nrows = len(self.rows)
            height_ratios = [r['height_ratio'] for r in self.rows]

            # Create outer grid (one column, multiple rows)
            outer_gs = GridSpec(nrows=nrows, ncols=1, figure=fig,
                               height_ratios=height_ratios, hspace=hspace,
                               left=left, right=right, top=top, bottom=bottom)

            axes = []
            for i, row_spec in enumerate(self.rows):
                # Create inner grid for this row
                inner_gs = GridSpecFromSubplotSpec(
                    nrows=1, ncols=row_spec['ncols'],
                    subplot_spec=outer_gs[i],
                    width_ratios=row_spec['width_ratios'],
                    wspace=wspace
                )
                row_axes = [fig.add_subplot(inner_gs[0, j]) for j in range(row_spec['ncols'])]
                axes.append(row_axes)

            return fig, axes

    @staticmethod
    def make_grid(nrows             : int,
                ncols               : int,
                figsize             : tuple = (10, 8),
                width_ratios        : List[float] = None,
                height_ratios       : List[float] = None,
                wspace              : float = 0.2,
                hspace              : float = 0.2,
                left                : float = 0.1, right: float = 0.95,
                top                 : float = 0.95, bottom: float = 0.1,
                sharex              : str = False,
                sharey              : str = False,
                panel_labels        : bool = False,
                panel_label_style   : str = 'parenthesis',
                despine             : bool = False):
        """
        Create a figure with a grid of subplots with full control over layout.
        
        This is the recommended method for creating publication-quality
        multi-panel figures with precise control over spacing and sizing.
        
        Parameters
        ----------
        nrows : int
            Number of rows.
        ncols : int
            Number of columns.
        figsize : tuple, default=(10, 8)
            Figure size in inches (width, height).
        width_ratios : list of float, optional
            Relative widths of columns. Length must equal ncols.
            Example: [2, 1, 1] makes first column 2x wider.
        height_ratios : list of float, optional
            Relative heights of rows. Length must equal nrows.
            Example: [1, 3] makes second row 3x taller.
        wspace : float, default=0.2
            Horizontal space between columns (fraction of avg width).
        hspace : float, default=0.2
            Vertical space between rows (fraction of avg height).
        left, right, top, bottom : float
            Figure margins (0 to 1, fraction of figure size).
        sharex : str or bool, default=False
            Share x-axis: 'row', 'col', 'all', or False.
        sharey : str or bool, default=False
            Share y-axis: 'row', 'col', 'all', or False.
        panel_labels : bool, default=False
            Add panel labels (a), (b), (c), etc.
        panel_label_style : str, default='parenthesis'
            Style for panel labels: 'parenthesis', 'plain', 'bold'.
        despine : bool, default=False
            Remove top and right spines (Nature-style).
        
        Returns
        -------
        fig : matplotlib.figure.Figure
            The created figure.
        axes : list of Axes
            Flat list of axes [ax0, ax1, ax2, ...], row-major order.
        
        Examples
        --------
        Basic 2x3 grid::
        
        >>> fig, axes = Plotter.make_grid(2, 3, figsize=(10, 6))
        >>> ax0, ax1, ax2, ax3, ax4, ax5 = axes
        
        Unequal column widths::
        
        >>> fig, axes = Plotter.make_grid(1, 2, width_ratios=[3, 1])
        
        Stacked panels with shared x-axis::
        
        >>> fig, axes = Plotter.make_grid(3, 1, sharex='col', hspace=0.05)
        >>> for ax in axes[:-1]:
        ...     Plotter.unset_ticks(ax, xticks=True, xlabel=True)
        
        Publication figure::
        
        >>> fig, axes = Plotter.make_grid(2, 2, figsize=(8, 8), 
        ...                               panel_labels=True, despine=True)
        """
        fig, axes = Plotter.get_subplots(
            nrows, ncols,
            sizex=figsize[0] if figsize else None,
            sizey=figsize[1] if figsize else None,
            sharex=sharex,
            sharey=sharey,
            panel_labels=panel_labels,
            width_ratios=width_ratios,
            height_ratios=height_ratios,
            wspace=wspace,
            hspace=hspace,
            left=left,
            right=right,
            top=top,
            bottom=bottom,
            despine=despine,
            constrained_layout=False,  # preserve historical manual-margin grid behavior
        )
        axes = list(axes)

        # Preserve the historical non-parenthesis panel-label styles.
        if panel_labels and panel_label_style != 'parenthesis':
            labels = 'abcdefghijklmnopqrstuvwxyz'
            for i, ax in enumerate(axes):
                if i >= len(labels):
                    break
                if panel_label_style == 'bold':
                    label = f'\\textbf{{{labels[i]}}}'
                else:  # 'plain'
                    label = labels[i]
                ax.text(-0.1, 1.05, label, transform=ax.transAxes, fontsize=12,
                        fontweight='bold', va='bottom', ha='right')

        return fig, axes

    ##########################################

    @staticmethod
    def figure(figsize: tuple = (10, 8), **kwargs) -> plt.Figure:
        """
        Create a Matplotlib figure with specified size and options.
        
        Parameters
        ----------
        figsize : tuple, default=(10, 8)
            Figure size in inches (width, height).
        **kwargs
            Additional keyword arguments passed to plt.figure().
        
        Returns
        -------
        matplotlib.figure.Figure
            The created figure object.
        
        Examples
        --------
        Basic figure creation::
        
        >>> fig = Plotter.figure(figsize=(12, 6))
        
        With additional options::
        
        >>> fig = Plotter.figure(figsize=(8, 8), dpi=150, facecolor='white')
        """
        return plt.figure(figsize=figsize, **kwargs)

    @staticmethod
    def get_grid(nrows          : int,
                ncols           : int,
                *,
                wspace          : float         = None,
                hspace          : float         = None,
                width_ratios    : List[float]   = None,
                height_ratios   : List[float]   = None,
                ax_sub          = None,
                left            : float         = None,
                right           : float         = None,
                top             : float         = None,
                bottom          : float         = None,
                figure          = None,
                **kwargs) -> GridSpec:
        """
        Create a GridSpec for flexible subplot layouts.
        
        This is the foundation for creating complex multi-panel figures with
        control over panel sizes and spacing.
        
        Parameters
        ----------
        nrows : int
            Number of rows in the grid.
        ncols : int
            Number of columns in the grid.
        wspace : float, optional
            Width space between columns (0.0 to 1.0, fraction of average axis width).
            Recommended: 0.2-0.4 for labels, 0.05-0.1 for tight layouts.
        hspace : float, optional
            Height space between rows (0.0 to 1.0, fraction of average axis height).
            Recommended: 0.2-0.4 for titles, 0.05-0.1 for tight layouts.
        width_ratios : list of float, optional
            Relative widths of columns. E.g., [2, 1, 1] makes first column 2x wider.
            Length must equal ncols.
        height_ratios : list of float, optional
            Relative heights of rows. E.g., [1, 2] makes second row 2x taller.
            Length must equal nrows.
        ax_sub : SubplotSpec, optional
            If provided, creates a nested GridSpec within this subplot.
            Use for complex layouts with grids inside grids.
        left, right, top, bottom : float, optional
            Figure margins (0.0 to 1.0). Controls space for labels.
        **kwargs
            Additional arguments passed to GridSpec.
        
        Returns
        -------
        GridSpec or GridSpecFromSubplotSpec
            The grid specification object.
        
        Examples
        --------
        Basic 2x3 grid::
        
        >>> fig = plt.figure(figsize=(12, 8))
        >>> gs  = Plotter.get_grid(2, 3, wspace=0.3, hspace=0.4)
        >>> ax0 = fig.add_subplot(gs[0, 0])  # Row 0, Col 0
        >>> ax1 = fig.add_subplot(gs[0, 1:]) # Row 0, Cols 1-2 (span)
        >>> ax2 = fig.add_subplot(gs[1, :])  # Row 1, all columns (span)
        
        Unequal widths (main panel + sidebar)::
        
        >>> gs = Plotter.get_grid(1, 2, width_ratios=[3, 1])
        >>> # First column is 3x wider than second
        
        Nested grid (inset layout)::
        
        >>> outer       = Plotter.get_grid(1, 2)
        >>> ax_left     = fig.add_subplot(outer[0])
        >>> inner       = Plotter.get_grid(2, 2, ax_sub=outer[1], wspace=0.1, hspace=0.1)
        >>> ax_inner_00 = fig.add_subplot(inner[0, 0])
        
        Control margins::
        
        >>> gs = Plotter.get_grid(2, 2, left=0.1, right=0.95, top=0.95, bottom=0.1)
        
        See Also
        --------
        get_grid_subplot    : Create subplot from GridSpec index
        get_subplots        : High-level function for simple layouts
        """
        # Validate ratios
        if width_ratios is not None and len(width_ratios) != ncols:
            raise ValueError(f"width_ratios length ({len(width_ratios)}) must equal ncols ({ncols})")
        if height_ratios is not None and len(height_ratios) != nrows:
            raise ValueError(f"height_ratios length ({len(height_ratios)}) must equal nrows ({nrows})")

        # Build kwargs for GridSpec
        gs_kwargs = {k: v for k, v in {
            'wspace'        : wspace,
            'hspace'        : hspace,
            'width_ratios'  : width_ratios,
            'height_ratios' : height_ratios,
            'left'          : left,
            'right'         : right,
            'top'           : top,
            'bottom'        : bottom,
            'figure'        : figure,
        }.items() if v is not None}
        gs_kwargs.update(kwargs)

        if ax_sub is not None:
            return GridSpecFromSubplotSpec(nrows=nrows, ncols=ncols, subplot_spec=ax_sub, **gs_kwargs)
        else:
            return GridSpec(nrows=nrows, ncols=ncols, **gs_kwargs)

    @staticmethod
    def get_grid_subplot(gs, fig, index, sharex=None, sharey=None, **kwargs):
        """
        Create a subplot from a GridSpec at the specified index.
        
        Parameters
        ----------
        gs : GridSpec
            The GridSpec object.
        fig : matplotlib.figure.Figure
            The figure to add the subplot to.
        index : int, tuple, or slice
            Position in the grid. Can be:
            - int: Linear index (0, 1, 2, ...)
            - tuple: (row, col) for single cell
            - slice/tuple with slices: For spanning multiple cells
        sharex, sharey : Axes, optional
            Share axis with another subplot. Use for aligned multi-panel figures.
        **kwargs
            Additional arguments passed to fig.add_subplot.
        
        Returns
        -------
        matplotlib.axes.Axes
            The created subplot.
        
        Examples
        --------
        Single cell by linear index::
        
            ax0 = Plotter.get_grid_subplot(gs, fig, 0)  # First cell
            ax1 = Plotter.get_grid_subplot(gs, fig, 1)  # Second cell
        
        Single cell by (row, col)::
        
            ax = fig.add_subplot(gs[1, 2])  # Row 1, Col 2
        
        Span multiple cells::
        
            ax_wide = fig.add_subplot(gs[0, :])   # Entire first row
            ax_tall = fig.add_subplot(gs[:, 0])   # Entire first column
            ax_block = fig.add_subplot(gs[0:2, 1:3])  # 2x2 block
        
        Shared axes (for aligned panels)::
        
            ax0 = Plotter.get_grid_subplot(gs, fig, 0)
            ax1 = Plotter.get_grid_subplot(gs, fig, 1, sharex=ax0)
            ax2 = Plotter.get_grid_subplot(gs, fig, 2, sharex=ax0, sharey=ax0)
            # ax1 and ax2 share x-axis with ax0; ax2 also shares y-axis
        """
        return fig.add_subplot(gs[index], sharex=sharex, sharey=sharey, **kwargs)

    @staticmethod
    def get_grid_map(nrows: int, ncols: int) -> dict:
        """
        Generate a mapping from panel labels to grid indices.
        
        Useful for referencing panels by name rather than index.
        
        Parameters
        ----------
        nrows : int
            Number of rows.
        ncols : int
            Number of columns.
        
        Returns
        -------
        dict
            Mapping with keys:
            - 'by_index': {0: (0,0), 1: (0,1), ...}
            - 'by_letter': {'a': 0, 'b': 1, ...}
            - 'by_rowcol': {(0,0): 0, (0,1): 1, ...}
            - 'grid': 2D list of indices
        
        Examples
        --------
        >>> gmap = Plotter.get_grid_map(2, 3)
        >>> gmap['by_letter']['c']  # Get index for panel 'c'
        2
        >>> gmap['by_index'][4]  # Get (row, col) for index 4
        (1, 1)
        >>> gmap['grid']  # 2D layout
        [[0, 1, 2], [3, 4, 5]]
        """
        by_index = {}
        by_letter = {}
        by_rowcol = {}
        grid = []

        idx = 0
        for row in range(nrows):
            row_list = []
            for col in range(ncols):
                by_index[idx] = (row, col)
                by_rowcol[(row, col)] = idx
                by_letter[chr(97 + idx)] = idx  # 'a', 'b', 'c', ...
                row_list.append(idx)
                idx += 1
            grid.append(row_list)

        return {
            'by_index': by_index,
            'by_letter': by_letter,
            'by_rowcol': by_rowcol,
            'grid': grid,
            'nrows': nrows,
            'ncols': ncols,
        }

    @staticmethod
    def configure_axes(ax,
                    # Visibility
                    visible: bool = True,
                    # Spines
                    spines: Union[bool, dict, str, None] = None,
                    # Ticks
                    ticks: Union[bool, dict, str, None] = None,
                    tick_labels: Union[bool, dict, str, None] = None,
                    # Labels
                    xlabel: str = None,
                    ylabel: str = None,
                    title: str = None,
                    # Scale
                    xscale: str = None,
                    yscale: str = None,
                    # Limits
                    xlim: tuple = None,
                    ylim: tuple = None,
                    # Style
                    fontsize: int = None,
                    **kwargs):
        r"""
        Configure axis visibility, spines, ticks, and labels in one call.
        
        This is a convenience function for common axis customizations.
        
        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The axis to configure.
        visible : bool, default=True
            If False, hide the entire axis (ax.axis('off')).
        spines : bool, dict, or str, optional
            Control spine visibility:
            - True: Show all spines
            - False: Hide all spines
            - 'left': Hide all except left
            - 'bottom': Hide all except bottom
            - 'minimal': Hide top and right (Nature-style)
            - dict: {'top': False, 'right': False, ...}
        ticks : bool, dict, or str, optional
            Control tick visibility:
            - True/False: Show/hide all ticks
            - 'x'/'y': Show only x/y ticks
            - dict: {'x': True, 'y': False}
        tick_labels : bool, dict, or str, default=True
            Control tick label visibility (same format as ticks).
        xlabel, ylabel, title : str, optional
            Axis labels and title.
        xscale, yscale : str, optional
            Axis scale: 'linear', 'log', 'symlog'.
        xlim, ylim : tuple, optional
            Axis limits as (min, max).
        fontsize : int, optional
            Font size for labels.
        **kwargs
            Additional arguments (e.g., labelpad).
        
        Examples
        --------
        Minimal style (no top/right spines)::
        
            Plotter.configure_axes(ax, spines='minimal', xlabel='Time', ylabel='Value')
        
        Hide axis completely (for images/heatmaps)::
        
            Plotter.configure_axes(ax, visible=False)
        
        Keep only left spine and y-ticks::
        
            Plotter.configure_axes(ax, spines='left', ticks='y', tick_labels='y')
        
        Log scale with custom limits::
        
            Plotter.configure_axes(ax, yscale='log', ylim=(1e-6, 1e0))
        
        Full configuration::
        
            Plotter.configure_axes(
                ax,
                spines='minimal',
                xlabel=r'$x$ (nm)', ylabel=r'$\\rho$ (a.u.)',
                xscale='linear', yscale='log',
                xlim=(0, 100), ylim=(1e-3, 1),
                fontsize=12
            )
        """
        if not visible:
            ax.axis('off')
            return

        # --- Spines ---
        if isinstance(spines, bool):
            for sp in ['top', 'right', 'bottom', 'left']:
                ax.spines[sp].set_visible(spines)
        elif spines == 'minimal':
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        elif spines == 'left':
            for sp in ['top', 'right', 'bottom']:
                ax.spines[sp].set_visible(False)
        elif spines == 'bottom':
            for sp in ['top', 'right', 'left']:
                ax.spines[sp].set_visible(False)
        elif isinstance(spines, dict):
            for sp, vis in spines.items():
                ax.spines[sp].set_visible(vis)

        # --- Ticks ---
        def _parse_bool_dict(val, default=True):
            if isinstance(val, bool):
                return {'x': val, 'y': val}
            elif val == 'x':
                return {'x': True, 'y': False}
            elif val == 'y':
                return {'x': False, 'y': True}
            elif isinstance(val, dict):
                return {'x': val.get('x', default), 'y': val.get('y', default)}
            return {'x': default, 'y': default}

        ticks_cfg = _parse_bool_dict(ticks)
        labels_cfg = _parse_bool_dict(tick_labels)
        if ticks is not None:
            ax.tick_params(axis='x', which='both', bottom=ticks_cfg['x'], top=ticks_cfg['x'])
            ax.tick_params(axis='y', which='both', left=ticks_cfg['y'], right=ticks_cfg['y'])
        if tick_labels is not None:
            ax.tick_params(axis='x', which='both', labelbottom=labels_cfg['x'])
            ax.tick_params(axis='y', which='both', labelleft=labels_cfg['y'])


        # --- Labels ---
        fs = fontsize or plt.rcParams.get('axes.labelsize', 10)
        if xlabel is not None:
            ax.set_xlabel(xlabel, fontsize=fs, **{k: v for k, v in kwargs.items() if 'x' in k.lower() or k == 'labelpad'})
        if ylabel is not None:
            ax.set_ylabel(ylabel, fontsize=fs, **{k: v for k, v in kwargs.items() if 'y' in k.lower() or k == 'labelpad'})
        if title is not None:
            ax.set_title(title, fontsize=fs)

        # --- Scale & Limits ---
        if xscale:
            ax.set_xscale(xscale)
        if yscale:
            ax.set_yscale(yscale)
        if xlim:
            ax.set_xlim(xlim)
        if ylim:
            ax.set_ylim(ylim)

    @staticmethod
    def disable_axis(ax, which: str = 'both'):
        """
        Disable axis components for clean images/heatmaps.
        
        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The axis to modify.
        which : str, default='both'
            What to disable:
            - 'both': Disable x and y (full axis off)
            - 'x': Disable x-axis only
            - 'y': Disable y-axis only
            - 'labels': Keep ticks but hide labels
            - 'ticks': Keep labels but hide ticks
            - 'spines': Hide all spines
        
        Examples
        --------
        >>> Plotter.disable_axis(ax)  # Completely clean
        >>> Plotter.disable_axis(ax, 'x')  # Keep y-axis
        >>> Plotter.disable_axis(ax, 'labels')  # Keep ticks, no labels
        """
        if which == 'both':
            ax.axis('off')
        elif which == 'x':
            ax.xaxis.set_visible(False)
            ax.spines['bottom'].set_visible(False)
            ax.spines['top'].set_visible(False)
        elif which == 'y':
            ax.yaxis.set_visible(False)
            ax.spines['left'].set_visible(False)
            ax.spines['right'].set_visible(False)
        elif which == 'labels':
            ax.tick_params(labelbottom=False, labelleft=False)
        elif which == 'ticks':
            ax.tick_params(bottom=False, left=False, top=False, right=False)
        elif which == 'spines':
            for sp in ax.spines.values():
                sp.set_visible(False)

    @staticmethod
    def get_grid_ax(nrows           : int,
                    ncols           : int,
                    wspace          : float = None,
                    hspace          : float = None,
                    width_ratios    : List[float] = None,
                    height_ratios   : List[float] = None,
                    ax_sub          = None,
                    **kwargs) -> Tuple[GridSpec, list]:
        """
        Get a GridSpec and an empty list for axes (convenience wrapper).
        
        Parameters
        ----------
        nrows, ncols : int
            Grid dimensions.
        wspace, hspace : float, optional
            Spacing between subplots.
        width_ratios, height_ratios : list, optional
            Relative sizes.
        ax_sub : SubplotSpec, optional
            For nested grids.
        **kwargs
            Additional GridSpec arguments.
        
        Returns
        -------
        tuple
            (GridSpec, empty_axes_list)
        
        Examples
        --------
        >>> gs, axes = Plotter.get_grid_ax(2, 3, wspace=0.3)
        >>> for i in range(6):
        ...     Plotter.app_grid_subplot(axes, gs, fig, i)
        """
        return Plotter.get_grid(nrows, ncols,
                                wspace=wspace, hspace=hspace,
                                width_ratios=width_ratios, height_ratios=height_ratios,
                                ax_sub=ax_sub, **kwargs), []

    @staticmethod
    def app_grid_subplot(axes: list, gs, fig, index: int, sharex=None, sharey=None, **kwargs):
        """
        Append a subplot to an axes list (convenience method).
        
        Parameters
        ----------
        axes : list
            List to append the new axis to.
        gs : GridSpec
            The GridSpec.
        fig : Figure
            The figure.
        index : int
            Grid index.
        sharex, sharey : Axes, optional
            Share axes with another subplot.
        **kwargs
            Additional arguments.
        
        Examples
        --------
        >>> gs, axes    = Plotter.get_grid_ax(2, 2)
        >>> fig         = plt.figure()
        >>> for i in range(4):
        ...     Plotter.app_grid_subplot(axes, gs, fig, i)
        >>> # axes is now [ax0, ax1, ax2, ax3]
        """
        axes.append(Plotter.get_grid_subplot(gs, fig, index, sharex=sharex, sharey=sharey, **kwargs))

    #################### T W I N  A X I S ####################

    @staticmethod
    def twin_axis(ax, which='y', label='', color='C1', scale='linear', lim=None, fontsize=None, labelpad=0, **kwargs):
        """
        Create a twin axis with a secondary scale.
        
        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Primary axis.
        which : str, default='y'
            Which axis to twin: 'y' creates twinx(), 'x' creates twiny().
        label : str, default=''
            Label for the secondary axis.
        color : str, default='C1'
            Color for the secondary axis (spine, ticks, label).
        scale : str, default='linear'
            Scale for secondary axis: 'linear' or 'log'.
        lim : tuple, optional
            Limits for the secondary axis.
        fontsize : int, optional
            Font size for the label.
        labelpad : float, default=0
            Padding for the label.
        **kwargs
            Additional arguments passed to set_ylabel/set_xlabel.
        
        Returns
        -------
        ax2 : matplotlib.axes.Axes
            The secondary axis.
        
        Examples
        --------
        >>> ax2 = Plotter.twin_axis(ax, which='y', label='Temperature (K)', color='red')
        >>> Plotter.plot(ax2, x, temperature, color='red')
        """
        if which == 'y':
            ax2 = ax.twinx()
            ax2.set_ylabel(label, color=color, fontsize=fontsize, labelpad=labelpad, **kwargs)
            ax2.set_yscale(scale)

            if lim is not None:
                ax2.set_ylim(lim)

            ax2.tick_params(axis='y', labelcolor=color, colors=color)
            ax2.spines['right'].set_color(color)

        else: # which == 'x'
            ax2 = ax.twiny()
            ax2.set_xlabel(label, color=color, fontsize=fontsize, labelpad=labelpad, **kwargs)
            ax2.set_xscale(scale)

            if lim is not None:
                ax2.set_xlim(lim)

            ax2.tick_params(axis='x', labelcolor=color, colors=color)
            ax2.spines['top'].set_color(color)

        return ax2

    #################### P O W E R  L A W ####################

    @staticmethod
    def power_law_guide(
        ax,
        x_range,
        exponent,
        *,
        add_label: bool = True,
        label=None,
        position='lower right',
        anchor=None,
        color='gray',
        ls='--',
        lw=1.5,
        offset_log=0,
        zorder=3,
        **kwargs
    ):
        r"""
        Add a power-law guide line to a log-log plot.
        
        Useful for showing scaling behavior (e.g., y ~ x^{-2}).
        
        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Axis with log-log scale.
        x_range : tuple
            (x_start, x_end) for the guide line.
        exponent : float
            Power-law exponent (slope in log-log).
        label : str, optional
            Label (e.g., r'$\\sim N^{-2}$'). If None, auto-generates.
        position : str, default='lower right'
            Where to anchor the line: 'lower right', 'upper left', etc.
            Ignored if `anchor` is provided.
        anchor : tuple of (float, float), optional
            Explicit (x, y) point to anchor the line through.
        color : str, default='gray'
            Line color.
        ls : str, default='--'
            Line style.
        lw : float, default=1.5
            Line width.
        offset_log : float, default=0
            Vertical offset in log10 units.
        **kwargs
            Additional arguments passed to ax.plot.
        
        Returns
        -------
        line : Line2D
            The guide line object.
        
        Examples
        --------
        >>> # Show y ~ x^{-2} scaling
        >>> Plotter.power_law_guide(ax, (10, 1000), -2, label=r'$\\sim N^{-2}$')
        """
        x0, x1      = x_range
        x           = np.array([x0, x1])

        if anchor is not None:
            xa, ya = anchor
            A = ya / (xa**exponent)
        else:
            # Determine y values based on position
            ylim        = ax.get_ylim()
            y_log_range = np.log10(ylim[1]) - np.log10(ylim[0])

            if 'lower' in position:
                y_anchor = ylim[0] * 10**(0.2 * y_log_range)
            else:  # upper
                y_anchor = ylim[1] * 10**(-0.3 * y_log_range)

            # Power law: y = A * x^exponent
            # At x0: y0 = A * x0^exponent => A = y0 / x0^exponent
            if 'right' in position:
                y0  = y_anchor * (x1/x0)**(-exponent)  # Anchor at x1
                A   = y0 / (x0**exponent)
            else:  # left
                A   = y_anchor / (x0**exponent)

        y = A * x**exponent * 10**offset_log

        if label is None and add_label:
            if exponent == int(exponent):
                label = rf'$\sim x^{{{int(exponent)}}}$'
            else:
                label = rf'$\sim x^{{{exponent:.1f}}}$'

        line, = ax.plot(x, y, color=color, ls=ls, lw=lw, label=label, zorder=zorder, **kwargs)
        return line

    #################### I N S E T ####################

    @staticmethod
    def get_inset(ax,
                position            = [0.0, 0.0, 1.0, 1.0],
                add_box             = False,
                box_alpha           = 0.5,
                box_ext             = 0.02,
                facecolor           = 'white',
                facealpha           : float = 1.0,
                zorder              = 1,
                fontsize            : Optional[float] = None,
                labelsize_tick      : Optional[float] = None,
                tick_length_major   : Optional[float] = None,
                tick_length_minor   : Optional[float] = None,
                tick_width          : Optional[float] = None,
                tick_direction      : Optional[str]   = None,
                spine_width         : Optional[float] = 0.85,
                **kwargs):
        """
        Create an inset axis within the given axis configured with publication-ready defaults.

        Parameters
        ----------
        ax : matplotlib.axes.Axes
            The parent axis.
        position : list
            [x0, y0, width, height] for the inset axis in relative coordinates.
        add_box : bool, default=False
            Whether to add a semi-transparent box around the inset.
        box_alpha : float, default=0.5
            Transparency of the box.
        box_ext : float, default=0.02
            Extension of the box beyond the inset axis.
        facecolor : str, default='white'
            Face color of the inset axes and of the optional box.
        facealpha : float, default=1.0
            Opacity of the inset axes background. Use 1.0 for an opaque inset.
        zorder : int, default=1
            Z-order of the inset axis.
        fontsize : float, optional
            Font size for inset labels. Defaults to slightly smaller than parent style.
        labelsize_tick : float, optional
            Font size for inset tick labels. Defaults to slightly smaller than parent style.
        tick_length_major : float, optional
            Major tick length for inset. Defaults to 2.5.
        tick_length_minor : float, optional
            Minor tick length for inset. Defaults to 1.2.
        tick_width : float, optional
            Tick line width for inset. Defaults to 0.75.
        tick_direction : str, optional
            Tick direction ('in', 'out', 'inout'). Defaults to 'in'.
        spine_width : float, optional
            Spine line width for inset. Defaults to 0.85.
        **kwargs
            Additional arguments passed to `Axes.inset_axes`.

        Returns
        -------
        matplotlib.axes.Axes
            The inset axis. It is placed in fractions of the parent axis, so it follows constrained and tight layouts.
        """
        # Axes.inset_axes places the inset in parent-axes fractions, so it follows any layout engine.
        ax      = Plotter.ax(ax)
        ax2     = ax.inset_axes(list(position), zorder=zorder, **kwargs)
        ax2._is_inset = True
        if facecolor is not None:
            ax2.set_facecolor(facecolor)
        ax2.patch.set_alpha(facealpha)

        base_label                                  = Plotter._rc_size('axes.labelsize')
        base_tick                                   = Plotter._rc_size('xtick.labelsize')
        ins_fs                                      = fontsize if fontsize is not None else max(6.0, base_label - 2.5)
        ins_ts                                      = labelsize_tick if labelsize_tick is not None else max(5.0, base_tick - 2.5)
        # kept on the inset: set_ax_params takes them as its inset defaults, so a later call without sizes does not reset them
        ax2._inset_fontsize, ax2._inset_ticksize    = ins_fs, ins_ts
        ins_maj_l                                   = tick_length_major if tick_length_major is not None else 2.5
        ins_min_l                                   = tick_length_minor if tick_length_minor is not None else 1.2
        ins_w                                       = tick_width if tick_width is not None else 0.75
        ins_dir                                     = tick_direction or Plotter.TICK_DIRECTION

        ax2.tick_params(axis='both', which='major', labelsize=ins_ts, length=ins_maj_l, width=ins_w, direction=ins_dir)
        ax2.tick_params(axis='both', which='minor', labelsize=ins_ts, length=ins_min_l, width=ins_w, direction=ins_dir)
        ax2.xaxis.label.set_size(ins_fs)
        ax2.yaxis.label.set_size(ins_fs)
        if spine_width is not None:
            for sp in ax2.spines.values():
                sp.set_linewidth(spine_width)

        if add_box:
            # Add a semi-transparent white box around the inset
            rect = Rectangle((-box_ext, -box_ext), 1 + 2 * box_ext, 1 + 2 * box_ext,
                             transform=ax2.transAxes, facecolor=facecolor,
                             edgecolor='none', alpha=box_alpha, zorder=zorder)
            ax2.add_patch(rect)

        return ax2

    ##################### L O O K #####################

    @staticmethod
    def set_transparency(ax, alpha = 0.0):
        """Set the background patch transparency for an axis."""
        ax.patch.set_alpha(alpha)

    ################### L E G E N D ###################

    @staticmethod
    def set_legend(ax,
                fontsize                    = None,
                frameon         : bool      = False,
                loc             : str       = 'best',
                outside         : bool      = False,
                alignment       : str       = 'left',
                markerfirst     : bool      = False,
                framealpha      : float     = 1.0,
                reverse         : bool      = False,
                style                       = None,
                labelspacing    : float     = 0.5,
                handlelength    : float     = 1.5,
                handletextpad   : float     = 0.4,
                borderpad       : float     = 0.4,
                columnspacing   : float     = 1.0,
                ncol            : int       = 1,
                per_column      : Optional[List[int]] = None,
                **kwargs):
        '''
        Sets the legend with a preferred style for publication-quality plots.

        Parameters:
        - ax              : Axis to which the legend will be added.
        - fontsize        : Font size of the legend labels.
        - frameon         : Whether to draw a frame around the legend.
        - loc             : Location of the legend ('best', 'upper right', etc.).
        - outside         : Put the legend outside the right edge of the axis. ``loc`` stays the anchor inside the
                            legend box; the default anchor is upper left at ``(1.02, 1.0)``. Pass ``bbox_to_anchor``
                            in ``kwargs`` to move it.
        - alignment       : Alignment of the legend title and of the block of columns in the legend box ('left', 'center', 'right').
                            The entries inside a column follow ``markerfirst``: handle first aligns them left, label first aligns
                            them right (handles in one vertical line on the right).
        - markerfirst     : Whether the marker or label appears first in the legend.
        - framealpha      : Transparency of the legend frame (1.0 is opaque).
        - reverse         : Reverse the order of legend items.
        - style           : Predefined style for the legend ('minimal', 'boxed', etc.).
        - labelspacing    : Vertical space between legend entries.
        - handlelength    : Length of the legend markers.
        - handletextpad   : Space between legend markers and text.
        - borderpad       : Padding inside the legend box.
        - columnspacing   : Spacing between legend columns.
        - ncol            : Number of columns in the legend.
        - per_column      : Number of entries in each column, in order (e.g. [3, 1]); sets the number of columns and pads the
                            shorter columns with invisible blank entries. Must sum to the number of legend entries.
        - kwargs          : Additional arguments passed to `ax.legend()`.
        '''
        ax = Plotter.ax(ax)
        if isinstance(ax, IgnoredAxis):
            return None

        # Get legend handles and labels
        handles, labels = ax.get_legend_handles_labels()
        if reverse:
            handles = handles[::-1]
            labels = labels[::-1]

        # Apply predefined styles
        if style == 'minimal':
            frameon = False
            fontsize = fontsize or 10
            loc = loc or 'best'
        elif style == 'boxed':
            frameon = True
            framealpha = 0.9
            loc = loc or 'upper right'
        elif style == 'publication':
            frameon = True
            framealpha = 1.0
            loc = loc or 'best'
            fontsize = fontsize or 12
            handlelength = 1.0
            handletextpad = 0.5
            labelspacing = 0.4
            columnspacing = 1.2
            ncol = 1

        # Columns of given lengths: matplotlib fills columns top to bottom with equal lengths, so pad each column with blanks to the longest
        if per_column is not None:
            if sum(per_column) != len(handles):
                raise ValueError(f"per_column {list(per_column)} holds {sum(per_column)} entries, the legend has {len(handles)}")
            if kwargs.pop('ncols', len(per_column)) != len(per_column):
                raise ValueError("ncols contradicts per_column; give only per_column")
            rows, start         = max(per_column), 0
            padded_h, padded_l  = [], []
            for count in per_column:
                padded_h       += handles[start:start + count] + [Rectangle((0, 0), 0, 0, visible=False)] * (rows - count)
                padded_l       += labels[start:start + count] + [''] * (rows - count)
                start          += count
            handles, labels, ncol = padded_h, padded_l, len(per_column)

        if outside:
            loc = 'upper left' if loc == 'best' else loc
            kwargs.setdefault('bbox_to_anchor', (1.02, 1.0))

        # Set legend
        legend = ax.legend(
            handles,
            labels,
            fontsize=fontsize,
            frameon=frameon,
            loc=loc,
            alignment=alignment,
            markerfirst=markerfirst,
            framealpha=framealpha,
            labelspacing=labelspacing,
            handlelength=handlelength,
            handletextpad=handletextpad,
            borderpad=borderpad,
            columnspacing=columnspacing,
            ncol=ncol,
            **kwargs
        )
        return legend

    @staticmethod
    def set_legend_custom(  ax,
                            conditions  : list,
                            fontsize    = None,
                            frameon     = False,
                            loc         = 'best',
                            alignment   = 'left',
                            markerfirst = False,
                            framealpha  = 1.0,
                            reverse     = False,
                            **kwargs):
        '''
        Set the legend with custom conditions for the labels
        - ax        :   axis to use
        - conditions:   list of conditions
        - fontsize  :   fontsize
        - frameon   :   frame on or off
        - loc       :   location of the legend
        - alignment :   alignment of the legend
        - markerfirst:  marker first or not
        - framealpha:   alpha of the frame
        '''
        ax = Plotter.ax(ax)
        if isinstance(ax, IgnoredAxis):
            return None

        lines, labels   = ax.get_legend_handles_labels()

        # go through the conditions'
        lbl_idx         = []
        for idx in range(len(labels)):
            for cond in conditions:
                if cond(labels[idx]):
                    lbl_idx.append(idx)
                    break

        # set the legend
        ax.legend([lines[idx] for idx in lbl_idx],
                  [labels[idx] for idx in lbl_idx],
                  fontsize      = fontsize,
                  frameon       = frameon,
                  loc           = loc,
                  markerfirst   = markerfirst,
                  framealpha    = framealpha,
                  **kwargs)

    @staticmethod
    def figure_legend(fig, axes=None, *, unique=True, **kwargs):
        """Place one legend on ``fig`` from the labelled handles of ``axes``.

        Parameters
        ----------
        fig : matplotlib.figure.Figure
            Figure that receives the legend.
        axes : axis or sequence of axes, optional
            Panels whose handles are collected. None uses every axis of ``fig``.
        unique : bool, default=True
            Keep only the first handle for each label, so panels that share a legend do not repeat it.
        **kwargs
            Forwarded to ``fig.legend``.

        Returns
        -------
        matplotlib.legend.Legend
        """
        axes       = fig.axes if axes is None else Plotter.ensure_list(axes)
        handles    = []
        labels     = []
        for ax in axes:
            axis_handles, axis_labels = ax.get_legend_handles_labels()
            for handle, label in zip(axis_handles, axis_labels):
                if unique and label in labels:
                    continue
                handles.append(handle)
                labels.append(label)
        return fig.legend(handles, labels, **kwargs)

    ######### S U B A X S #########

    @staticmethod
    def get_subplots(   nrows           =   1,
                        ncols           =   1,
                        sizex           =   None,                   # configured width [in] OR list of per-col ratios
                        sizey           =   None,                   # configured height [in] OR list of per-row ratios
                        sizex_def       =   3,                      # inches per unit of sizex ratio (if sizex is a sequence)
                        sizey_def       =   3,                      # inches per unit of sizey ratio (if sizey is a sequence)
                        annot_x_pos     =   None,                   # position for annotation - x
                        annot_y_pos     =   None,                   # position for annotation - y
                        panel_labels    =   False,
                        single_if_1     =   False,                  # if True, return ax instead of [ax] when nrows=ncols=1
                        share_x         =   False,
                        share_y         =   False,
                        width_ratios    =   None,                   # list of relative widths for columns (overrides sizex if provided)
                        height_ratios   =   None,                   # list of relative heights for rows (overrides sizey if provided)
                        constrained_layout = None,                  # explicit layout-engine override
                        tight_layout    =   False,                  # call fig.tight_layout() at the end
                        layout          =   None,                   # mpl>=3.6 layout engine, e.g. 'constrained', 'tight'
                        mosaic          =   None,                   # subplot_mosaic specification
                        spans           =   None,                   # dict[name] -> span spec on nrows x ncols grid
                        named_panels    =   None,                   # names for regular grid panels
                        **kwargs) -> Tuple[plt.Figure, AxesList]:
        """
        Create subplot layouts and return a list-like ``AxesList`` wrapper.

        Parameters
        ----------
        nrows, ncols : int, default=(1, 1)
            Grid shape used for regular subplot creation and for ``spans``.
        sizex, sizey : float or sequence, optional
            Figure width/height in inches, or ratio sequences per column/row.
            Omitted dimensions use figure.figsize set by configure_style.
        sizex_def, sizey_def : float, default=3
            Inch scaling used when ``sizex``/``sizey`` are ratio sequences.
        annot_x_pos, annot_y_pos : float or sequence, optional
            Position(s) for panel label annotations in axes-fraction units.
        panel_labels : bool or sequence, default=False
            If truthy, annotate each axis with labels (auto or user-provided).
        single_if_1 : bool, default=False
            If True and only one axis is created, return that axis instead of
            an ``AxesList``.
        share_x, share_y : bool, default=False
            Share x/y axes across created panels.
        width_ratios, height_ratios : sequence, optional
            GridSpec ratios overriding ratios inferred from ``sizex``/``sizey``.
        constrained_layout : bool, optional
            Explicitly control constrained layout engine.
        tight_layout : bool, default=False
            Call ``fig.tight_layout()`` after creation (when compatible).
        layout : str, optional
            Matplotlib layout engine name (e.g. ``'constrained'``, ``'tight'``).
        mosaic : subplot-mosaic spec, optional
            Use ``plt.subplot_mosaic`` with named panels.
        spans : dict, optional
            Named span panels on a regular grid.
            Example: ``{'main': (0, 2, 0, 3), 'side': (0, 2, 3, 4)}``.
        named_panels : sequence or dict, optional
            Panel aliases for regular grids or mosaic alias remapping.
        **kwargs : dict
            Forwarded Matplotlib options. Common keys include:
            ``dpi``, ``subplot_kw``, ``gridspec_kw``, ``hspace``, ``wspace``,
            ``left/right/top/bottom``, ``grid``, ``grid_kws``, ``despine``,
            ``axis_off``, ``suptitle``, ``suptitle_kws``, ``post_hook``.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Created figure.
        axes : AxesList or matplotlib.axes.Axes
            ``AxesList`` wrapper (list-compatible, grid-aware, named-panel
            access). Returns single axis only when ``single_if_1=True``.

        Notes
        -----
        ``AxesList`` supports:
        - list operations (iterate, append-like access, slicing)
        - grid indexing: ``axes[row, col]``
        - named access: ``axes['main']``
        - helpers: ``row()``, ``col()``, ``span()``, ``select()``, ``apply()``

        Examples
        --------
        Standard grid:
        ``fig, axes = Plotter.get_subplots(2, 3, sizex=9, sizey=5)``
        ``axes[1, 2].plot(x, y)``

        Named aliases:
        ``fig, axes = Plotter.get_subplots(1, 3, named_panels=['left', 'mid', 'right'])``
        ``axes['mid'].set_title('Center')``

        Mosaic:
        ``fig, axes = Plotter.get_subplots(mosaic=[['A', 'A', 'B'], ['C', 'D', 'D']])``
        ``axes['A'].plot(x, y)``

        Spans:
        ``fig, axes = Plotter.get_subplots(nrows=3, ncols=4, spans={'main': (0, 2, 0, 3), 'side': (0, 2, 3, 4), 'bottom': (2, 3, 0, 4)})``
        ``axes['main'].plot(x, y)``
        """

        sizex           = mpl.rcParams["figure.figsize"][0] if sizex is None else sizex
        sizey           = mpl.rcParams["figure.figsize"][1] if sizey is None else sizey

        #! Extract utility kwargs (do not pass to plt.subplots)
        gridspec_kw     = dict(kwargs.pop('gridspec_kw', {}) or {})
        subplot_kw      = dict(kwargs.pop('subplot_kw', {}) or {})
        panel_labels    = kwargs.pop('panel_labels', None)         # True or list/tuple of labels
        grid_on         = kwargs.pop('grid', False)
        grid_kws        = dict(kwargs.pop('grid_kws', {}) or {})
        despine         = kwargs.pop('despine', False)
        axis_off        = kwargs.pop('axis_off', False)
        suptitle        = kwargs.pop('suptitle', None)
        suptitle_kws    = dict(kwargs.pop('suptitle_kws', {}) or {})
        post_hook       = kwargs.pop('post_hook', None)
        width_ratios    = kwargs.pop('width_ratios', width_ratios)
        height_ratios   = kwargs.pop('height_ratios', height_ratios)
        share_x         = kwargs.pop('sharex', share_x)
        share_y         = kwargs.pop('sharey', share_y)
        wspace          = kwargs.pop('wspace', None)
        hspace          = kwargs.pop('hspace', None)
        layout          = kwargs.pop('layout', layout)
        constrained_layout = kwargs.pop('constrained_layout', constrained_layout)
        tight_layout    = bool(kwargs.pop('tight_layout', tight_layout))
        mosaic          = kwargs.pop('mosaic', mosaic)
        spans           = kwargs.pop('spans', spans)
        named_panels    = kwargs.pop('named_panels', named_panels)

        if layout is not None:
            kwargs['layout'] = layout
        elif constrained_layout is not None:
            kwargs['constrained_layout'] = bool(constrained_layout)

        # Use constrained_layout by default unless user opted for tight_layout or already set it
        if 'layout' not in kwargs and 'constrained_layout' not in kwargs and not tight_layout:
            kwargs['constrained_layout'] = True

        if wspace is not None:
            gridspec_kw['wspace'] = wspace
        if hspace is not None:
            gridspec_kw['hspace'] = hspace

        # Map remaining spacing/bounds kwargs into gridspec_kw if provided
        for k in ('left', 'right', 'top', 'bottom'):
            if k in kwargs:
                gridspec_kw[k] = kwargs.pop(k)

        #! Figure size & ratios
        width_ratios_local = None
        height_ratios_local = None
        # sizex can be total inches (number) or per-column *ratios* (sequence)
        if isinstance(sizex, (list, tuple)):
            if len(sizex) != ncols:
                raise ValueError(f"sizex length {len(sizex)} != ncols {ncols}")
            width_ratios_local = list(sizex)
            total_w         = sizex_def * fsum(width_ratios_local)
        else:
            # If set to None, infer from defaults
            total_w         = float(sizex if sizex is not None else sizex_def * ncols)

        # sizey can be total inches (number) or per-row *ratios* (sequence)
        if isinstance(sizey, (list, tuple)):
            if len(sizey) != nrows:
                raise ValueError(f"sizey length {len(sizey)} != nrows {nrows}")
            height_ratios_local = list(sizey)
            total_h         = sizey_def * fsum(height_ratios_local)
        else:
            total_h         = float(sizey if sizey is not None else sizey_def * nrows)

        if width_ratios is not None:
            width_ratios_local = list(width_ratios)
        if height_ratios is not None:
            height_ratios_local = list(height_ratios)

        if width_ratios_local is not None:
            gridspec_kw['width_ratios'] = width_ratios_local
        if height_ratios_local is not None:
            gridspec_kw['height_ratios'] = height_ratios_local

        figsize                             = kwargs.pop('figsize', (total_w, total_h))

        panel_map: Dict[str, Any] = {}

        def _parse_span(spec):
            # Supported:
            # - (r0, r1, c0, c1)
            # - ((r0, r1), (c0, c1))
            # - {'rows': (r0, r1), 'cols': (c0, c1)}
            if isinstance(spec, dict):
                rows = spec.get("rows", spec.get("row"))
                cols = spec.get("cols", spec.get("col"))
                if rows is None or cols is None:
                    raise ValueError(f"Invalid span dict {spec}.")
                if isinstance(rows, int):
                    rows = (rows, rows + 1)
                if isinstance(cols, int):
                    cols = (cols, cols + 1)
                return slice(int(rows[0]), int(rows[1])), slice(int(cols[0]), int(cols[1]))
            if isinstance(spec, tuple) and len(spec) == 4:
                r0, r1, c0, c1 = spec
                return slice(int(r0), int(r1)), slice(int(c0), int(c1))
            if isinstance(spec, tuple) and len(spec) == 2:
                rs, cs = spec
                if isinstance(rs, int):
                    rs = slice(rs, rs + 1)
                if isinstance(cs, int):
                    cs = slice(cs, cs + 1)
                if isinstance(rs, slice) and isinstance(cs, slice):
                    return rs, cs
            raise ValueError(f"Unsupported span spec: {spec}")

        #! Create
        if mosaic is not None:
            fig, axd = plt.subplot_mosaic(
                mosaic,
                figsize=figsize,
                gridspec_kw=gridspec_kw,
                subplot_kw=subplot_kw,
                sharex=share_x,
                sharey=share_y,
                **kwargs,
            )
            panel_map = {str(k): v for k, v in axd.items()}
            if isinstance(named_panels, dict):
                for alias, target in named_panels.items():
                    if isinstance(target, str) and target in panel_map:
                        panel_map[str(alias)] = panel_map[target]
            # Keep insertion order and unique axes
            axes_flat = list(dict.fromkeys(panel_map.values()))
            axes_list = AxesList(axes_flat, nrows=None, ncols=None, panel_map=panel_map)
        elif spans is not None:
            fig = plt.figure(figsize=figsize, **kwargs)
            gs = fig.add_gridspec(nrows=nrows, ncols=ncols, **gridspec_kw)
            sharex_ref = None
            sharey_ref = None
            for name, spec in dict(spans).items():
                rs, cs = _parse_span(spec)
                add_kw = dict(subplot_kw)
                if bool(share_x) and sharex_ref is not None:
                    add_kw["sharex"] = sharex_ref
                if bool(share_y) and sharey_ref is not None:
                    add_kw["sharey"] = sharey_ref
                ax_one = fig.add_subplot(gs[rs, cs], **add_kw)
                if sharex_ref is None:
                    sharex_ref = ax_one
                if sharey_ref is None:
                    sharey_ref = ax_one
                panel_map[str(name)] = ax_one
            axes_flat = list(dict.fromkeys(panel_map.values()))
            axes_list = AxesList(axes_flat, nrows=nrows, ncols=ncols, panel_map=panel_map)
        else:
            fig, ax = plt.subplots(
                        nrows=nrows,
                        ncols=ncols,
                        figsize=figsize,
                        gridspec_kw=gridspec_kw,
                        subplot_kw=subplot_kw,
                        sharex=share_x,
                        sharey=share_y,
                        **kwargs,
                    )

            #! Normalize axes to a flat list, regardless of (1,1), (1,N), (M,1), (M,N)
            if isinstance(ax, (list, tuple)):
                axes_flat = list(ax)
            else:
                try:
                    axes_flat = ax.ravel().tolist()     # ndarray of Axes
                except Exception:
                    axes_flat = [ax]                    # single Axes
            axes_list = AxesList(axes_flat, nrows=nrows, ncols=ncols)

            # Optional name aliases for standard grids
            if named_panels is not None:
                if isinstance(named_panels, (list, tuple)):
                    if len(named_panels) != len(axes_list):
                        raise ValueError("named_panels list length must match number of axes.")
                    panel_map.update({str(name): axes_list[idx] for idx, name in enumerate(named_panels)})
                elif isinstance(named_panels, dict):
                    for name, spec in named_panels.items():
                        if isinstance(spec, int):
                            panel_map[str(name)] = axes_list[spec]
                        elif isinstance(spec, tuple) and len(spec) == 2:
                            panel_map[str(name)] = axes_list[spec[0], spec[1]]
                        else:
                            raise ValueError(f"Unsupported named panel selector: {spec}")
                else:
                    raise ValueError("named_panels must be list/tuple or dict.")
                axes_list._panel_map = panel_map

        #! Optional cosmetics
        if grid_on:
            for a in axes_list:
                a.grid(True, **grid_kws)

        if despine:
            for a in axes_list:
                for side in ('top', 'right'):
                    a.spines[side].set_visible(False)

        if axis_off:
            for a in axes_list:
                a.axis('off')

        if tight_layout and not kwargs.get('constrained_layout', False) and kwargs.get('layout', None) != 'constrained':
            fig.tight_layout()

        #! Panel labels
        if panel_labels is not None and (panel_labels is not False):
            if panel_labels is True:
                labels = [f'({str(chr(97+i))})' for i in range(len(axes_list))]   # a, b, c, ...
            else:
                labels = list(panel_labels)
                if len(labels) != len(axes_list):
                    raise ValueError("panel_labels length must match number of axes")

            if annot_x_pos is None:
                annot_x_pos = [0.97] * len(axes_list)
            elif isinstance(annot_x_pos, (int, float)):
                annot_x_pos = [annot_x_pos] * len(axes_list)
            elif isinstance(annot_x_pos, (list, tuple)) and len(annot_x_pos) == len(axes_list):
                annot_x_pos = list(annot_x_pos)
            else:
                raise ValueError("annot_x_pos must be None, a number, or a list/tuple of the same length as axes_list")

            if annot_y_pos is None:
                annot_y_pos = [0.03] * len(axes_list)
            elif isinstance(annot_y_pos, (int, float)):
                annot_y_pos = [annot_y_pos] * len(axes_list)
            elif isinstance(annot_y_pos, (list, tuple)) and len(annot_y_pos) == len(axes_list):
                annot_y_pos = list(annot_y_pos)
            else:
                raise ValueError("annot_y_pos must be None, a number, or a list/tuple of the same length as axes_list")

            for i, (lbl, a) in enumerate(zip(labels, axes_list)):
                if annot_x_pos[i] is not None and annot_y_pos[i] is not None:
                    a.annotate(lbl, xy=(annot_x_pos[i], annot_y_pos[i]), ha='left', va='top', fontweight='bold', fontsize='large', xycoords='axes fraction', zorder = 1000)

        if suptitle is not None:
            fig.suptitle(suptitle, **suptitle_kws)

        #! Final user hook (receives fig and the flat list of axes)
        if callable(post_hook):
            post_hook(fig, axes_list)

        return fig, axes_list if not (single_if_1 and len(axes_list) == 1) else axes_list[0]

    @staticmethod
    def subplots(*args, **kwargs):
        """
        Alias of :meth:`Plotter.get_subplots`.
        """
        return Plotter.get_subplots(*args, **kwargs)

    @staticmethod
    def subplot_mosaic(mosaic, *args, **kwargs):
        """
        Convenience alias for mosaic layouts.

        Equivalent to:
        ``Plotter.get_subplots(mosaic=mosaic, *args, **kwargs)``
        """
        kwargs["mosaic"] = mosaic
        return Plotter.get_subplots(*args, **kwargs)

    ######### S A V I N G #########

    @staticmethod
    def save_fig(directory  :   str,
                filename    :   str,
                format      :   Union[str, List[str], Tuple[str, ...]] = 'pdf',
                dpi         :   int = 200,
                adjust      :   bool = True,
                fig         =   None,
                bbox_inches =   'tight',
                log_ticks   :   bool = False,
                **kwargs):
        '''
        Save figure to a specific directory and return the file path.

        ``format`` may be one suffix or a sequence of suffixes. A sequence writes one file per suffix and returns
        the list of paths; one suffix returns a single path. Each file is ``<filename>.<format>``; a suffix of
        ``filename`` that names a figure format (``name.pdf``) is replaced, any other dot (``case_+0.35``) is kept.

        ``bbox_inches='tight'`` (default) crops the page to the content, so the saved size differs from the figure size. ``bbox_inches=None`` keeps
        the figure size exactly, for example after ``Plotter.place_grid``, and anything outside the figure is cut off. (The package style sets
        ``savefig.bbox='tight'``, which None would otherwise fall back to, so the saving runs with ``savefig.bbox='standard'``.)

        ``adjust=True`` (default) resets the subplot margins to the full figure when there is no layout engine; pass ``adjust=False`` to keep
        margins set by ``subplots_adjust``, ``tight_layout`` or ``Plotter.suptitle``.

        ``log_ticks=True`` applies :func:`general_plot.log_ticks` to every logarithmic axis before saving, so a
        narrow log span gets few readable ticks.
        '''
        dir_path = Path(directory)
        dir_path.mkdir(parents=True, exist_ok=True)

        if isinstance(format, str):
            formats = [format]
        else:
            formats = [str(fmt).lstrip('.') for fmt in format]
        if not formats:
            raise ValueError("format must name at least one suffix")

        if fig is None:
            fig = plt.gcf()

        if log_ticks:
            for ax in fig.axes:
                if ax.get_xscale() == 'log':
                    _log_ticks(ax.xaxis, *ax.get_xlim())
                if ax.get_yscale() == 'log':
                    _log_ticks(ax.yaxis, *ax.get_ylim())

        if adjust:
            layout_engine = fig.get_layout_engine() if hasattr(fig, "get_layout_engine") else None
            if layout_engine is None:
                fig.subplots_adjust(left=0, bottom=0, right=1, top=1, wspace=0, hspace=0)

        # Strip a suffix only when it names a figure format, so a dot inside the name ("case_+0.35") stays part of it.
        filename  = str(filename)
        suffix    = Path(filename).suffix
        known     = fig.canvas.get_supported_filetypes()
        stem      = filename[:-len(suffix)] if suffix and suffix[1:].lower() in known else filename
        paths     = []
        with plt.rc_context({} if bbox_inches is not None else {'savefig.bbox': 'standard'}):
            for fmt in formats:
                file_path = dir_path / f"{stem}.{fmt}"
                fig.savefig(file_path, format=fmt, dpi=dpi, bbox_inches=bbox_inches, **kwargs)
                paths.append(file_path)
        return paths[0] if len(paths) == 1 else paths

    # alias
    @staticmethod
    def savefig(directory: str, filename: str, format: Union[str, List[str], Tuple[str, ...]] = 'pdf', dpi: int = 200, adjust: bool = True, fig = None, bbox_inches = 'tight', log_ticks: bool = False, **kwargs):
        """Alias for :meth:`save_fig` with the historical lowercase name."""
        return Plotter.save_fig(directory, filename, format=format, dpi=dpi, adjust=adjust, fig=fig, bbox_inches=bbox_inches, log_ticks=log_ticks, **kwargs)

    ###############################

    @staticmethod
    def plot_heatmaps(dfs       : list,
                      colormap  = 'viridis',
                      cb_width  = 0.1,
                      movefirst = True,
                      index     = None,
                      columns   = None,
                      values    = None,
                      sortidx   = True,
                      zlabel    = '',
                      sizemult  = 3,
                      xvals     = True,
                      yvals     = True,
                      vmin      = None,
                      vmax      = None,
                      **kwargs):
        """Plot a sequence of pivoted DataFrame heatmaps on a shared figure."""
        import seaborn as sns

        size        = len(dfs)
        plotwidth   = 1.0 / len(dfs)
        cbarwidth   = 0.1 * plotwidth
        normalwidth = plotwidth - cbarwidth / size
        extendwidth = plotwidth + cbarwidth
        fig, ax     = Plotter.get_subplots(nrows = 1,
                                           ncols = size,
                                           sizex = size * sizemult,
                                           sizey = sizemult,
                                           dpi   = 150,
                                           width_ratios = (size - 1) * [normalwidth] + [extendwidth],
                                           **kwargs)
        dfsorted    = [df.sort_values(by = [index, columns]) for df in dfs] if sortidx else dfs
        dfpivoted   = [df.pivot_table(index = index, columns = columns, values = values) for df in dfsorted]
        heatmap     = [df.sort_index(ascending = True) for i, df in enumerate(dfpivoted)]
        if movefirst:
            for i in range(size):
                heatmap[i].index += heatmap[i].index[1] - heatmap[i].index[0]
        plots       = []

        for i, df in enumerate(heatmap):
            plot = sns.heatmap(df, ax = ax[i], cbar = i == size - 1,
                               cbar_kws = {
                                            # 'shrink': cb_width,
                                            'label' : zlabel
                                        },
                               vmin = vmin, vmax = vmax,
                               cmap = colormap)
            plots.append(plot)

        # set axes
        for i, axis in enumerate(plots):
            # ax.set_xlabel('')
            # ax.set_ylabel('')
            Plotter.set_tickparams(axis)
            axis.set_title(f'{i + 1}')
            if xvals:
                labels_x = [f"{col:.2f}" if k % 2 == 0 else '' for k, col in enumerate(heatmap[i].columns)]
                axis.set_xticks(range(len(heatmap[i].columns)), labels=labels_x)  # Set positions + labels
            # y ticks
            if yvals:
                labels_y = [f"{ind:.2f}" if k % 2 == 0 else '' for k, ind in enumerate(heatmap[i].index)]
                axis.set_yticks(range(len(heatmap[i].index)), labels=labels_y)    # Set positions + labels

        return fig, ax, plots


# ---------------------------------------------
#! EOF
# ---------------------------------------------


# The mixin modules call `Plotter.<method>`; hand them the finished class.
from . import colorbars as _colorbars, ticks as _ticks   # noqa: E402
_colorbars.Plotter = _ticks.Plotter = Plotter
