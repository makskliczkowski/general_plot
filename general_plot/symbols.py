r"""Physics symbols for labels and captions, by name.

``tex(name)`` gives the TeX of a symbol without dollar signs, so it can sit inside a larger formula. The options decorate it:
``sub`` and ``sup`` add a subscript and a superscript, ``of`` adds the arguments, ``avg`` writes the expectation value $\langle x\rangle$, ``mean`` the sample mean $\overline{x}$,
``per_site`` divides by $N_s$, and ``dollar`` wraps the result in dollar signs. ``ALIASES`` gives short names (``tex("D")``). A project
adds its own symbols to ``SYMBOLS``.

Conventions: $N_s$ is the number of sites, $\mathcal D$ the dimension of the space of the states, $\mathcal S$ the number of distinct
configurations, $\mathcal M$ the number of samples in total, and $\boldsymbol\varphi$ the angles of a basis.
"""

from __future__         import annotations

from collections.abc    import Sequence

SYMBOLS: dict[str, str] = {
    "n_sites"           : r"N_s",
    "hilbert_dim"       : r"\mathcal{D}",
    "n_unique"          : r"\mathcal{S}",
    "n_samples"         : r"\mathcal{M}",
    "n_rot"             : r"N_\mathrm{rot}",
    "angle"             : r"\varphi",
    "angles"            : r"\boldsymbol{\varphi}",
    "energy"            : r"E",
    "energy_exact"      : r"E_0",
    "energy_nqs"        : r"E_\mathrm{NQS}",
    "energy_ritz"       : r"E_\mathrm{Ritz}",
    "total_sz"          : r"S^z_\mathrm{tot}",
}
# Short names of the symbols used most, accepted by ``tex`` and in its ``of``.
ALIASES: dict[str, str] = {"N": "n_sites", "D": "hilbert_dim", "S": "n_unique", "M": "n_samples", "E0": "energy_exact", "phi": "angles"}
# Model names as a title writes them, with their dollar signs. A model without an entry is written by its name.
MODELS: dict[str, str]  = {"j1j2": r"$J_1$-$J_2$"}


def tex(name: str, *, sub: object = None, sup: object = None, of: str | Sequence[str] | None = None, avg: bool = False, mean: bool = False, per_site: bool = False, dollar: bool = False) -> str:
    r"""The TeX of the symbol ``name`` of ``SYMBOLS``, with the decorations of the options.

    Parameters
    ----------
    name : str
        A key of ``SYMBOLS``, for example ``hilbert_dim`` or ``energy_ritz``, or a key of ``ALIASES``, for example ``D``.
    sub, sup : object, optional
        Subscript and superscript, any value written with ``str``, so a loop index works: ``tex("energy", sub=k)`` gives $E_{k}$.
        A symbol that already has a subscript (or superscript) refuses another, because TeX rejects a double one; add a new
        entry to ``SYMBOLS`` instead.
    of : str or sequence of str, optional
        Arguments written in parentheses after the symbol. A key of ``SYMBOLS`` or ``ALIASES`` is replaced by its symbol, any other
        text is kept.
    avg : bool
        Write the expectation value $\langle x\rangle$.
    mean : bool
        Write the sample mean $\overline{x}$.
    per_site : bool
        Divide by $N_s$.
    dollar : bool
        Wrap the result in dollar signs.

    Examples
    --------
    >>> tex("energy_ritz", of=("n_unique", "angles"))
    'E_\\mathrm{Ritz}(\\mathcal{S},\\boldsymbol{\\varphi})'
    >>> tex("energy", avg=True, per_site=True, dollar=True)
    '$\\langle E\\rangle/N_s$'
    >>> [tex("energy", sub=k) for k in range(2)]
    ['E_{0}', 'E_{1}']
    >>> tex("S", sub=r"\max")
    '\\mathcal{S}_{\\max}'
    """
    name = ALIASES.get(name, name)
    if name not in SYMBOLS:
        raise KeyError(f"no symbol {name!r}; known: {', '.join(sorted(SYMBOLS))}, and the aliases {', '.join(ALIASES)}")
    if avg and mean:
        raise ValueError("choose one of avg and mean")
    text = SYMBOLS[name]
    for mark, value in (("_", sub), ("^", sup)):
        if value is None:
            continue
        if mark in SYMBOLS[name]:
            raise ValueError(f"the symbol {name!r} = {SYMBOLS[name]!r} has a {'subscript' if mark == '_' else 'superscript'} already; add a new entry to SYMBOLS")
        text += f"{mark}{{{value}}}"
    if of is not None:
        arguments = [of] if isinstance(of, str) else list(of)
        text += "(" + ",".join(SYMBOLS.get(ALIASES.get(argument, argument), argument) for argument in arguments) + ")"
    if avg:
        text = rf"\langle {text}\rangle"
    elif mean:
        text = rf"\overline{{{text}}}"
    if per_site:
        text += "/" + SYMBOLS["n_sites"]
    return f"${text}$" if dollar else text
