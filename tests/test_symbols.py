"""The symbols by name and their decorations."""

import pytest

from general_plot import tex


def test_symbols_take_arguments_and_decorations():
    assert tex("energy_ritz", of=("n_unique", "angles")) == r"E_\mathrm{Ritz}(\mathcal{S},\boldsymbol{\varphi})"
    assert tex("energy", avg=True, per_site=True, dollar=True) == r"$\langle E\rangle/N_s$"
    assert tex("energy", mean=True) == r"\overline{E}"
    assert tex("D") == tex("hilbert_dim") and tex("energy_ritz", of=("S", "phi")) == tex("energy_ritz", of=("n_unique", "angles"))
    assert [tex("energy", sub=k, of="phi") for k in range(2)] == [r"E_{0}(\boldsymbol{\varphi})", r"E_{1}(\boldsymbol{\varphi})"]
    assert tex("angle", sub="g", sup=2) == r"\varphi_{g}^{2}"
    with pytest.raises(ValueError, match="subscript already"):
        tex("energy_ritz", sub=1)
    with pytest.raises(KeyError, match="hilbert_dim"):
        tex("dimension")
