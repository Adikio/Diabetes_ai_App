"""Small Streamlit helpers shared by all views."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

DISCLAIMER = (
    "Research and teaching prototype. "
)


def disclaimer():
    st.warning(DISCLAIMER, icon=None)


def df_show(df: pd.DataFrame, **kw):
    st.dataframe(df, width="stretch", **kw)


def fig_show(fig):
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


_COLOURS = {"PASS": "#d4efdf", "FAIL": "#f5b7b1", "CHECK": "#fdebd0", "FLAG": "#fdebd0", "TO CONFIRM": "#fdebd0", "INFO": "#d6eaf8"}


def status_table(df: pd.DataFrame, col: str = "Result", **kw):
    """Show a table whose status column uses plain-text labels (PASS / FAIL / CHECK ...), lightly shaded."""
    try:
        styled = df.style.map(lambda v: f"background-color: {_COLOURS.get(v, '')}; font-weight: 600" if v in _COLOURS else "", subset=[col])
        st.dataframe(styled, width="stretch", hide_index=True, **kw)
    except Exception:
        st.dataframe(df, width="stretch", hide_index=True, **kw)


def fmt_ci(est, lo, hi, digits=3) -> str:
    return f"{est:.{digits}f} (95% CI {lo:.{digits}f} to {hi:.{digits}f})"
