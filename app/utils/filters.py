"""The in-page filter bar.

Page filters live on the page, at the top of what they change, rather than in
the sidebar under the site navigation, where they read as more nav links and
sit nowhere near the content. The bar is a card panel in the site's print
style with a "Filters" pennant; lay widgets out inside it with columns:

    with filter_bar("tr"):
        c1, c2 = st.columns(2, vertical_alignment="bottom")
        season = c1.selectbox("Season", seasons)
"""
import streamlit as st

_CSS = """<style>
[class*="st-key-fbar_"] {
    position: relative;
    background: var(--stock-light, #fbf4e2);
    border: 2.5px solid var(--ink, #2a2119);
    border-radius: 5px;
    box-shadow: 4px 4px 0 var(--ink, #2a2119);
    padding: 22px 16px 12px !important;
    margin: 14px 0 18px;
}
[class*="st-key-fbar_"]::before {
    content: "Filters";
    position: absolute; top: -12px; left: 12px; z-index: 1;
    font-family: var(--font-label); font-weight: 700; font-size: 0.72rem;
    letter-spacing: 0.16em; text-transform: uppercase;
    color: var(--ink, #2a2119); background: var(--mustard, #e3a52b);
    border: 2px solid var(--ink, #2a2119);
    padding: 1px 18px 1px 9px;
    clip-path: polygon(0 0, 100% 0, calc(100% - 9px) 50%, 100% 100%, 0 100%);
}
[class*="st-key-fbar_"] [data-testid="stWidgetLabel"] p {
    font-family: var(--font-label) !important; font-weight: 700 !important;
    font-size: 0.72rem !important; letter-spacing: 0.14em; text-transform: uppercase;
}
[class*="st-key-fbar_"] [data-testid="stButton"] button { min-height: 2.5rem; }
</style>"""


def filter_bar(key: str):
    """A styled container for a page's filters; use it as a context manager."""
    st.markdown(_CSS, unsafe_allow_html=True)
    return st.container(key=f"fbar_{key}")
