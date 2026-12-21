"""Shared sidebar navigation component for all pages."""
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import streamlit as st
import streamlit.components.v1 as components

from utils.art import PAGE_ICONS, icon, icon_uri
from utils.gate import is_unlocked

# Streamlit Community Cloud runs its containers in UTC, so an unqualified
# fromtimestamp() renders a 10:17 AM ET edit as "2:17 PM" once deployed. Pinning
# the zone makes the stamp read identically on a laptop and on the deployed app.
_STAMP_TZ = ZoneInfo("America/New_York")


def render_last_updated(*paths, label: str = "Data updated", at: float = None) -> None:
    """Render a muted 'last updated' stamp directly beneath the page's gold rule.

    The timestamp is the newest mtime among `paths`, so it reports when the data
    behind the page actually changed rather than when the page happened to be
    rendered — a page reload should not make stale numbers look fresh. Pages
    served from a live API instead of disk pass that fetch time as `at`.

    Missing files are skipped; if none of them exist we fall back to now rather
    than showing 1970 or hiding the stamp entirely.
    """
    stamps = [Path(p).stat().st_mtime for p in paths if Path(p).exists()]
    if at is not None:
        stamps.append(at)
    ts = (datetime.fromtimestamp(max(stamps), _STAMP_TZ) if stamps
          else datetime.now(_STAMP_TZ))

    # Built by hand rather than with strftime: the no-leading-zero directives
    # (%-d / %-I) are platform-specific and blow up off glibc/BSD.
    date_str = f"{ts:%b} {ts.day}, {ts.year}"
    time_str = f"{(ts.hour % 12) or 12}:{ts.minute:02d} {'AM' if ts.hour < 12 else 'PM'}"

    st.markdown(
        f'<div class="nfl-updated"><span class="dot"></span>'
        f'{label} {date_str} at {time_str} ET</div>',
        unsafe_allow_html=True,
    )


_PULL_RESULT_KEY = "pull_results_message"


def _render_pull_button() -> None:
    """Button that fetches the weekend's final scores from nflverse.

    The caption underneath reports how much of the live week is already in the
    books, because "is there anything to pull yet" is the actual question being
    asked on a Sunday night and the button alone cannot answer it.

    Imports are deferred into the function: this module is imported by every
    page, and the schedule loader pulls in pandas plus a megabyte of CSV that a
    page which never touches the sidebar button should not pay for.
    """
    from utils.data_loader import load_schedules
    from utils.refresh import pull_results, results_status
    from utils.survivor import current_week

    try:
        sched = load_schedules()
        status = results_status(sched, current_week(sched))
    except Exception:
        # A broken or missing schedule is the page's problem to surface where it
        # is actually used; the sidebar should still render.
        status = None

    if st.sidebar.button("Get This Week's Scores", key="pull_results_btn",
                         type="primary", use_container_width=True,
                         icon=":material/download:",
                         help="Downloads final scores from nflverse and rebuilds "
                              "team ratings. Takes about half a minute."):
        try:
            with st.spinner("Pulling results from nflverse…"):
                msg = pull_results()
            st.session_state[_PULL_RESULT_KEY] = ("success", msg)
            st.cache_data.clear()
        except Exception as exc:
            st.session_state[_PULL_RESULT_KEY] = ("error", f"Pull failed: {exc}")
        st.rerun()

    # Written on the rerun that follows the pull, not before it, so the result
    # survives the st.rerun() that refreshes the numbers on the page.
    outcome = st.session_state.pop(_PULL_RESULT_KEY, None)
    if outcome:
        (st.sidebar.success if outcome[0] == "success" else st.sidebar.error)(outcome[1])
    elif status:
        st.sidebar.caption(
            f"✅ Week {status['week']} is final — safe to pull."
            if status["complete"] else
            f"⏳ Week {status['week']}: {status['played']} of {status['total']} "
            "games final.")


# ── Memory on Linux (Streamlit Cloud) ────────────────────────────────────────
# Each session runs in its own thread, and glibc gives threads their own memory
# pools (up to 8 per core) that keep freed memory instead of returning it. On
# Cloud that made the app creep past its memory limit and restart. Cap the pools
# once, and hand freed memory back at the start of every page run.
def _libc():
    import sys
    if not sys.platform.startswith("linux"):
        return None
    try:
        import ctypes
        lib = ctypes.CDLL("libc.so.6")
        lib.mallopt(-8, 2)          # M_ARENA_MAX = 2
        return lib
    except Exception:
        return None


_LIBC = _libc()


def release_memory() -> None:
    """Return freed heap to the system (Linux only; a few milliseconds)."""
    if _LIBC is not None:
        try:
            import gc
            gc.collect()
            _LIBC.malloc_trim(0)
        except Exception:
            pass


def render_sidebar_nav(current_page: str = ""):
    """Render the branded sidebar header followed by manual page links.

    We use st.page_link instead of Streamlit's auto-discovered nav so we
    control the order: brand → nav links → page-specific filters.
    """
    release_memory()
    # ── Brand header ──────────────────────────────────────────────────────────
    st.sidebar.markdown("""
    <div class="sidebar-brand">
        <div class="logo-mark">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                <ellipse cx="12" cy="12" rx="10" ry="6.2" transform="rotate(-35 12 12)"
                         stroke="#fff" stroke-width="2"/>
                <path d="M9.2 14.8l5.6-5.6M10.4 11.2l1.4 1.4M12.2 9.4l1.4 1.4M8.6 13l1.4 1.4"
                      stroke="#fff" stroke-width="1.6" stroke-linecap="round"/>
            </svg>
        </div>
        <div>
            <div class="logo-text">NFL <span class="accent">Analytics</span></div>
            <div class="logo-sub">2016 – 2026 · model &amp; market</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Vintage icons + active-page highlight ─────────────────────────────────
    # page_link only accepts emoji or Material icons, so the links keep a
    # Material placeholder and CSS paints our own hand-drawn icon over it,
    # matched by the link's href. The page header's badge gets the same art.
    #
    # Streamlit marks the current page link only with a generated class name, so
    # CSS cannot single it out either. Each page already tells us who it is;
    # turn that into the link's href ("1_Team_Ratings" -> "Team_Ratings").
    def _link(slug):
        return ('a[data-testid="stPageLink-NavLink"]:is([href=""], [href="/"])' if slug == "Home"
                else f'a[data-testid="stPageLink-NavLink"][href$="{slug}"]')

    sidebar_slugs = ["Home", "Team_Ratings", "Record_Predictions", "Player_Stats", "Schedule",
                     "Historical", "Fantasy", "Player_Comparison", "Draft_Simulator",
                     "Board_Report_Card", "Fantasy_Football_League"]
    css = []
    for slug in sidebar_slugs:
        name = PAGE_ICONS[slug]
        if slug == "Record_Predictions" and not is_unlocked():
            name = "lock"
        css.append(f'[data-testid="stSidebar"] {_link(slug)} [data-testid="stIconMaterial"] '
                   f'{{ background-image: {icon_uri(name)}; }}')

    slug = re.sub(r"^\d+_", "", current_page) if current_page else ""
    if slug in PAGE_ICONS:
        css.append(f'.nfl-page-header .icon {{ background-image: {icon_uri(PAGE_ICONS[slug])} !important; '
                   f'font-size: 0 !important; color: transparent !important; }}')
    if slug in sidebar_slugs:
        sel = _link(slug)
        css.append(f"""
        [data-testid="stSidebar"] {sel} {{
            background: var(--stock-light) !important;
            border-color: var(--ink) !important;
            box-shadow: 3px 3px 0 var(--ink) !important;
        }}
        [data-testid="stSidebar"] {sel} p,
        [data-testid="stSidebar"] {sel} span:not([data-testid="stIconMaterial"]) {{
            color: var(--ink) !important; font-weight: 700 !important;
        }}""")
    st.sidebar.markdown("<style>" + "\n".join(css) + "</style>", unsafe_allow_html=True)

    # ── Page links ────────────────────────────────────────────────────────────
    # Material icons rather than emoji: they take the theme colour, so the active
    # page can tint its icon, and they render identically on every OS.
    st.sidebar.page_link("main.py",                    label="Home",             icon=":material/home:")

    st.sidebar.markdown('<div class="sidebar-section-label">League</div>',
                        unsafe_allow_html=True)
    st.sidebar.page_link("pages/1_Team_Ratings.py",    label="Team Ratings",     icon=":material/leaderboard:")
    # Season Projections is passcode-gated. The link stays visible either way —
    # the gate is what protects the page, and hiding the link only succeeds in
    # locking out the one person who knows the code. A lock icon signals that
    # following it leads to a prompt rather than the page.
    st.sidebar.page_link("pages/9_Record_Predictions.py", label="Season Projections",
                         icon=":material/insights:" if is_unlocked() else ":material/lock:")
    st.sidebar.page_link("pages/2_Player_Stats.py",    label="Player Stats",     icon=":material/sprint:")
    st.sidebar.page_link("pages/3_Schedule.py",        label="Schedule",         icon=":material/calendar_month:")
    st.sidebar.page_link("pages/4_Historical.py",      label="Historical Trends",icon=":material/show_chart:")

    st.sidebar.markdown('<div class="sidebar-section-label">Fantasy</div>',
                        unsafe_allow_html=True)
    st.sidebar.page_link("pages/5_Fantasy.py",         label="Fantasy Football", icon=":material/emoji_events:")
    st.sidebar.page_link("pages/11_Player_Comparison.py", label="Player Comparison", icon=":material/compare_arrows:")
    st.sidebar.page_link("pages/8_Draft_Simulator.py", label="Draft Simulator",  icon=":material/sports_football:")
    st.sidebar.page_link("pages/14_Board_Report_Card.py", label="Board Report Card", icon=":material/fact_check:")
    st.sidebar.page_link("pages/10_Fantasy_Football_League.py", label="My League", icon=":material/groups:")

    st.sidebar.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

    # ── Data buttons ──────────────────────────────────────────────────────────
    # Two deliberately separate actions. Pulling goes out to nflverse and rewrites
    # the files; reloading only rereads what is already on disk. Wiring the
    # download into the cache-clear would put a multi-megabyte fetch behind every
    # routine "did my edit land" press.
    #
    # The pull comes first and is the primary button because it is the one that
    # answers "get this week's scores". The other used to be called "Refresh
    # Data", which read like the downloader and was pressed in its place.
    _render_pull_button()

    if st.sidebar.button("Reload From Disk", key="clear_cache_btn",
                         icon=":material/refresh:", use_container_width=True,
                         help="Clears the cache and rereads the local files. Does "
                              "not download anything — use Get This Week's Scores "
                              "for that."):
        st.cache_data.clear()
        st.rerun()

    st.sidebar.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)

    # ── Mobile bottom nav (rendered via st.markdown — pure HTML, no JS) ───────
    st.markdown(f"""
    <div class="mobile-nav-bar">
      <a href="/"             class="mobile-nav-item"><span class="nav-emoji">{icon("home", 24)}</span><span>Home</span></a>
      <a href="/Team_Ratings" class="mobile-nav-item"><span class="nav-emoji">{icon("ratings", 24)}</span><span>Ratings</span></a>
      <a href="/Player_Stats" class="mobile-nav-item"><span class="nav-emoji">{icon("jersey", 24)}</span><span>Players</span></a>
      <a href="/Schedule"     class="mobile-nav-item"><span class="nav-emoji">{icon("schedule", 24)}</span><span>Schedule</span></a>
      <a href="/Historical"   class="mobile-nav-item"><span class="nav-emoji">{icon("trends", 24)}</span><span>History</span></a>
      <a href="/Fantasy"      class="mobile-nav-item"><span class="nav-emoji">{icon("trophy", 24)}</span><span>Fantasy</span></a>
    </div>
    """, unsafe_allow_html=True)

    # ── Mobile filter button + sidebar toggle ─────────────────────────────────
    # st.markdown strips ALL <script> and onclick handlers, so we CANNOT use it
    # for interactive elements.  Instead, components.html() runs in an iframe
    # where JS executes.  The script creates the filter button directly in the
    # PARENT document and attaches the click handler there.
    components.html("""
    <script>
    (function() {
        var pdoc = window.parent.document;

        // Guard: only create the button once, only on narrow screens
        if (pdoc.getElementById('nfl-filter-btn')) return;
        if (window.parent.innerWidth > 768) return;

        // ── Create the floating filter button in the parent DOM ──
        var btn = pdoc.createElement('div');
        btn.id = 'nfl-filter-btn';
        btn.textContent = '\\u2630 Menu';          // ☰ Menu (the sidebar holds site navigation)
        btn.setAttribute('role', 'button');
        btn.setAttribute('tabindex', '0');
        btn.style.cssText = [
            'position:fixed',
            'right:14px',
            'bottom:calc(120px + env(safe-area-inset-bottom, 8px))',
            'z-index:999998',
            'background:#c8322b',
            'color:#fff',
            'border:2px solid #2a2119',
            'border-radius:20px',
            'padding:8px 14px 8px 11px',
            'font-size:0.78rem',
            'font-weight:600',
            'cursor:pointer',
            'box-shadow:3px 3px 0 #2a2119',
            'display:flex',
            'align-items:center',
            'gap:5px',
            'font-family:Oswald,sans-serif','text-transform:uppercase',
            '-webkit-tap-highlight-color:transparent',
            'letter-spacing:0.02em',
        ].join(';');

        // ── Toggle sidebar on tap ──
        btn.addEventListener('click', function() {
            var sb = pdoc.querySelector('[data-testid="stSidebar"]');
            if (!sb) return;
            sb.classList.toggle('sidebar-open');
        });

        // ── Optional: close sidebar when tapping outside it ──
        pdoc.addEventListener('click', function(e) {
            var sb = pdoc.querySelector('[data-testid="stSidebar"]');
            if (!sb || !sb.classList.contains('sidebar-open')) return;
            // If the click is inside the sidebar or on the filter button, ignore
            if (sb.contains(e.target) || e.target.id === 'nfl-filter-btn') return;
            sb.classList.remove('sidebar-open');
        });

        pdoc.body.appendChild(btn);
    })();
    </script>
    """, height=0)
