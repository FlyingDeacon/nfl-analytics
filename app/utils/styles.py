TEAM_COLORS = {
    "ARI": "#97233F", "ATL": "#A71930", "BAL": "#241773", "BUF": "#00338D",
    "CAR": "#0085CA", "CHI": "#0B162A", "CIN": "#FB4F14", "CLE": "#311D00",
    "DAL": "#003594", "DEN": "#FB4F14", "DET": "#0076B6", "GB":  "#203731",
    "HOU": "#03202F", "IND": "#002C5F", "JAX": "#006778", "KC":  "#E31837",
    "LV":  "#A5ACAF", "LAC": "#0080C6", "LAR": "#FFA300", "LA":  "#FFA300", "MIA": "#008E97",
    "MIN": "#4F2683", "NE":  "#002244", "NO":  "#D3BC8D", "NYG": "#0B2265",
    "NYJ": "#125740", "PHI": "#004C54", "PIT": "#FFB612", "SEA": "#002244",
    "SF":  "#AA0000", "TB":  "#D50A0A", "TEN": "#4B92DB", "WAS": "#5A1414",
}

# (fill, trim) for charts where every team sits side by side. Fill is the
# team's primary, trim its secondary, so the seven navy teams still separate
# (NE red trim, SEA green, DEN/TEN get their brighter colour as the fill). LV
# fills black, not silver, because silver reads as the grey "defense" bars;
# LAR uses its current royal/gold, not the old orange.
TEAM_CHART_COLORS = {
    "ARI": ("#97233F", "#000000"), "ATL": ("#A71930", "#000000"),
    "BAL": ("#241773", "#9E7C0C"), "BUF": ("#00338D", "#C60C30"),
    "CAR": ("#0085CA", "#101820"), "CHI": ("#0B162A", "#E64100"),
    "CIN": ("#FB4F14", "#000000"), "CLE": ("#311D00", "#FF3C00"),
    "DAL": ("#041E42", "#869397"), "DEN": ("#FB4F14", "#002244"),
    "DET": ("#0076B6", "#B0B7BC"), "GB":  ("#203731", "#FFB612"),
    "HOU": ("#03202F", "#A71930"), "IND": ("#002C5F", "#A5ACAF"),
    "JAX": ("#006778", "#D7A22A"), "KC":  ("#E31837", "#FFB612"),
    "LAC": ("#0080C6", "#FFC20E"), "LAR": ("#003594", "#FFD100"),
    "LV":  ("#000000", "#A5ACAF"), "MIA": ("#008E97", "#FC4C02"),
    "MIN": ("#4F2683", "#FFC62F"), "NE":  ("#002244", "#C60C30"),
    "NO":  ("#D3BC8D", "#101820"), "NYG": ("#0B2265", "#A71930"),
    "NYJ": ("#125740", "#FFFFFF"), "PHI": ("#004C54", "#A5ACAF"),
    "PIT": ("#FFB612", "#101820"), "SEA": ("#002244", "#69BE28"),
    "SF":  ("#AA0000", "#B3995D"), "TB":  ("#D50A0A", "#34302B"),
    "TEN": ("#4B92DB", "#0C2340"), "WAS": ("#5A1414", "#FFB612"),
}

NFL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Inter+Tight:wght@500;600;700;800&family=DM+Sans:wght@400;500;600;700&display=swap');

/* ── Hide ALL Streamlit chrome (toolbar, header, footer, deploy, profile) ── */
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
[data-testid="stMetaDatas"],
[data-testid="stDeployLogsButton"],
[data-testid="stToolbarActions"],
[data-testid="stMainMenu"],
[data-testid="stAppDeployButton"],
footer,
#MainMenu,
.stDeployButton,
.stAppDeployButton,
[data-testid="stBottom"] > div:empty { display: none !important; }

/* The header itself must stay in the layout: Streamlit puts the "expand
   sidebar" button inside it, so display:none here makes collapsing the sidebar
   a one-way trip. Flatten it to a transparent, zero-height, click-through
   strip instead, then let just that one button take clicks again. */
[data-testid="stHeader"],
[data-testid="stAppHeader"],
.stAppHeader,
header[data-testid] {
    background: transparent !important;
    box-shadow: none !important;
    height: 0 !important;
    min-height: 0 !important;
    pointer-events: none !important;
}
[data-testid="stToolbar"] { pointer-events: none !important; }
[data-testid="stExpandSidebarButton"] { pointer-events: auto !important; }

/* ── Design tokens ──
   Slate neutrals, one indigo accent, one emerald "live/positive" colour.
   Cards are flat and bordered rather than frosted glass: the page background
   is a flat colour, so blur had nothing to blur and only muddied the edges. */
:root {
    --bg:          #f7f8fa;
    --surface:     #ffffff;
    --surface2:    #f1f3f7;
    --border:      #e4e7ec;
    --border-strong:#d0d5dd;
    --accent:      #4f46e5;
    --accent-hover:#4338ca;
    --accent-soft: #eef2ff;
    --accent2:     #10b981;
    --accent2-soft:#ecfdf5;
    --text:        #0f172a;
    --text-sec:    #475467;
    --muted:       #667085;
    --radius:      14px;
    --radius-sm:   10px;
    --shadow-xs:   0 1px 2px rgba(16,24,40,0.05);
    --shadow-sm:   0 1px 2px rgba(16,24,40,0.04), 0 1px 3px rgba(16,24,40,0.06);
    --shadow-md:   0 4px 8px -2px rgba(16,24,40,0.06), 0 2px 4px -2px rgba(16,24,40,0.04);
    --shadow-lg:   0 12px 24px -6px rgba(16,24,40,0.10), 0 4px 8px -4px rgba(16,24,40,0.05);
    --font:        'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    --font-display:'Inter Tight', 'Inter', -apple-system, sans-serif;
    /* kept for pages that still reference the old glass tokens */
    --glass:       #ffffff;
    --glass-border:#e4e7ec;
}

html, body,
[data-testid="stAppViewContainer"],
[data-testid="stApp"] {
    background-color: var(--bg) !important;
    color: var(--text) !important;
    font-family: var(--font);
    -webkit-font-smoothing: antialiased;
    -moz-osx-font-smoothing: grayscale;
    font-feature-settings: "cv11", "ss01";
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #fbfbfd !important;
    border-right: 1px solid var(--border) !important;
    box-shadow: none !important;
}
/* Material icons render as ligatures, so forcing Inter on them would print
   the raw glyph name ("keyboard_double_arrow_left") instead of the icon —
   exempt them from the blanket sidebar font override. */
[data-testid="stSidebar"] *:not([data-testid="stIconMaterial"]) {
    color: var(--text);
    font-family: var(--font) !important;
}
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stRadio label,
[data-testid="stSidebar"] .stMultiSelect label,
[data-testid="stSidebar"] .stSlider label {
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
    color: var(--muted) !important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
    color: var(--muted) !important;
    font-size: 0.76rem !important;
}

[data-testid="stMainBlockContainer"] {
    padding: 2rem clamp(0.75rem, 3vw, 3rem) 3rem !important;
    max-width: 1480px !important;
    box-sizing: border-box !important;
    overflow-x: hidden !important;
}

/* ── Typography ── */
h1, h2, h3, h4 {
    font-family: var(--font-display) !important;
    letter-spacing: -0.02em !important;
    color: var(--text) !important;
    font-weight: 700 !important;
}
h2 { font-size: 1.45rem !important; }
h3 { font-size: 1.2rem !important; }
[data-testid="stMarkdownContainer"] p { line-height: 1.6; }

/* ── Form elements ── */
[data-testid="stSelectbox"] > div > div,
[data-baseweb="select"] > div,
[data-baseweb="input"] > div,
[data-baseweb="input"] {
    background: var(--surface) !important;
    border-color: var(--border) !important;
    color: var(--text) !important;
    border-radius: var(--radius-sm) !important;
    box-shadow: var(--shadow-xs) !important;
    transition: border-color .15s ease, box-shadow .15s ease;
}
[data-baseweb="select"] > div:hover,
[data-baseweb="input"]:hover { border-color: var(--border-strong) !important; }
[data-baseweb="select"] > div:focus-within,
[data-baseweb="input"]:focus-within {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(79,70,229,0.14) !important;
}
[data-testid="stWidgetLabel"] p {
    font-weight: 600 !important;
    font-size: 0.82rem !important;
    color: var(--text-sec) !important;
}

/* ── DataFrame ── */
[data-testid="stDataFrame"] {
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    overflow: hidden;
    box-shadow: var(--shadow-sm) !important;
    background: var(--surface) !important;
}
[data-testid="stDataFrame"] > div { border: none !important; }

/* Center the Injury Risk column (5th column in the table) */
[data-testid="stDataFrame"] tbody tr td:nth-child(5) {
    text-align: center !important;
}

/* Static HTML tables (st.table / markdown) */
[data-testid="stTable"] table,
[data-testid="stMarkdownContainer"] table {
    border-collapse: separate !important;
    border-spacing: 0;
    border: 1px solid var(--border);
    border-radius: var(--radius);
    overflow: hidden;
    background: var(--surface);
    font-variant-numeric: tabular-nums;
}
[data-testid="stMarkdownContainer"] th,
[data-testid="stTable"] th {
    background: var(--surface2) !important;
    color: var(--text-sec) !important;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    font-weight: 600;
}

/* ── Metrics ── */
[data-testid="stMetric"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    padding: 1rem 1.15rem !important;
    box-shadow: var(--shadow-sm) !important;
}
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p {
    color: var(--muted) !important;
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.06em !important;
}
[data-testid="stMetricValue"] {
    color: var(--text) !important;
    font-family: var(--font-display) !important;
    font-weight: 700 !important;
    letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums;
}
[data-testid="stMetricDelta"] { font-weight: 600 !important; }

/* ── Expander ── */
[data-testid="stExpander"] details {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius) !important;
    box-shadow: var(--shadow-xs) !important;
}
[data-testid="stExpander"] summary {
    font-weight: 600 !important;
    border-radius: var(--radius) !important;
}
[data-testid="stExpander"] summary:hover { color: var(--accent) !important; }

/* ── Alerts (info / success / warning / error) ── */
[data-testid="stAlert"] > div,
[data-testid="stAlertContainer"] {
    border-radius: var(--radius-sm) !important;
}

/* ── Plotly / chart containers ── */
[data-testid="stPlotlyChart"] {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    box-shadow: var(--shadow-sm);
    padding: 6px 4px 2px;
    overflow: hidden;
}

hr {
    border: none !important;
    border-top: 1px solid var(--border) !important;
    margin: 2rem 0 !important;
    opacity: 1;
}

::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb {
    background: #d0d5dd; border-radius: 8px;
    border: 2px solid var(--bg);
}
::-webkit-scrollbar-thumb:hover { background: #98a2b3; }

/* ── Page header ──
   No card: a big tight title over a hairline reads cleaner than a box inside
   a box, and lets the content below carry the visual weight. */
.nfl-page-header {
    display: flex; align-items: center; gap: 16px;
    margin: 0 0 0.9rem 0; padding: 0.25rem 0 0;
    overflow: hidden; word-break: break-word;
    background: transparent;
    border: none;
    box-shadow: none;
}
.nfl-page-header .icon {
    font-size: 1.55rem; line-height: 1;
    background: var(--surface);
    border: 1px solid var(--border);
    box-shadow: var(--shadow-sm);
    width: 52px; height: 52px; flex: none;
    display: flex; align-items: center; justify-content: center;
    border-radius: 14px;
}
.nfl-page-header .title {
    font-family: var(--font-display);
    font-size: clamp(1.6rem, 2.6vw, 2.15rem); font-weight: 700;
    letter-spacing: -0.03em;
    color: var(--text); line-height: 1.1;
}
.nfl-page-header .subtitle {
    font-size: 0.92rem; color: var(--muted);
    margin-top: 6px; letter-spacing: 0;
    font-weight: 450;
}

/* ── Stat card ── */
.stat-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.25rem 1.4rem;
    margin: 6px 0;
    text-align: center;
    box-shadow: var(--shadow-sm);
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
.stat-card:hover {
    border-color: var(--border-strong);
    box-shadow: var(--shadow-md);
}
.stat-card .label {
    font-size: 0.7rem; text-transform: uppercase;
    letter-spacing: 0.08em; color: var(--muted);
    font-weight: 600; margin-bottom: 10px;
}
.stat-card .value {
    font-family: var(--font-display);
    font-size: 1.75rem; font-weight: 700;
    letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums;
    color: var(--text); line-height: 1.05;
}
.stat-card .sub {
    font-size: 0.8rem; color: var(--text-sec);
    margin-top: 8px; font-weight: 500;
    font-variant-numeric: tabular-nums;
}

/* ── Header rule ──
   A hairline with a short accent lead-in instead of a full-width gradient. */
.accent-rule,
.gold-rule {
    height: 2px;
    background: linear-gradient(90deg, var(--accent) 0 64px, var(--border) 64px 100%);
    border: none;
    border-radius: 2px;
    margin: 0.2rem 0 1.5rem 0;
}

/* ── "Data updated" stamp ── */
/* Pulled up under the header rule (which carries 1.5rem of bottom margin) so
   it reads as part of the page header instead of floating above the content. */
.nfl-updated {
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 7px;
    margin: -1.15rem 0 1.4rem 0;
    font-size: 0.72rem;
    font-weight: 500;
    letter-spacing: 0.01em;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
}
.nfl-updated .dot {
    width: 7px; height: 7px;
    border-radius: 50%;
    background: var(--accent2);
    box-shadow: 0 0 0 3px var(--accent2-soft);
    flex: none;
}
@media (max-width: 768px) {
    .nfl-updated { justify-content: flex-start; font-size: 0.68rem; }
}

/* ── Sidebar brand ── */
.sidebar-brand {
    display: flex; align-items: center; gap: 10px;
    padding: 0.4rem 0 1rem 2px;
}
.sidebar-brand .logo-mark {
    width: 32px; height: 32px; flex: none;
    border-radius: 9px;
    display: flex; align-items: center; justify-content: center;
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%);
    box-shadow: 0 2px 6px rgba(79,70,229,0.35), inset 0 1px 0 rgba(255,255,255,0.25);
}
.sidebar-brand .logo-mark svg { display: block; }
.sidebar-brand .logo-text {
    font-family: var(--font-display) !important;
    font-size: 1.12rem; font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--text); line-height: 1;
}
.sidebar-brand .logo-text .accent { color: var(--accent) !important; }
.sidebar-brand .logo-sub {
    font-size: 0.68rem; font-weight: 500;
    color: var(--muted) !important; margin-top: 3px;
    letter-spacing: 0.01em;
}
.sidebar-brand .logo-icon { font-size: 1.6rem; line-height: 1; }

.sidebar-divider {
    height: 1px; background: var(--border);
    margin: 0.75rem 0; border: none;
}

.sidebar-section-label,
.sidebar-filters-label {
    font-size: 0.66rem; text-transform: uppercase;
    letter-spacing: 0.1em; color: var(--muted) !important;
    font-weight: 600;
    padding: 0.7rem 0 0.25rem 10px; margin: 0;
}

/* Hide Streamlit's auto-generated nav — we use manual st.page_link instead */
[data-testid="stSidebarNav"] {
    display: none !important;
}

/* Tighten the vertical rhythm of the link list */
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stPageLink"]) {
    margin-bottom: -0.65rem;
}

/* Style the manual page_link nav items */
[data-testid="stSidebar"] [data-testid="stPageLink"] a,
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] {
    border-radius: 8px !important;
    padding: 0.38rem 0.65rem !important;
    transition: background 0.15s, color 0.15s;
}
[data-testid="stSidebar"] [data-testid="stPageLink"] p,
[data-testid="stSidebar"] [data-testid="stPageLink"] span:not([data-testid="stIconMaterial"]) {
    font-size: 0.875rem !important;
    font-weight: 500 !important;
    color: var(--text-sec) !important;
}
[data-testid="stSidebar"] [data-testid="stPageLink"] [data-testid="stIconMaterial"] {
    color: #98a2b3 !important;
    font-size: 1.15rem !important;
}
[data-testid="stSidebar"] [data-testid="stPageLink"] a:hover,
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]:hover {
    background: var(--surface2) !important;
}
[data-testid="stSidebar"] [data-testid="stPageLink"] a:hover p,
[data-testid="stSidebar"] [data-testid="stPageLink"] a:hover [data-testid="stIconMaterial"] {
    color: var(--text) !important;
}
/* Active page */
[data-testid="stSidebar"] [data-testid="stPageLink"] a[aria-current="page"],
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"][aria-current="page"] {
    background: var(--surface) !important;
    box-shadow: var(--shadow-sm), inset 0 0 0 1px var(--border) !important;
}
[data-testid="stSidebar"] [data-testid="stPageLink"] a[aria-current="page"] p,
[data-testid="stSidebar"] [data-testid="stPageLink"] a[aria-current="page"] span:not([data-testid="stIconMaterial"]) {
    color: var(--text) !important;
    font-weight: 600 !important;
}
[data-testid="stSidebar"] [data-testid="stPageLink"] a[aria-current="page"] [data-testid="stIconMaterial"] {
    color: var(--accent) !important;
}

/* Hide the collapse control's text label / keyboard-shortcut hint, but NOT the
   chevron itself — the icon lives in a nested span, so a bare `span` selector
   here swallows it and leaves no way to collapse the sidebar. */
[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] span:not([data-testid="stIconMaterial"]),
[data-testid="stSidebarCollapsedControl"] span:not([data-testid="stIconMaterial"]) {
    font-size: 0 !important;
}
[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] span[data-testid="stIconMaterial"],
[data-testid="stSidebarCollapsedControl"] span[data-testid="stIconMaterial"] {
    font-size: 20px !important;
}
/* Also target any stray tooltip/title text in the sidebar header area */
[data-testid="stSidebar"] > div:first-child > div:first-child > span,
[data-testid="stSidebar"] [title*="key"],
[data-testid="stSidebar"] [aria-label*="key"] {
    font-size: 0 !important;
    visibility: hidden !important;
    width: 0 !important;
    height: 0 !important;
    overflow: hidden !important;
    position: absolute !important;
}

/* ── Hide Plotly chart toolbar (modebar) ── */
.modebar-container { display: none !important; }

/* ── Tabs: segmented "pill" control ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 2px;
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 4px;
    width: fit-content;
    max-width: 100%;
    overflow-x: auto;
    margin-bottom: 0.75rem;
}
.stTabs [data-baseweb="tab"] {
    font-family: var(--font) !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    color: var(--muted) !important;
    background: transparent !important;
    border: none !important;
    border-radius: 9px !important;
    padding: 0.45rem 1rem !important;
    height: auto !important;
    white-space: nowrap;
    transition: color .15s ease, background .15s ease;
}
.stTabs [data-baseweb="tab"] p { font-weight: 600 !important; font-size: 0.85rem !important; }
.stTabs [data-baseweb="tab"]:hover { color: var(--text) !important; }
.stTabs [aria-selected="true"] {
    color: var(--text) !important;
    background: var(--surface) !important;
    box-shadow: var(--shadow-sm) !important;
}
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] { display: none !important; }

/* ── Buttons ──
   Primary = solid accent; everything else is a quiet outlined button, so the
   one action that matters on a page is the one that stands out. */
.stButton button,
.stDownloadButton button,
.stFormSubmitButton button,
.stLinkButton > a {
    font-family: var(--font) !important;
    font-weight: 600 !important;
    font-size: 0.875rem !important;
    border-radius: var(--radius-sm) !important;
    padding: 0.5rem 1.1rem !important;
    min-height: 2.5rem;
    transition: background .15s ease, border-color .15s ease, box-shadow .15s ease, color .15s ease !important;
}
.stButton button[kind="secondary"],
.stDownloadButton button[kind="secondary"],
.stFormSubmitButton button[kind="secondary"],
.stLinkButton > a[kind="secondary"] {
    background: var(--surface) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    box-shadow: var(--shadow-xs) !important;
}
.stButton button[kind="secondary"]:hover,
.stDownloadButton button[kind="secondary"]:hover,
.stFormSubmitButton button[kind="secondary"]:hover,
.stLinkButton > a[kind="secondary"]:hover {
    border-color: var(--border-strong) !important;
    background: #fcfcfd !important;
    color: var(--accent) !important;
    box-shadow: var(--shadow-sm) !important;
}
.stButton button[kind="secondary"] *,
.stDownloadButton button[kind="secondary"] * { color: inherit !important; }
.stButton button[kind="primary"],
.stDownloadButton button[kind="primary"],
.stFormSubmitButton button[kind="primary"],
.stLinkButton > a[kind="primary"] {
    background: var(--accent) !important;
    color: #fff !important;
    border: 1px solid var(--accent) !important;
    box-shadow: 0 1px 2px rgba(16,24,40,0.08), inset 0 1px 0 rgba(255,255,255,0.12) !important;
}
.stButton button[kind="primary"] *,
.stDownloadButton button[kind="primary"] *,
.stFormSubmitButton button[kind="primary"] * { color: #fff !important; }
.stButton button[kind="primary"]:hover,
.stDownloadButton button[kind="primary"]:hover,
.stFormSubmitButton button[kind="primary"]:hover,
.stLinkButton > a[kind="primary"]:hover {
    background: var(--accent-hover) !important;
    border-color: var(--accent-hover) !important;
    box-shadow: 0 4px 12px -2px rgba(79,70,229,0.35) !important;
}
/* The sidebar is narrow: keep its buttons on one line */
[data-testid="stSidebar"] .stButton button {
    font-size: 0.82rem !important;
    padding: 0.45rem 0.7rem !important;
    min-height: 2.3rem;
    white-space: nowrap;
}
.stButton button:focus-visible,
.stDownloadButton button:focus-visible {
    box-shadow: 0 0 0 3px rgba(79,70,229,0.25) !important;
}

/* ── Responsive layout ── */

/* Columns wrap when narrow */
[data-testid="stHorizontalBlock"] {
    flex-wrap: wrap !important;
}
[data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
    min-width: min(320px, 100%) !important;
    flex: 1 1 320px !important;
}

/* ── Mobile bottom navigation bar (hidden on desktop, flex on mobile) ── */
.mobile-nav-bar {
    display: none;
    position: fixed;
    bottom: 0;
    left: 0; right: 0;
    background: rgba(255,255,255,0.92);
    backdrop-filter: saturate(180%) blur(14px);
    -webkit-backdrop-filter: saturate(180%) blur(14px);
    border-top: 1px solid var(--border);
    /* Top padding for the tappable items, bottom padding clears Safari bar
       and Streamlit Cloud badge — the bar's background covers everything below */
    padding: 8px 4px calc(env(safe-area-inset-bottom, 8px) + 52px);
    z-index: 999999;
    box-shadow: 0 -6px 20px rgba(16,24,40,0.06);
    justify-content: space-around;
    align-items: flex-start;
}
.mobile-nav-item {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-decoration: none !important;
    color: var(--muted);
    font-size: 0.58rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    gap: 3px;
    padding: 4px 2px;
    border-radius: 8px;
    transition: color 0.2s;
    min-width: 44px;
    flex-shrink: 0;
    -webkit-tap-highlight-color: transparent;
}
.mobile-nav-item:hover,
.mobile-nav-item.active { color: var(--accent) !important; }
.mobile-nav-item .nav-emoji { font-size: 1.15rem; line-height: 1; }

/* ── Mobile overrides ── */
@media (max-width: 768px) {
    .mobile-nav-bar { display: flex !important; }

    /* Prevent horizontal overflow */
    html, body,
    [data-testid="stAppViewContainer"],
    [data-testid="stApp"] {
        overflow-x: hidden !important;
        max-width: 100vw !important;
    }

    /* Extra bottom padding so content clears the nav bar */
    [data-testid="stMainBlockContainer"] {
        padding-top: 1.25rem !important;
        padding-bottom: 160px !important;
        overflow-x: hidden !important;
    }

    .nfl-page-header .icon { width: 44px; height: 44px; font-size: 1.3rem; border-radius: 12px; }

    /* ── Force sidebar OFF-SCREEN by default on mobile ── */
    [data-testid="stSidebar"] {
        transform: translateX(-100%) !important;
        transition: transform 0.3s ease !important;
        position: fixed !important;
        left: 0 !important; top: 0 !important;
        height: 100vh !important; height: 100dvh !important;
        width: 85vw !important;
        max-width: 300px !important;
        z-index: 999997 !important;
        background: var(--surface) !important;
    }
    /* When our JS adds this class, slide it in */
    [data-testid="stSidebar"].sidebar-open {
        transform: translateX(0) !important;
        box-shadow: 4px 0 24px rgba(0,0,0,0.25) !important;
    }
    /* Hide Streamlit's own sidebar toggles — we use our filter button. The
       off-canvas rules above are driven by the .sidebar-open class, so
       Streamlit's own collapse state has no effect here and its buttons would
       just be dead controls. */
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="stExpandSidebarButton"],
    [data-testid="stSidebarCollapseButton"] {
        display: none !important;
    }
}
</style>
"""

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, -apple-system, sans-serif", color="#0f172a", size=12),
    margin=dict(l=20, r=20, t=52, b=20),
    xaxis=dict(gridcolor="#eef0f4", linecolor="#e4e7ec",
               zerolinecolor="#d0d5dd", tickfont=dict(size=11, color="#667085")),
    yaxis=dict(gridcolor="#eef0f4", linecolor="#e4e7ec",
               zerolinecolor="#d0d5dd", tickfont=dict(size=11, color="#667085")),
    hoverlabel=dict(bgcolor="#0f172a", bordercolor="#0f172a",
                    font=dict(family="Inter, sans-serif", color="#ffffff", size=12)),
    title_font=dict(family="Inter Tight, Inter, sans-serif", size=16, color="#0f172a"),
)
