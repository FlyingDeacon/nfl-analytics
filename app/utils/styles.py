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

# Card-back palettes: each team's colours knocked back to the dusty,
# one-ink look of an 80s card back. (stock, ink, light, accent): stock is the
# card board, ink the printing colour, light the panel tint, accent the trim.
CARD_PALETTES = {
    "ARI": ("#e7b3a3", "#5c1528", "#f6dacf", "#1d1d1d"),
    "ATL": ("#e9aea4", "#3d0c12", "#f7d8d1", "#1d1d1d"),
    "BAL": ("#c7bde6", "#241452", "#e6e0f4", "#b08a1e"),
    "BUF": ("#b8cdea", "#0c2a66", "#e1eaf6", "#c8262f"),
    "CAR": ("#a9d6ec", "#0d2a3a", "#dcf0f8", "#1d1d1d"),
    "CHI": ("#f2bf9a", "#0b162a", "#f9e0cc", "#c83803"),
    "CIN": ("#f6b48c", "#2a1206", "#fbd9c2", "#1d1d1d"),
    "CLE": ("#f3b48d", "#3a2005", "#f9dac4", "#e8541c"),
    "DAL": ("#c3cbd6", "#041e42", "#e5e9ef", "#6f7e88"),
    "DEN": ("#f7bd94", "#0a2343", "#fbdec8", "#e2571a"),
    "DET": ("#b5d3ea", "#0a3d63", "#e0edf7", "#8f979c"),
    "GB":  ("#f2d58a", "#1d3a2e", "#f9eac2", "#1d3a2e"),
    "HOU": ("#c8d0dc", "#03202f", "#e6eaf0", "#a71930"),
    "IND": ("#c0cfe3", "#002c5f", "#e3eaf3", "#7d8a95"),
    "JAX": ("#a8d4d6", "#06363e", "#dcefef", "#c99a2e"),
    "KC":  ("#f4b0ae", "#6e0c18", "#fad7d5", "#e8a90e"),
    "LAC": ("#b3d7f0", "#0a2a52", "#ddeefa", "#e5ac0a"),
    "LAR": ("#b9c9ec", "#0b2463", "#e2e9f7", "#e5b400"),
    "LV":  ("#cfd2d3", "#141414", "#eceeee", "#6e7377"),
    "MIA": ("#a6dcdc", "#00505a", "#dbf1f0", "#f26a21"),
    "MIN": ("#cdbde6", "#33175a", "#e9e0f4", "#e6aa1f"),
    "NE":  ("#c0cad8", "#0b2140", "#e3e8ef", "#c8262f"),
    "NO":  ("#e8d9b5", "#1d1a14", "#f5ecd6", "#9a7a3c"),
    "NYG": ("#b8c3e3", "#0b2265", "#e1e6f4", "#b3202f"),
    "NYJ": ("#b0d6c2", "#0e3e2d", "#dceee4", "#1d1d1d"),
    "PHI": ("#a9cfcf", "#00373d", "#dcecec", "#7e888c"),
    "PIT": ("#f4d27a", "#141414", "#f9e7b9", "#c8262f"),
    "SEA": ("#bcd1c3", "#0b2140", "#e3ede6", "#4f9a1f"),
    "SF":  ("#ebc0b0", "#6e0a0a", "#f6e0d6", "#a88a4a"),
    "TB":  ("#eeb0a7", "#3a2c22", "#f7d8d2", "#c9361a"),
    "TEN": ("#bcd6ef", "#0c2340", "#e1edf8", "#c8262f"),
    "WAS": ("#e9b9a7", "#4a1010", "#f6ddd2", "#d99a10"),
}
CARD_PALETTES["LA"] = CARD_PALETTES["LAR"]
# Players with no team on file keep the original salmon Topps back
DEFAULT_CARD_PALETTE = ("#eeb487", "#4a1d12", "#f6cfa9", "#c8322b")


NFL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Alfa+Slab+One&family=Oswald:wght@400;500;600;700&family=Archivo:wght@400;500;600;700;800&family=Archivo+Narrow:wght@500;600;700&family=Yellowtail&display=swap');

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

/* ══════════════════════════════════════════════════════════════════════════
   VINTAGE CARD THEME
   The whole site is printed on 1970s/80s football-card stock: cream board,
   one warm brown-black ink, and the spot colours Topps and Score leaned on —
   red, mustard, kelly green, royal blue. Shapes come from the cards too:
   ribbon name banners, oval photo windows, round card-number badges, the
   striped green border of the '86 set and hard offset "printed" shadows.
   ══════════════════════════════════════════════════════════════════════════ */
:root {
    --ink:         #2a2119;
    --ink-soft:    #4a3b2b;
    --stock:       #f1e6cb;   /* card board */
    --stock-light: #f8f0dc;   /* printed panel */
    --stock-dark:  #e7d8b1;
    --red:         #c8322b;
    --red-dark:    #9e231e;
    --mustard:     #e8b43a;
    --mustard-soft:#f4d98d;
    --kelly:       #1f6b37;
    --kelly-light: #2e8a49;
    --royal:       #1f4f9a;
    --orange:      #e0702a;
    --salmon:      #eaa67a;   /* 1970 card-back stock */

    /* Names the pages already use, remapped onto the card palette */
    --bg:          var(--stock);
    --surface:     var(--stock-light);
    --surface2:    var(--stock-dark);
    --card-bg:     var(--stock-dark);
    --border:      #b9a57d;
    --border-strong: var(--ink);
    --accent:      var(--red);
    --accent-hover:var(--red-dark);
    --accent-soft: #f6dcc9;
    --accent2:     var(--kelly);
    --accent2-soft:#d9ead0;
    --text:        var(--ink);
    --text-sec:    var(--ink-soft);
    --muted:       #7a6447;
    --radius:      7px;
    --radius-sm:   5px;
    --shadow-xs:   1px 1px 0 rgba(42,33,25,0.55);
    --shadow-sm:   3px 3px 0 var(--ink);
    --shadow-md:   4px 4px 0 var(--ink);
    --shadow-lg:   6px 6px 0 var(--ink);
    --font:        'Archivo', 'Helvetica Neue', Arial, sans-serif;
    --font-label:  'Oswald', 'Archivo Narrow', 'Arial Narrow', sans-serif;
    --font-display:'Alfa Slab One', 'Rockwell', Georgia, serif;
    --font-script: 'Yellowtail', 'Brush Script MT', cursive;
    --glass:       var(--stock-light);
    --glass-border:var(--border);

    /* Ben-Day halftone dots, as on cheap four-colour card printing */
    --halftone: radial-gradient(rgba(42,33,25,0.16) 1.1px, transparent 1.5px);

    /* Fine paper grain, tinted brown, laid over every board surface */
    --grain: url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='180' height='180'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='.85' numOctaves='2' stitchTiles='stitch'/><feColorMatrix values='0 0 0 0 .32  0 0 0 0 .24  0 0 0 0 .13  0 0 0 .11 0'/></filter><rect width='100%' height='100%' filter='url(%23n)'/></svg>");
}

html, body,
[data-testid="stAppViewContainer"],
[data-testid="stApp"] {
    background-color: var(--stock) !important;
    color: var(--ink) !important;
    font-family: var(--font);
}
[data-testid="stAppViewContainer"] {
    background-image: var(--grain),
        radial-gradient(ellipse at 50% 0%, rgba(255,250,235,0.7), transparent 60%) !important;
    background-attachment: fixed !important;
}

[data-testid="stMainBlockContainer"] {
    padding: 2rem clamp(0.75rem, 3vw, 3rem) 3rem !important;
    max-width: 1480px !important;
    box-sizing: border-box !important;
    overflow-x: hidden !important;
}

/* ── Typography ── */
h1, h2 {
    font-family: var(--font-display) !important;
    font-weight: 400 !important;
    letter-spacing: 0.01em !important;
    text-transform: uppercase;
    color: var(--ink) !important;
}
h3, h4, h5 {
    font-family: var(--font-label) !important;
    font-weight: 700 !important;
    text-transform: uppercase;
    letter-spacing: 0.06em !important;
    color: var(--ink) !important;
}
h2 { font-size: 1.5rem !important; }
h3 {
    font-size: 1.25rem !important;
    display: flex; align-items: center; gap: 10px;
}
/* A short red-over-mustard tab in front of section headings, like the
   colour bars that ran across card backs */
h3::before {
    content: ''; flex: none;
    width: 22px; height: 12px;
    background: linear-gradient(var(--red) 0 6px, var(--mustard) 6px 12px);
    border: 1.5px solid var(--ink);
    border-radius: 2px;
}
h4 { font-size: 1.02rem !important; color: var(--red) !important; }
[data-testid="stMarkdownContainer"] p { line-height: 1.6; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
    color: var(--muted) !important;
}
a { color: var(--royal); }

/* ── Sidebar: the striped kelly-green border of the '86 set ── */
[data-testid="stSidebar"] {
    background-color: var(--kelly) !important;
    background-image:
        repeating-linear-gradient(-58deg, transparent 0 26px,
            rgba(255,255,255,0.07) 26px 34px),
        var(--grain) !important;
    border-right: 4px solid var(--ink) !important;
    box-shadow: inset -6px 0 0 var(--mustard) !important;
}
/* Material icons render as ligatures, so forcing a text font on them would
   print the raw glyph name ("keyboard_double_arrow_left") instead of the
   icon — exempt them from the blanket sidebar font override. */
[data-testid="stSidebar"] *:not([data-testid="stIconMaterial"]) {
    font-family: var(--font) !important;
}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stRadio label,
[data-testid="stSidebar"] .stMultiSelect label,
[data-testid="stSidebar"] .stSlider label {
    font-family: var(--font-label) !important;
    font-size: 0.8rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    color: var(--mustard) !important;
}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] * {
    color: #d7e8cf !important;
    font-size: 0.76rem !important;
}
[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background: var(--stock-light) !important;
    border: 2px solid var(--ink) !important;
}
[data-testid="stSidebar"] [data-baseweb="select"] * { color: var(--ink) !important; }
[data-testid="stSidebar"] [data-baseweb="select"] svg { fill: var(--ink) !important; }

/* ── Form elements ── */
[data-testid="stSelectbox"] > div > div,
[data-baseweb="select"] > div,
[data-baseweb="input"] {
    background: var(--stock-light) !important;
    border: 2px solid var(--ink) !important;
    color: var(--ink) !important;
    border-radius: var(--radius-sm) !important;
    box-shadow: none !important;
}
[data-baseweb="input"] > div { background: transparent !important; border: none !important; }
[data-baseweb="select"] > div:focus-within,
[data-baseweb="input"]:focus-within {
    box-shadow: 3px 3px 0 var(--red) !important;
}
[data-testid="stWidgetLabel"] p {
    font-family: var(--font-label) !important;
    font-weight: 600 !important;
    font-size: 0.82rem !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--ink-soft) !important;
}
/* Dropdown menus are portalled to <body>: give them the card look too */
[data-baseweb="popover"] ul,
[data-baseweb="menu"] {
    background: var(--stock-light) !important;
    border: 2px solid var(--ink) !important;
}
[data-baseweb="popover"] li { color: var(--ink) !important; }

/* Segmented controls / pills: pennant buttons */
/* Newer Streamlit keeps the options on one row that scrolls sideways when it
   runs out of room; wrap them onto a second row instead, so all show. */
[data-testid="stButtonGroup"] > div {
    flex-wrap: wrap !important;
    overflow: visible !important;
    row-gap: 6px;
}
[data-testid="stButtonGroup"] button {
    font-family: var(--font-label) !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    font-weight: 600 !important;
    background: var(--stock-light) !important;
    border: 2px solid var(--ink) !important;
    color: var(--ink) !important;
}
/* The selected option: older Streamlit marks it with kind="...Active", newer
   with aria-checked="true", or data-selected="true" when several can be picked. */
[data-testid="stButtonGroup"] button[kind$="Active"],
[data-testid="stButtonGroup"] button[data-selected="true"],
[data-testid="stButtonGroup"] button[aria-checked="true"] {
    background: var(--red) !important;
    color: var(--stock-light) !important;
}
[data-testid="stButtonGroup"] button[kind$="Active"] *,
[data-testid="stButtonGroup"] button[data-selected="true"] *,
[data-testid="stButtonGroup"] button[aria-checked="true"] * { color: var(--stock-light) !important; }

/* Radio dots and checkboxes in ink */
[data-baseweb="radio"] div:first-child { border-color: var(--ink) !important; }

/* ── DataFrame: a printed stat box ── */
[data-testid="stDataFrame"] {
    border: 2px solid var(--ink) !important;
    border-radius: var(--radius) !important;
    overflow: hidden;
    box-shadow: var(--shadow-sm) !important;
    background: var(--stock-light) !important;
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
    border: 2px solid var(--ink);
    border-radius: var(--radius);
    overflow: hidden;
    background: var(--stock-light);
    font-variant-numeric: tabular-nums;
}
[data-testid="stMarkdownContainer"] th,
[data-testid="stTable"] th {
    background: var(--ink) !important;
    color: var(--stock-light) !important;
    font-family: var(--font-label);
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-weight: 600;
}

/* ── Metrics: stat boxes from the back of the card ── */
[data-testid="stMetric"] {
    background: var(--stock-light) !important;
    background-image: var(--grain) !important;
    border: 2px solid var(--ink) !important;
    border-top: 8px solid var(--red) !important;
    border-radius: var(--radius) !important;
    padding: 0.85rem 1.1rem 0.95rem !important;
    box-shadow: var(--shadow-sm) !important;
}
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p {
    color: var(--ink-soft) !important;
    font-family: var(--font-label) !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.1em !important;
}
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] div {
    color: var(--ink) !important;
    font-family: var(--font-display) !important;
    font-weight: 400 !important;
    letter-spacing: 0.01em;
    font-variant-numeric: tabular-nums;
}
[data-testid="stMetricDelta"] { font-family: var(--font-label) !important; font-weight: 600 !important; }

/* ── Expander ── */
[data-testid="stExpander"] details {
    background: var(--stock-light) !important;
    border: 2px solid var(--ink) !important;
    border-radius: var(--radius) !important;
    box-shadow: var(--shadow-xs) !important;
}
[data-testid="stExpander"] summary {
    font-family: var(--font-label) !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    border-radius: var(--radius) !important;
}
[data-testid="stExpander"] summary p { font-family: var(--font-label) !important; font-weight: 600 !important; }
[data-testid="stExpander"] summary:hover { color: var(--red) !important; }

/* ── Alerts ── */
[data-testid="stAlert"] > div,
[data-testid="stAlertContainer"] {
    border-radius: var(--radius-sm) !important;
    border: 2px solid var(--ink) !important;
}

/* ── Chart containers: printed panel with a hard shadow ── */
[data-testid="stPlotlyChart"] {
    background: var(--stock-light);
    background-image: var(--grain);
    border: 2px solid var(--ink);
    border-radius: var(--radius);
    box-shadow: var(--shadow-sm);
    padding: 6px 4px 2px;
    overflow: hidden;
}

hr {
    border: none !important;
    height: 6px !important;
    background: linear-gradient(var(--ink) 0 2px, transparent 2px 4px, var(--ink) 4px 6px) !important;
    margin: 2rem 0 !important;
    opacity: 0.85;
}

::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-track { background: var(--stock-dark); }
::-webkit-scrollbar-thumb {
    background: var(--ink-soft); border-radius: 0;
    border: 2px solid var(--stock-dark);
}

/* ── Page header: a card-front name banner ──
   The icon sits in a round mustard "card number" badge; the title is a red
   swallowtail ribbon in slab caps with a mis-registered ink shadow, the way
   cheap four-colour printing drifted. */
.nfl-page-header {
    display: flex; align-items: center; gap: 14px;
    margin: 0 0 0.9rem 0; padding: 0.25rem 0 0;
    overflow: visible; word-break: break-word;
    background: transparent; border: none; box-shadow: none;
}
.nfl-page-header .icon {
    font-size: 1.7rem; line-height: 1;
    background-color: var(--mustard);
    border: 3px solid var(--ink);
    box-shadow: var(--shadow-sm);
    width: 62px; height: 62px; flex: none;
    display: flex; align-items: center; justify-content: center;
    border-radius: 50%;
    background-position: center; background-repeat: no-repeat; background-size: 64%;
}
.nfl-page-header .title {
    display: inline-block;
    font-family: var(--font-display);
    font-size: clamp(1.45rem, 2.7vw, 2.25rem); font-weight: 400;
    text-transform: uppercase;
    letter-spacing: 0.02em;
    color: var(--stock-light);
    background: var(--red);
    padding: 0.28em 1.5em 0.22em 0.55em;
    line-height: 1.1;
    text-shadow: 2px 2px 0 var(--ink);
    clip-path: polygon(0 0, 100% 0, calc(100% - 0.75em) 50%, 100% 100%, 0 100%);
    filter: drop-shadow(3px 3px 0 var(--ink));
}
.nfl-page-header .subtitle {
    font-family: var(--font-label);
    font-size: 0.86rem; color: var(--ink-soft);
    margin-top: 8px; padding-left: 2px;
    text-transform: uppercase; letter-spacing: 0.1em;
    font-weight: 500;
}

/* ── Stat card: a little printed panel ── */
.stat-card {
    background: var(--stock-light);
    background-image: var(--grain);
    border: 2px solid var(--ink);
    border-radius: var(--radius);
    padding: 1.15rem 1.3rem;
    margin: 6px 0;
    text-align: center;
    box-shadow: var(--shadow-sm);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
    position: relative;
}
.stat-card:hover {
    transform: translate(-1px, -1px);
    box-shadow: var(--shadow-md);
}
.stat-card .label {
    display: inline-block;
    font-family: var(--font-label);
    font-size: 0.74rem; text-transform: uppercase;
    letter-spacing: 0.12em; color: var(--stock-light);
    background: var(--ink);
    padding: 2px 10px;
    font-weight: 600; margin-bottom: 10px;
    border-radius: 2px;
}
.stat-card .value {
    font-family: var(--font-display);
    font-size: 1.8rem; font-weight: 400;
    text-transform: uppercase;
    letter-spacing: 0.01em;
    font-variant-numeric: tabular-nums;
    color: var(--red); line-height: 1.05;
    text-shadow: 1px 1px 0 var(--ink);
}
.stat-card .sub {
    font-family: var(--font-label);
    font-size: 0.82rem; color: var(--ink-soft);
    margin-top: 8px; font-weight: 500;
    text-transform: uppercase; letter-spacing: 0.06em;
    font-variant-numeric: tabular-nums;
}

/* ── Header rule: red and mustard print stripes ── */
.accent-rule,
.gold-rule {
    height: 10px;
    background: linear-gradient(var(--red) 0 4px, transparent 4px 6px, var(--mustard) 6px 10px);
    border: none;
    border-radius: 0;
    margin: 0.35rem 0 1.5rem 0;
}

/* ── "Data updated" stamp ── */
.nfl-updated {
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 7px;
    margin: -1.05rem 0 1.4rem 0;
    font-family: var(--font-label);
    font-size: 0.72rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--muted);
}
.nfl-updated .dot {
    width: 8px; height: 8px;
    border-radius: 50%;
    background: var(--kelly-light);
    border: 1.5px solid var(--ink);
    flex: none;
}
@media (max-width: 768px) {
    .nfl-updated { justify-content: flex-start; font-size: 0.66rem; }
}

/* ── Sidebar brand: a mustard nameplate ── */
.sidebar-brand {
    display: flex; align-items: center; gap: 10px;
    padding: 0.7rem 0.7rem 0.75rem;
    margin: 0.2rem 0 0.6rem;
    background: var(--stock-light);
    background-image: var(--grain);
    border: 3px solid var(--ink);
    border-radius: 6px;
    box-shadow: 4px 4px 0 var(--ink);
}
.sidebar-brand .logo-mark {
    width: 40px; height: 40px; flex: none;
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    background: var(--red);
    border: 2.5px solid var(--ink);
}
.sidebar-brand .logo-mark svg { display: block; }
.sidebar-brand .logo-text {
    font-family: var(--font-display) !important;
    font-size: 1.12rem; font-weight: 400;
    text-transform: uppercase;
    letter-spacing: 0.02em;
    color: var(--ink) !important; line-height: 1;
}
.sidebar-brand .logo-text,
.sidebar-brand .logo-text .accent { font-family: var(--font-display) !important; }
.sidebar-brand .logo-text .accent { color: var(--red) !important; }
.sidebar-brand .logo-sub {
    font-family: var(--font-label) !important;
    font-size: 0.68rem; font-weight: 500;
    text-transform: uppercase; letter-spacing: 0.12em;
    color: var(--ink-soft) !important; margin-top: 4px;
}
.sidebar-brand .logo-icon { font-size: 1.6rem; line-height: 1; }

.sidebar-divider {
    height: 6px;
    background: linear-gradient(var(--mustard) 0 2px, transparent 2px 4px, var(--mustard) 4px 6px);
    margin: 0.9rem 0; border: none; opacity: 0.85;
}

/* Section labels: little pennants */
.sidebar-section-label,
.sidebar-filters-label {
    display: inline-block;
    font-family: var(--font-label) !important;
    font-size: 0.72rem; text-transform: uppercase;
    letter-spacing: 0.16em;
    color: var(--ink) !important;
    background: var(--mustard);
    font-weight: 700;
    padding: 2px 18px 2px 8px; margin: 0.8rem 0 0.35rem 2px;
    clip-path: polygon(0 0, 100% 0, calc(100% - 9px) 50%, 100% 100%, 0 100%);
}

/* Hide Streamlit's auto-generated nav — we use manual st.page_link instead */
[data-testid="stSidebarNav"] {
    display: none !important;
}

/* Tighten the vertical rhythm of the link list */
[data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stPageLink"]) {
    margin-bottom: -0.7rem;
}

/* Page links */
[data-testid="stSidebar"] [data-testid="stPageLink"] a,
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] {
    border-radius: 4px !important;
    padding: 0.36rem 0.6rem !important;
    border: 2px solid transparent;
    transition: background 0.12s, border-color 0.12s;
}
[data-testid="stSidebar"] [data-testid="stPageLink"] p,
[data-testid="stSidebar"] [data-testid="stPageLink"] span:not([data-testid="stIconMaterial"]) {
    font-family: var(--font-label) !important;
    font-size: 0.95rem !important;
    font-weight: 500 !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #f8efd6 !important;
}
/* Our own hand-drawn icons are painted over the Material placeholder glyph
   (see nav.py), so the glyph itself is hidden */
[data-testid="stSidebar"] [data-testid="stPageLink"] [data-testid="stIconMaterial"] {
    color: transparent !important;
    font-size: 0 !important;
    width: 26px !important; height: 26px !important; min-width: 26px;
    display: inline-block !important;
    background-position: center; background-repeat: no-repeat; background-size: contain;
    filter: drop-shadow(1.5px 1.5px 0 rgba(0,0,0,0.35));
}
[data-testid="stSidebar"] [data-testid="stPageLink"] a:hover,
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]:hover {
    background: rgba(0,0,0,0.18) !important;
}
/* Active page: a cream name plate */
[data-testid="stSidebar"] [data-testid="stPageLink"] a[aria-current="page"],
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"][aria-current="page"] {
    background: var(--stock-light) !important;
    border-color: var(--ink);
    box-shadow: 3px 3px 0 var(--ink) !important;
}
[data-testid="stSidebar"] [data-testid="stPageLink"] a[aria-current="page"] p,
[data-testid="stSidebar"] [data-testid="stPageLink"] a[aria-current="page"] span:not([data-testid="stIconMaterial"]) {
    color: var(--ink) !important;
    font-weight: 700 !important;
}
[data-testid="stSidebar"] [data-testid="stPageLink"] a[aria-current="page"] [data-testid="stIconMaterial"] {
    color: var(--red) !important;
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
[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] span[data-testid="stIconMaterial"] {
    color: var(--mustard) !important;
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

/* ── Tabs: a row of pennant buttons ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background: transparent;
    border-bottom: 3px solid var(--ink);
    padding: 0;
    overflow-x: auto;
    margin-bottom: 0.9rem;
}
.stTabs [data-baseweb="tab"] {
    font-family: var(--font-label) !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--ink) !important;
    background: var(--stock-dark) !important;
    border: 2px solid var(--ink) !important;
    border-bottom: none !important;
    border-radius: 6px 6px 0 0 !important;
    padding: 0.45rem 1.05rem !important;
    height: auto !important;
    white-space: nowrap;
}
.stTabs [data-baseweb="tab"] p {
    font-family: var(--font-label) !important;
    font-weight: 600 !important; font-size: 0.9rem !important;
}
.stTabs [data-baseweb="tab"]:hover { background: var(--mustard-soft) !important; }
.stTabs [aria-selected="true"] {
    color: var(--stock-light) !important;
    background: var(--red) !important;
}
.stTabs [aria-selected="true"] p { color: var(--stock-light) !important; }
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] { display: none !important; }

/* ── Buttons: printed tickets that press down when clicked ── */
.stButton button,
.stDownloadButton button,
.stFormSubmitButton button,
.stLinkButton > a {
    font-family: var(--font-label) !important;
    font-weight: 600 !important;
    font-size: 0.92rem !important;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    border-radius: var(--radius-sm) !important;
    padding: 0.45rem 1.1rem !important;
    min-height: 2.5rem;
    border: 2px solid var(--ink) !important;
    box-shadow: 3px 3px 0 var(--ink) !important;
    transition: transform .08s ease, box-shadow .08s ease, background .12s ease !important;
}
.stButton button p,
.stDownloadButton button p,
.stFormSubmitButton button p {
    font-family: var(--font-label) !important;
    font-weight: 600 !important;
}
.stButton button:hover,
.stDownloadButton button:hover,
.stFormSubmitButton button:hover,
.stLinkButton > a:hover {
    transform: translate(-1px, -1px);
    box-shadow: 4px 4px 0 var(--ink) !important;
}
.stButton button:active,
.stDownloadButton button:active,
.stFormSubmitButton button:active {
    transform: translate(3px, 3px);
    box-shadow: 0 0 0 var(--ink) !important;
}
.stButton button[kind="secondary"],
.stDownloadButton button[kind="secondary"],
.stFormSubmitButton button[kind="secondary"],
.stLinkButton > a[kind="secondary"] {
    background: var(--stock-light) !important;
    color: var(--ink) !important;
}
.stButton button[kind="secondary"]:hover,
.stDownloadButton button[kind="secondary"]:hover { background: var(--mustard-soft) !important; }
.stButton button[kind="secondary"] *,
.stDownloadButton button[kind="secondary"] * { color: var(--ink) !important; }
.stButton button[kind="primary"],
.stDownloadButton button[kind="primary"],
.stFormSubmitButton button[kind="primary"],
.stLinkButton > a[kind="primary"] {
    background: var(--red) !important;
    color: var(--stock-light) !important;
}
.stButton button[kind="primary"] *,
.stDownloadButton button[kind="primary"] *,
.stFormSubmitButton button[kind="primary"] * { color: var(--stock-light) !important; }
.stButton button[kind="primary"]:hover,
.stDownloadButton button[kind="primary"]:hover,
.stFormSubmitButton button[kind="primary"]:hover { background: var(--red-dark) !important; }

/* The sidebar is narrow: keep its buttons on one line */
[data-testid="stSidebar"] .stButton button,
[data-testid="stSidebar"] .stButton button p {
    font-size: 0.8rem !important;
    letter-spacing: 0.03em !important;
}
[data-testid="stSidebar"] .stButton button {
    padding: 0.4rem 0.5rem !important;
    min-height: 2.3rem;
    white-space: nowrap;
}
[data-testid="stSidebar"] .stButton button[kind="primary"] { background: var(--red) !important; }
[data-testid="stSidebar"] .stButton button[kind="secondary"] { background: var(--stock-light) !important; }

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
    background: var(--stock-light);
    background-image: var(--grain);
    border-top: 3px solid var(--ink);
    box-shadow: 0 -5px 0 var(--red);
    /* Top padding for the tappable items, bottom padding clears Safari bar
       and Streamlit Cloud badge — the bar's background covers everything below */
    padding: 8px 4px calc(env(safe-area-inset-bottom, 8px) + 52px);
    z-index: 999999;
    justify-content: space-around;
    align-items: flex-start;
}
.mobile-nav-item {
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-decoration: none !important;
    color: var(--ink);
    font-family: var(--font-label);
    font-size: 0.62rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    gap: 3px;
    padding: 4px 2px;
    border-radius: 4px;
    transition: color 0.2s;
    min-width: 44px;
    flex-shrink: 0;
    -webkit-tap-highlight-color: transparent;
}
.mobile-nav-item:hover,
.mobile-nav-item.active { color: var(--red) !important; }
.mobile-nav-item .nav-emoji { font-size: 1.15rem; line-height: 1; }
.mobile-nav-item .nav-emoji svg { display: block; }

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

    .nfl-page-header { gap: 10px; }
    .nfl-page-header .icon { width: 48px; height: 48px; font-size: 1.3rem; }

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
    }
    /* When our JS adds this class, slide it in */
    [data-testid="stSidebar"].sidebar-open {
        transform: translateX(0) !important;
        box-shadow: 4px 0 24px rgba(0,0,0,0.35) !important;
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
    font=dict(family="Archivo, Arial, sans-serif", color="#2a2119", size=12),
    margin=dict(l=20, r=20, t=52, b=20),
    xaxis=dict(gridcolor="#dccba3", linecolor="#2a2119",
               zerolinecolor="#2a2119", tickfont=dict(family="Oswald, Arial Narrow, sans-serif",
                                                      size=12, color="#4a3b2b")),
    yaxis=dict(gridcolor="#dccba3", linecolor="#2a2119",
               zerolinecolor="#2a2119", tickfont=dict(family="Oswald, Arial Narrow, sans-serif",
                                                      size=12, color="#4a3b2b")),
    hoverlabel=dict(bgcolor="#2a2119", bordercolor="#e8b43a",
                    font=dict(family="Archivo, sans-serif", color="#f8f0dc", size=12)),
    title_font=dict(family="Oswald, Arial Narrow, sans-serif", size=18, color="#2a2119"),
)
