"""Visual system: a quiet midnight ledger with risk colors reserved for decisions."""

CSS = """
<style>
:root { --ink:#172a34; --muted:#667982; --paper:#f4f7f5; --line:#dce5e1; --teal:#167b72; --gold:#d39a32; }
html, body, [class*="css"] { font-family:'Segoe UI',Arial,sans-serif; color:var(--ink); }
.stApp { background:var(--paper); }
[data-testid="stSidebar"] { background:#142b35; }
[data-testid="stSidebar"] * { color:#e5efec; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#b8cbc7; }
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2 { color:#f3f7f5; }
h1,h2,h3 { font-family:'Segoe UI Variable Display','Segoe UI',sans-serif; letter-spacing:-.035em; }
h1 { font-size:2.35rem!important; font-weight:700!important; }
h2 { font-size:1.35rem!important; }
.block-container { max-width:1440px; padding-top:2.2rem; padding-bottom:3rem; }
[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:8px; padding:16px 18px; }
[data-testid="stMetricLabel"] { color:var(--muted); }
[data-testid="stMetricValue"] { color:var(--ink); font-family:'Segoe UI Variable Display','Segoe UI',sans-serif; }
.stButton button, .stDownloadButton button { border-radius:5px; font-weight:600; }
.stButton button[kind="primary"] { background:var(--teal); border-color:var(--teal); }
div[data-testid="stAlert"] { border-radius:6px; }
.hero { border-left:4px solid var(--gold); padding:4px 0 4px 18px; margin:4px 0 24px; }
.hero p { color:var(--muted); margin:4px 0 0; }
.eyebrow { font-size:.78rem; color:var(--teal); font-weight:700; margin-bottom:5px; }
.footnote { font-size:.82rem; color:var(--muted); }
button:focus-visible, a:focus-visible { outline:3px solid #d39a32!important; outline-offset:2px!important; }
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation:none!important; transition:none!important; } }
</style>
"""
