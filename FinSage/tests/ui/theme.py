"""
FinSage UI theme (bright): palette, CSS and small HTML components.

Palette (dataviz reference palette, light steps; validated on the white card
surface with validate_palette.js --pairs all):
    companies   Apple #2a78d6 · Microsoft #eb6834 · Amazon #1baf7a     (all checks pass; aqua < 3:1 on white,
                                                                      so every bar carries a direct value label)
    waterfall   totals #2a78d6 · decreases #e34948 · increases #1baf7a  (pass; red/aqua CVD in the floor band,
                                                                      so steps also carry +/- signed labels)
    status      good #0ca30c · warning #fab219 · critical #d03b3b       (always with icon + label)
"""

from __future__ import annotations

import html

SURFACE = "#ffffff"
TEXT, TEXT_2, TEXT_3 = "#0f172a", "#475569", "#64748b"
GRID = "rgba(15,23,42,0.08)"
HOVER_BG, HOVER_BORDER = "#ffffff", "#cbd5e1"
NEUTRAL = "#cbd5e1"
COMPANY_COLOR = {"apple": "#2a78d6", "microsoft": "#eb6834", "amazon": "#1baf7a"}
COMPANY_NAME = {"apple": "Apple", "microsoft": "Microsoft", "amazon": "Amazon"}
TOTAL, DECREASE, INCREASE = "#2a78d6", "#e34948", "#1baf7a"
HEAT_SCALE = [[0, "#eef4fd"], [0.5, "#86b6ef"], [1, "#1c5cab"]]      # sequential blue, light -> dark
STATUS = {"success": ("#0ca30c", "✔"), "warning": ("#d97706", "▲"), "info": ("#2a78d6", "ℹ"), "error": ("#d03b3b", "✖")}

CSS = """
<style>
.stApp {
  background:
    radial-gradient(900px 520px at 0% -5%, rgba(42,120,214,0.16), transparent 60%),
    radial-gradient(800px 480px at 100% 0%, rgba(232,123,164,0.16), transparent 55%),
    radial-gradient(900px 600px at 60% 105%, rgba(27,175,122,0.12), transparent 60%),
    #f5f7fc;
}
[data-testid="stSidebar"] { background: linear-gradient(180deg, #ffffff 0%, #eef3ff 100%); border-right: 1px solid #e2e8f0; }
.block-container { padding-top: 3.6rem; max-width: 1400px; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; }
.stTabs [data-baseweb="tab"] { padding: 8px 16px; border-radius: 12px 12px 0 0; font-weight: 700; }
.stTabs [aria-selected="true"] { background: linear-gradient(180deg, rgba(42,120,214,0.12), rgba(42,120,214,0.02)); }
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: #ffffff; border: 1px solid #e6ebf5 !important; border-radius: 18px;
  box-shadow: 0 8px 28px rgba(30,64,175,0.08);
}
.fs-hero {
  position: relative; overflow: hidden; border-radius: 24px; padding: 32px 36px 28px; margin-bottom: 18px;
  background: linear-gradient(115deg, #2563eb 0%, #7c3aed 38%, #db2777 72%, #f97316 100%);
  box-shadow: 0 18px 46px rgba(124,58,237,0.30);
}
.fs-hero:before { content: ""; position: absolute; left: -60px; bottom: -120px; width: 300px; height: 300px;
  border-radius: 50%; background: radial-gradient(circle, rgba(255,255,255,0.22), transparent 70%); }
.fs-hero:after { content: ""; position: absolute; right: -70px; top: -90px; width: 340px; height: 340px;
  border-radius: 50%; background: radial-gradient(circle, rgba(255,255,255,0.25), transparent 70%); }
.fs-hero h1 { color: #ffffff; font-size: 2.2rem; margin: 0 0 6px; letter-spacing: -0.5px; position: relative; }
.fs-hero p { color: rgba(255,255,255,0.95); font-size: 1.03rem; max-width: 920px; margin: 0 0 14px; line-height: 1.55;
  position: relative; }
.fs-chip { display: inline-block; position: relative; padding: 5px 12px; margin: 4px 6px 0 0; border-radius: 999px;
  font-size: 0.8rem; font-weight: 600; background: rgba(255,255,255,0.22); border: 1px solid rgba(255,255,255,0.45);
  color: #fff; }
.fs-kpi { background: #ffffff; border: 1px solid #e6ebf5; border-radius: 18px; padding: 16px 18px; height: 100%;
  box-shadow: 0 8px 24px rgba(30,64,175,0.08); }
.fs-kpi .label { color: #64748b; font-size: 0.76rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.07em; }
.fs-kpi .value { color: #0f172a; font-size: 1.9rem; font-weight: 800; margin: 4px 0 2px; }
.fs-kpi .foot { color: #64748b; font-size: 0.78rem; }
.fs-kpi .bar { height: 5px; border-radius: 5px; margin-bottom: 12px; }
.fs-delta { font-size: 0.85rem; font-weight: 700; }
.fs-section { color: #334155; font-size: 0.78rem; font-weight: 800; letter-spacing: 0.12em; margin: 2px 0 10px; }
.fs-section:before { content: ""; display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 8px;
  background: linear-gradient(135deg, #2563eb, #db2777); }
.fs-pipeline { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.fs-step { padding: 10px 14px; border-radius: 14px; color: #1e293b; font-size: 0.86rem;
  background: linear-gradient(135deg, #eef4ff, #f8eefe); border: 1px solid #dbe4ff; }
.fs-step b { display: block; color: #1d4ed8; font-size: 0.9rem; }
.fs-arrow { color: #a78bfa; font-size: 1.15rem; font-weight: 700; }
.fs-badge { display: inline-flex; align-items: center; gap: 8px; padding: 7px 14px; border-radius: 999px;
  font-weight: 700; font-size: 0.86rem; color: #0f172a; }
.fs-answer { font-size: 1.08rem; line-height: 1.65; color: #0f172a; margin-top: 10px; }
.fs-muted { color: #64748b; font-size: 0.86rem; }
.fs-fact { display: flex; justify-content: space-between; gap: 12px; padding: 9px 12px; margin-bottom: 6px;
  border-radius: 12px; background: #f8faff; border: 1px solid #e6ebf5; color: #0f172a; }
.fs-dot { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 8px; }
</style>
"""


def esc(text) -> str:
    return html.escape(str(text if text is not None else ""))


def md_safe(text: str) -> str:
    """Plain text for st.markdown: '$' would otherwise start LaTeX maths ($79.975 ... $716.924)."""
    return (text or "").replace("$", "\\$")


def hero(title: str, subtitle: str, chips: list[str]) -> str:
    return (f'<div class="fs-hero"><h1>{esc(title)}</h1><p>{esc(subtitle)}</p>'
            + "".join(f'<span class="fs-chip">{esc(c)}</span>' for c in chips if c) + "</div>")


def kpi(label: str, value: str, foot: str = "", delta: float | None = None, delta_suffix: str = "%",
        accent: str = TOTAL) -> str:
    delta_html = ""
    if delta is not None:
        color = STATUS["success"][0] if delta >= 0 else STATUS["error"][0]
        delta_html = (f' <span class="fs-delta" style="color:{color}">{"▲" if delta >= 0 else "▼"} '
                      f'{abs(delta):.2f}{delta_suffix}</span>')
    return (f'<div class="fs-kpi"><div class="bar" style="background:linear-gradient(90deg,{accent},{accent}99)"></div>'
            f'<div class="label">{esc(label)}</div><div class="value">{esc(value)}{delta_html}</div>'
            f'<div class="foot">{esc(foot)}</div></div>')


def badge(status: str, text: str, kind: str) -> str:
    color, icon = STATUS.get(kind, STATUS["info"])
    return (f'<span class="fs-badge" style="background:{color}1f;border:1px solid {color}">'
            f'<span style="color:{color}">{icon}</span>{esc(status)}</span>'
            f'<span class="fs-muted" style="margin-left:10px">{esc(text)}</span>')


def pipeline(steps: list[tuple[str, str]]) -> str:
    parts = []
    for i, (name, detail) in enumerate(steps):
        if i:
            parts.append('<span class="fs-arrow">➜</span>')
        parts.append(f'<div class="fs-step"><b>{esc(name)}</b>{esc(detail)}</div>')
    return f'<div class="fs-pipeline">{"".join(parts)}</div>'


def section(title: str) -> str:
    return f'<div class="fs-section">{esc(title)}</div>'
