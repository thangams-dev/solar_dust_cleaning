from ui.common import css_color_variables


def dashboard_css(dark: bool = False) -> str:
    return f"""
    <style>
    {css_color_variables(dark)}
    html, body, [data-testid="stAppViewContainer"] {{
      background: var(--app-bg); color: var(--text-main);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    }}
    [data-testid="stHeader"] {{ background: var(--palette-transparent); }}
    #MainMenu, footer {{ visibility:hidden; }}
    .stAppDeployButton, [data-testid="stToolbarActions"] {{ display:none; }}
    [data-testid="stMain"] {{ background: var(--app-bg); }}
    .block-container {{ padding: 1.4rem 2rem 2.5rem; max-width: 1540px; }}
    [data-testid="stSidebar"] {{ background: var(--sidebar-bg); border-right: 1px solid var(--sidebar-border); }}
    [data-testid="stSidebar"] > div:first-child {{ background: var(--sidebar-bg); }}
    [data-testid="stSidebar"] * {{ color: var(--palette-sidebar-text); }}
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {{ color: var(--sidebar-muted); }}
    [data-testid="stSidebar"] [role="radiogroup"] {{ gap: .3rem; }}
    [data-testid="stSidebar"] [role="radiogroup"] label {{
      border-radius: 8px; padding: .55rem .65rem; margin: 0;
      color: var(--sidebar-nav-text); background: var(--sidebar-nav-bg);
      transition: background .15s ease;
    }}
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {{ background: var(--sidebar-nav-hover); }}
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {{
      background: var(--sidebar-active-bg); color: var(--sidebar-active-text);
      border: 1px solid var(--sidebar-active-border);
    }}
    [data-testid="stSidebar"] [role="radiogroup"] label p {{ color: inherit !important; }}
    [data-testid="stVerticalBlockBorderWrapper"] > div {{
      background: var(--card-bg); border-color: var(--border-color) !important;
      border-radius: 12px !important; box-shadow: 0 1px 3px var(--shadow-soft);
    }}
    [data-testid="stMetric"] {{
      background: var(--card-bg); border: 1px solid var(--border-color);
      border-radius: 12px; padding: 1rem 1.1rem; box-shadow: 0 1px 3px var(--shadow-soft);
    }}
    [data-testid="stMetricLabel"], [data-testid="stMetricDelta"] {{ color: var(--text-secondary); }}
    [data-testid="stMetricValue"] {{ color: var(--text-main); font-size: 1.65rem; font-weight: 650; }}
    h1 {{ font-size: 1.55rem !important; letter-spacing: -.025em; color: var(--text-main); }}
    h2 {{ font-size: 1.25rem !important; color: var(--text-main); }}
    h3 {{ font-size: 1rem !important; color: var(--text-main); }}
    p, label, [data-testid="stCaptionContainer"] {{ color: var(--text-secondary); }}
    .brand-mark {{
      display:flex; align-items:center; gap:.65rem; margin:.2rem 0 1.6rem;
    }}
    .brand-icon {{
      width:38px; height:38px; border-radius:10px; background:var(--brand-icon-bg);
      display:flex; align-items:center; justify-content:center; color:var(--brand-icon-text);
      font-size:21px; font-weight:700;
    }}
    .brand-name {{ color:var(--palette-brand-name); font-size:1.04rem; font-weight:700; letter-spacing:.02em; }}
    .brand-subtitle {{ color:var(--brand-subtitle); font-size:.72rem; margin-top:2px; }}
    .top-header {{
      display:flex; justify-content:space-between; align-items:flex-start;
      gap:1rem; border-bottom:1px solid var(--border-color);
      padding:0 0 1rem; margin:0 0 1.15rem;
    }}
    .top-header-copy h1 {{ margin:0 0 .22rem; }}
    .top-header-copy p {{ margin:0; color:var(--text-secondary); font-size:.9rem; }}
    .top-header h1 {{ margin:0 0 .22rem; }}
    .top-header p {{ margin:0; color:var(--text-secondary); font-size:.9rem; }}
    .header-meta {{ display:flex; align-items:center; gap:.6rem; flex-wrap:wrap; justify-content:flex-end; }}
    .status-badge {{
      display:inline-flex; align-items:center; gap:.4rem; border-radius:999px;
      padding:.3rem .62rem; font-size:.74rem; font-weight:650; white-space:nowrap;
      border:1px solid var(--palette-transparent);
    }}
    .status-dot {{ width:7px; height:7px; border-radius:50%; background:currentColor; }}
    .status-good {{ color:var(--status-good-text); background:var(--palette-status-good-bg); border-color:var(--palette-status-good-border); }}
    .status-warning {{ color:var(--status-warning-text); background:var(--palette-status-warning-bg); border-color:var(--palette-status-warning-border); }}
    .status-critical {{ color:var(--status-critical-text); background:var(--palette-status-critical-bg); border-color:var(--palette-status-critical-border); }}
    .status-info {{ color:var(--status-info-text); background:var(--palette-status-info-bg); border-color:var(--palette-status-info-border); }}
    .status-neutral {{ color:var(--status-neutral-text); background:var(--palette-status-neutral-bg); border-color:var(--palette-status-neutral-border); }}
    .metric-icon {{
      width:38px; height:38px; display:flex; align-items:center; justify-content:center;
      border-radius:10px; background:var(--metric-icon-bg); color:var(--metric-icon-text); font-size:1.15rem;
    }}
    .metric-label {{ color:var(--text-secondary); font-size:.8rem; font-weight:550; }}
    .metric-value {{ color:var(--text-main); font-size:1.55rem; font-weight:700; line-height:1.3; }}
    .metric-unit {{ color:var(--text-secondary); font-size:.86rem; font-weight:500; }}
    .section-heading {{ display:flex; align-items:baseline; gap:.7rem; margin:.15rem 0 .8rem; }}
    .section-heading h3 {{ margin:0; }}
    .section-heading span {{ color:var(--text-secondary); font-size:.78rem; }}
    [data-testid="stDataFrame"], [data-testid="stTable"] {{ border:1px solid var(--border-color); border-radius:10px; }}
    div[data-testid="stAlert"] {{ border-radius:10px; }}
    div.stButton > button {{ border-radius:8px; font-weight:600; min-height:2.55rem; }}
    div[data-testid="stDownloadButton"] button {{ border-radius:8px; font-weight:600; }}

    /* Verified against the installed Streamlit 1.68.0 frontend bundle. */
    [data-testid="stExpandSidebarButton"],
    [data-testid="stSidebarCollapseButton"] {{
      width: 44px !important; height: 44px !important;
      min-width: 44px !important; min-height: 44px !important;
      display: inline-flex !important; align-items: center !important;
      justify-content: center !important; border-radius: 8px !important;
      background: var(--sidebar-control-bg) !important;
      border: 2px solid var(--sidebar-control-border) !important;
      color: var(--palette-sidebar-control-icon) !important;
      box-shadow: 0 2px 8px var(--shadow-control) !important;
      z-index: 1001;
    }}
    [data-testid="stExpandSidebarButton"] svg,
    [data-testid="stSidebarCollapseButton"] svg {{
      width: 28px !important; height: 28px !important;
      color: var(--palette-sidebar-control-icon) !important;
      stroke: currentColor !important; fill: currentColor !important;
    }}
    [data-testid="stExpandSidebarButton"] svg *,
    [data-testid="stSidebarCollapseButton"] svg * {{
      stroke: currentColor !important; fill: currentColor !important;
    }}
    [data-testid="stSidebarCollapseButton"]:hover,
    [data-testid="stExpandSidebarButton"]:hover {{
      background: var(--palette-sidebar-control-hover) !important;
      border-color: var(--sidebar-control-hover-border) !important;
    }}

    /* Control actions are scoped to their keyed container. */
    .st-key-control-actions [data-testid="stColumn"]:nth-child(1) button[data-testid="stBaseButton-secondary"] {{
      background: var(--control-start-bg) !important;
      color: var(--control-start-text) !important;
      border: 1px solid var(--control-start-border) !important;
    }}
    .st-key-control-actions [data-testid="stColumn"]:nth-child(2) button[data-testid="stBaseButton-secondary"] {{
      background: var(--control-stop-bg) !important;
      color: var(--control-stop-text) !important;
      border: 1px solid var(--control-stop-border) !important;
    }}
    .st-key-control-actions [data-testid="stColumn"]:nth-child(3) button[data-testid="stBaseButton-secondary"] {{
      background: var(--control-clean-bg) !important;
      color: var(--control-clean-text) !important;
      border: 1px solid var(--control-clean-border) !important;
    }}
    .st-key-control-actions button[data-testid^="stBaseButton-"] p {{
      background: transparent !important; color: inherit !important;
      border: 0 !important;
    }}
    button[data-testid^="stBaseButton-"]:disabled {{
      background: var(--disabled-bg) !important;
      color: var(--disabled-text) !important;
      border: 1px solid var(--disabled-bg) !important;
      opacity: 1 !important;
      cursor: not-allowed;
    }}
    button[data-testid^="stBaseButton-"]:disabled p {{
      background: transparent !important; color: inherit !important;
      border: 0 !important;
    }}
    input[type="radio"] {{ accent-color:var(--radio-accent) !important; }}
    [data-testid="stMain"] [data-testid="stRadioOption"] {{
      background: transparent !important; color: var(--text-main) !important;
    }}
    [data-testid="stMain"] [data-testid="stRadioOption"] [data-testid="stMarkdownContainer"] {{
      background: transparent !important; color: var(--text-main) !important;
    }}
    [data-testid="stMain"] [data-testid="stRadioOption"] [data-testid="stMarkdownContainer"] p {{
      background: transparent !important; color: var(--text-main) !important;
    }}
    [data-testid="stSidebar"] [role="radiogroup"] label:focus-within {{
      outline: 2px solid var(--sidebar-active-border); outline-offset: 2px;
    }}
    .loop-status {{
      display:inline-flex; align-items:center; border-radius:999px;
      padding:.38rem .68rem; font-size:.78rem; font-weight:750;
      border:1px solid var(--palette-transparent);
    }}
    .loop-running {{ color:var(--loop-running-text); background:var(--loop-running-bg); border-color:var(--loop-running-border); }}
    .loop-stopped {{ color:var(--loop-stopped-text); background:var(--loop-stopped-bg); border-color:var(--loop-stopped-border); }}
    .loop-stale {{ color:var(--loop-stale-text); background:var(--loop-stale-bg); border-color:var(--loop-stale-border); }}
    .st-key-live-stale-cards [data-testid="stMetric"] {{
      background: var(--disabled-bg) !important;
      border-color: var(--disabled-border) !important;
    }}
    .st-key-live-stale-cards [data-testid="stMetricValue"],
    .st-key-live-stale-cards [data-testid="stMetricLabel"] {{
      color: var(--disabled-text) !important;
    }}
    .st-key-live-empty-decision [data-testid="stMarkdownContainer"] p {{
      color: var(--text-main) !important;
    }}
    @media (max-width: 900px) {{
      .block-container {{ padding:1rem 1rem 2rem; }}
      .top-header {{ flex-direction:column; }}
      .header-meta {{ justify-content:flex-start; }}
    }}
    </style>
    """
