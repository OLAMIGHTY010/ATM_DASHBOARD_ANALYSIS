"""
ATM Transactions Dashboard  —  localhost
════════════════════════════════════════
Run:
    pip install dash pandas plotly
    python atm_dashboard.py

Then open:  http://127.0.0.1:8050
════════════════════════════════════════
Place this file in the same folder as:
    atm_transactions_clean.csv
        OR
    ATM_Transactions_2015.csv
    ATM_Transactions_2016.csv
    ATM_Transactions_2017.csv
"""

# ─────────────────────────────────────────────────────────────
import os, warnings
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from dash import Dash, dcc, html, Input, Output, callback
warnings.filterwarnings("ignore")

# ═════════════════════════════════════════════════════════════
# DATA LOADING & CLEANING
# ═════════════════════════════════════════════════════════════
def load_data():
    clean_path = "atm_transactions_clean.csv"
    if os.path.exists(clean_path):
        df = pd.read_csv(clean_path, parse_dates=["transaction_date"])
    else:
        frames = []
        for yr in [2015, 2016, 2017]:
            p = f"ATM_Transactions_{yr}.csv"
            if os.path.exists(p):
                frames.append(pd.read_csv(p))
        if not frames:
            raise FileNotFoundError(
                "No data found. Place atm_transactions_clean.csv (or the 3 raw CSVs) "
                "in the same folder as this script."
            )
        df = pd.concat(frames, ignore_index=True)
        df.columns = df.columns.str.strip()
        df["transaction_date"] = pd.to_datetime(df["Transaction Date"])
        df.rename(columns={
            "ATM Name": "atm_name",
            "No Of Withdrawals": "total_withdrawals",
            "No Of XYZ Card Withdrawals": "xyz_withdrawals",
            "No Of Other Card Withdrawals": "other_withdrawals",
            "Total amount Withdrawn": "total_amount",
            "Amount withdrawn XYZ Card": "xyz_amount",
            "Amount withdrawn Other Card": "other_amount",
            "Weekday": "weekday",
            "Festival Religion": "festival_type",
            "Working Day": "day_type",
            "Holiday Sequence": "holiday_sequence",
        }, inplace=True)
        df["year"]  = df["transaction_date"].dt.year
        df["month"] = df["transaction_date"].dt.month
        df["month_name"] = df["transaction_date"].dt.strftime("%b")
        df["avg_withdrawal_amt"] = (df["total_amount"] / df["total_withdrawals"]).round(2)
        df["xyz_share_pct"]  = (df["xyz_withdrawals"]   / df["total_withdrawals"] * 100).round(2)
        df["other_share_pct"]= (df["other_withdrawals"] / df["total_withdrawals"] * 100).round(2)
        df["is_low_activity"]= df["total_withdrawals"] < 5
        df["day_type_label"] = df["day_type"].map({"W":"Working Day","H":"Holiday"})
        df["festival_label"] = df["festival_type"].map({
            "C":"Christian","M":"Muslim","H":"Hindu",
            "N":"No Festival","NH":"National Holiday"
        })

    return df

DF = load_data()

# ═════════════════════════════════════════════════════════════
# DESIGN TOKENS
# ═════════════════════════════════════════════════════════════
BG       = "#0D1117"
SURFACE  = "#161B22"
BORDER   = "#21262D"
TEXT     = "#E6EDF3"
MUTED    = "#8B949E"
ACCENT   = "#58A6FF"

ATM_PALETTE = {
    "Christ College ATM": "#58A6FF",
    "KK Nagar ATM":       "#3FB950",
    "Big Street ATM":     "#F78166",
    "Mount Road ATM":     "#D2A8FF",
    "Airport ATM":        "#FFA657",
}
ALL_ATMS  = sorted(DF["atm_name"].unique())
ALL_YEARS = sorted(DF["year"].unique())

CHART_LAYOUT = dict(
    paper_bgcolor = "rgba(0,0,0,0)",
    plot_bgcolor  = "rgba(0,0,0,0)",
    font          = dict(family="'IBM Plex Mono', monospace", color=TEXT, size=12),
    margin        = dict(l=16, r=16, t=36, b=16),
    legend        = dict(bgcolor="rgba(0,0,0,0)", borderwidth=0),
    xaxis         = dict(showgrid=False, zeroline=False,
                         tickcolor=MUTED, linecolor=BORDER),
    yaxis         = dict(showgrid=True, gridcolor=BORDER, zeroline=False,
                         tickcolor=MUTED, linecolor=BORDER),
    hoverlabel    = dict(bgcolor=SURFACE, bordercolor=BORDER,
                         font=dict(family="'IBM Plex Mono', monospace",
                                   color=TEXT, size=12)),
)

def apply_layout(fig, title="", extra=None):
    upd = {**CHART_LAYOUT, "title": dict(text=title, font=dict(size=14, color=TEXT),
                                          x=0.02, xanchor="left")}
    if extra:
        upd.update(extra)
    fig.update_layout(**upd)
    return fig


# ═════════════════════════════════════════════════════════════
# HELPERS
# ═════════════════════════════════════════════════════════════
def fmt_inr(n):
    if n >= 1e7:   return f"₹{n/1e7:.2f} Cr"
    if n >= 1e5:   return f"₹{n/1e5:.1f} L"
    if n >= 1e3:   return f"₹{n/1e3:.0f}K"
    return f"₹{n:.0f}"

def filter_df(years, atms):
    mask = DF["year"].isin(years) & DF["atm_name"].isin(atms) & ~DF["is_low_activity"]
    return DF[mask].copy()

MONTH_ORDER   = ["Jan","Feb","Mar","Apr","May","Jun",
                 "Jul","Aug","Sep","Oct","Nov","Dec"]
WEEKDAY_ORDER = ["Monday","Tuesday","Wednesday","Thursday",
                 "Friday","Saturday","Sunday"]


# ═════════════════════════════════════════════════════════════
# APP LAYOUT
# ═════════════════════════════════════════════════════════════
app = Dash(__name__, title="ATM Analytics")

# ── Reusable card wrapper ──────────────────────────────────
def card(children, style=None):
    base = {
        "backgroundColor": SURFACE,
        "border":          f"1px solid {BORDER}",
        "borderRadius":    "8px",
        "padding":         "20px",
    }
    if style:
        base.update(style)
    return html.Div(children, style=base)

# ── KPI tile ──────────────────────────────────────────────
def kpi(label, id_val):
    return card([
        html.P(label, style={"color": MUTED, "fontSize": "11px",
                              "letterSpacing": "1.5px", "textTransform": "uppercase",
                              "margin": "0 0 8px"}),
        html.H3(id=id_val, style={"color": TEXT, "margin": 0,
                                   "fontFamily": "'IBM Plex Mono', monospace",
                                   "fontSize": "22px"}),
    ], style={"flex": "1", "minWidth": "160px"})

# ── Filter row ────────────────────────────────────────────
filters = card([
    html.Div([
        html.Label("YEAR", style={"color": MUTED, "fontSize": "10px",
                                   "letterSpacing": "1.5px", "display": "block",
                                   "marginBottom": "6px"}),
        dcc.Checklist(
            id="filter-year",
            options=[{"label": str(y), "value": y} for y in ALL_YEARS],
            value=list(ALL_YEARS),
            inline=True,
            inputStyle={"marginRight": "4px"},
            labelStyle={"color": TEXT, "marginRight": "16px",
                        "fontFamily": "'IBM Plex Mono', monospace",
                        "fontSize": "13px"},
        ),
    ], style={"marginRight": "40px"}),
    html.Div([
        html.Label("ATM", style={"color": MUTED, "fontSize": "10px",
                                  "letterSpacing": "1.5px", "display": "block",
                                  "marginBottom": "6px"}),
        dcc.Checklist(
            id="filter-atm",
            options=[{"label": a, "value": a} for a in ALL_ATMS],
            value=list(ALL_ATMS),
            inline=True,
            inputStyle={"marginRight": "4px"},
            labelStyle={"color": TEXT, "marginRight": "16px",
                        "fontFamily": "'IBM Plex Mono', monospace",
                        "fontSize": "13px"},
        ),
    ]),
], style={"display": "flex", "flexWrap": "wrap", "gap": "12px",
          "marginBottom": "20px"})

app.layout = html.Div(style={
    "backgroundColor": BG, "minHeight": "100vh",
    "fontFamily": "'IBM Plex Mono', monospace", "color": TEXT,
    "padding": "28px 32px",
}, children=[

    # ── Header ──────────────────────────────────────────
    html.Div([
        html.Div([
            html.Div("◈", style={"color": ACCENT, "fontSize": "28px",
                                  "marginRight": "14px", "lineHeight": "1"}),
            html.Div([
                html.H1("ATM Transaction Analytics",
                        style={"margin": 0, "fontSize": "22px",
                               "fontWeight": "600", "color": TEXT}),
                html.P("2015 – 2017  ·  5 Branch Network",
                       style={"margin": "2px 0 0", "color": MUTED, "fontSize": "12px"}),
            ]),
        ], style={"display": "flex", "alignItems": "center"}),
        html.Div("live · filtered", style={"color": ACCENT, "fontSize": "11px",
                                            "letterSpacing": "2px",
                                            "border": f"1px solid {ACCENT}",
                                            "padding": "4px 10px",
                                            "borderRadius": "4px"}),
    ], style={"display": "flex", "justifyContent": "space-between",
              "alignItems": "center", "marginBottom": "28px"}),

    # ── Filters ─────────────────────────────────────────
    filters,

    # ── KPI Row ─────────────────────────────────────────
    html.Div([
        kpi("Total Withdrawals",    "kpi-txns"),
        kpi("Total Amount",         "kpi-amount"),
        kpi("Avg Daily / ATM",      "kpi-daily"),
        kpi("Avg Ticket Size",      "kpi-ticket"),
        kpi("XYZ Card Share",       "kpi-xyz"),
        kpi("Holiday Impact",       "kpi-holiday"),
    ], id="kpi-row",
       style={"display": "flex", "gap": "12px", "flexWrap": "wrap",
              "marginBottom": "20px"}),

    # ── Row 1: Trend + ATM bar ───────────────────────────
    html.Div([
        card(dcc.Graph(id="chart-trend",  config={"displayModeBar": False}),
             style={"flex": "2", "minWidth": "360px"}),
        card(dcc.Graph(id="chart-atm",    config={"displayModeBar": False}),
             style={"flex": "1", "minWidth": "280px"}),
    ], style={"display": "flex", "gap": "16px", "marginBottom": "16px"}),

    # ── Row 2: Weekday + Card mix ────────────────────────
    html.Div([
        card(dcc.Graph(id="chart-weekday", config={"displayModeBar": False}),
             style={"flex": "1", "minWidth": "280px"}),
        card(dcc.Graph(id="chart-card",    config={"displayModeBar": False}),
             style={"flex": "1", "minWidth": "280px"}),
        card(dcc.Graph(id="chart-holiday", config={"displayModeBar": False}),
             style={"flex": "1", "minWidth": "280px"}),
    ], style={"display": "flex", "gap": "16px", "marginBottom": "16px"}),

    # ── Row 3: Monthly seasonality + Scatter ─────────────
    html.Div([
        card(dcc.Graph(id="chart-monthly",  config={"displayModeBar": False}),
             style={"flex": "2", "minWidth": "360px"}),
        card(dcc.Graph(id="chart-festival", config={"displayModeBar": False}),
             style={"flex": "1", "minWidth": "280px"}),
    ], style={"display": "flex", "gap": "16px", "marginBottom": "16px"}),

    # ── Row 4: Distribution ──────────────────────────────
    html.Div([
        card(dcc.Graph(id="chart-dist", config={"displayModeBar": False}),
             style={"flex": "1"}),
    ], style={"marginBottom": "16px"}),

    # ── Footer ──────────────────────────────────────────
    html.P("ATM Analytics Dashboard  ·  Jan 2015 – Sep 2017",
           style={"color": MUTED, "fontSize": "10px", "textAlign": "center",
                  "letterSpacing": "1px", "marginTop": "8px"}),
])


# ═════════════════════════════════════════════════════════════
# CALLBACKS
# ═════════════════════════════════════════════════════════════
@app.callback(
    Output("kpi-txns",    "children"),
    Output("kpi-amount",  "children"),
    Output("kpi-daily",   "children"),
    Output("kpi-ticket",  "children"),
    Output("kpi-xyz",     "children"),
    Output("kpi-holiday", "children"),
    Output("chart-trend",    "figure"),
    Output("chart-atm",      "figure"),
    Output("chart-weekday",  "figure"),
    Output("chart-card",     "figure"),
    Output("chart-holiday",  "figure"),
    Output("chart-monthly",  "figure"),
    Output("chart-festival", "figure"),
    Output("chart-dist",     "figure"),
    Input("filter-year", "value"),
    Input("filter-atm",  "value"),
)
def update_all(years, atms):
    if not years or not atms:
        empty = go.Figure()
        apply_layout(empty)
        blanks = [empty] * 8
        return ["—"] * 6 + blanks

    dfc = filter_df(years, atms)

    # ── KPIs ────────────────────────────────────────────
    total_txns   = dfc["total_withdrawals"].sum()
    total_amt    = dfc["total_amount"].sum()
    avg_daily    = dfc["total_withdrawals"].mean()
    avg_ticket   = dfc["avg_withdrawal_amt"].mean() if "avg_withdrawal_amt" in dfc.columns else (
                   dfc["total_amount"] / dfc["total_withdrawals"]).mean()
    xyz_share    = dfc["xyz_withdrawals"].sum() / dfc["total_withdrawals"].sum() * 100
    h_avg        = dfc[dfc["day_type"]=="H"]["total_amount"].mean()
    w_avg        = dfc[dfc["day_type"]=="W"]["total_amount"].mean()
    hol_delta    = (h_avg - w_avg) / w_avg * 100 if w_avg else 0
    sign         = "+" if hol_delta >= 0 else ""

    kpi_vals = [
        f"{total_txns:,.0f}",
        fmt_inr(total_amt),
        f"{avg_daily:.0f} txns",
        fmt_inr(avg_ticket),
        f"{xyz_share:.1f}%",
        f"{sign}{hol_delta:.1f}% vs work",
    ]

    # ── Chart 1: Monthly trend lines ────────────────────
    monthly_yr = dfc.groupby(["year","month"])["total_amount"].sum().reset_index()
    fig_trend  = go.Figure()
    yr_clrs    = {2015: ACCENT, 2016: "#3FB950", 2017: "#F78166"}
    for yr, grp in monthly_yr.groupby("year"):
        fig_trend.add_trace(go.Scatter(
            x=grp["month"], y=grp["total_amount"] / 1e6,
            mode="lines+markers", name=str(yr),
            line=dict(color=yr_clrs.get(yr, ACCENT), width=2.5),
            marker=dict(size=6),
            hovertemplate="<b>%{y:.2f}M</b><extra>%{fullData.name}</extra>",
        ))
    apply_layout(fig_trend, "Monthly Amount Withdrawn", extra=dict(
        xaxis=dict(tickvals=list(range(1,13)),
                   ticktext=["Jan","Feb","Mar","Apr","May","Jun",
                              "Jul","Aug","Sep","Oct","Nov","Dec"],
                   showgrid=False, zeroline=False),
        yaxis=dict(tickprefix="₹", ticksuffix="M",
                   showgrid=True, gridcolor=BORDER, zeroline=False),
    ))
    # Demonetisation marker
    if 2016 in years:
        fig_trend.add_vline(x=11, line_dash="dot",
                            line_color="#8B949E", line_width=1.2)
        fig_trend.add_annotation(x=11.15, yref="paper", y=0.96,
                                  text="Demonetisation", showarrow=False,
                                  font=dict(color=MUTED, size=10))

    # ── Chart 2: ATM total amount bar ───────────────────
    atm_tot = (dfc.groupby("atm_name")["total_amount"]
                  .sum().sort_values(ascending=True).reset_index())
    fig_atm = go.Figure(go.Bar(
        x=atm_tot["total_amount"] / 1e6,
        y=atm_tot["atm_name"],
        orientation="h",
        marker_color=[ATM_PALETTE.get(a, ACCENT) for a in atm_tot["atm_name"]],
        hovertemplate="<b>%{x:.1f}M</b><extra>%{y}</extra>",
        text=[f"₹{v/1e6:.1f}M" for v in atm_tot["total_amount"]],
        textposition="outside",
        textfont=dict(color=TEXT, size=10),
    ))
    apply_layout(fig_atm, "Total Amount by ATM", extra=dict(
        xaxis=dict(tickprefix="₹", ticksuffix="M", showgrid=True,
                   gridcolor=BORDER, zeroline=False),
        bargap=0.3,
    ))

    # ── Chart 3: Weekday avg txns ────────────────────────
    wd_avg = (dfc.groupby("weekday")["total_withdrawals"]
                 .mean().reindex(WEEKDAY_ORDER).fillna(0))
    wknd   = ["Saturday","Sunday"]
    clrs   = ["#F78166" if d in wknd else ACCENT for d in WEEKDAY_ORDER]
    fig_wd = go.Figure(go.Bar(
        x=["Mo","Tu","We","Th","Fr","Sa","Su"],
        y=wd_avg.values,
        marker_color=clrs,
        hovertemplate="<b>%{y:.0f}</b> avg txns<extra>%{x}</extra>",
    ))
    apply_layout(fig_wd, "Avg Txns by Day of Week", extra=dict(
        yaxis=dict(showgrid=True, gridcolor=BORDER, zeroline=False),
    ))

    # ── Chart 4: Card mix donut ──────────────────────────
    xyz_t  = dfc["xyz_withdrawals"].sum()
    oth_t  = dfc["other_withdrawals"].sum()
    fig_cd = go.Figure(go.Pie(
        labels=["XYZ Card","Other Card"],
        values=[xyz_t, oth_t],
        hole=0.62,
        marker_colors=[ACCENT, "#F78166"],
        textinfo="label+percent",
        textfont=dict(color=TEXT, size=11),
        hovertemplate="<b>%{label}</b><br>%{value:,.0f} txns (%{percent})<extra></extra>",
    ))
    apply_layout(fig_cd, "Card Mix — All Transactions", extra=dict(
        annotations=[dict(text=f"{xyz_t/(xyz_t+oth_t)*100:.0f}%<br>XYZ",
                          x=0.5, y=0.5, font=dict(size=16, color=ACCENT),
                          showarrow=False)],
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.1,
                    bgcolor="rgba(0,0,0,0)"),
    ))

    # ── Chart 5: Holiday vs Work per ATM ────────────────
    hol_g = (dfc.groupby(["atm_name","day_type"])["total_amount"]
                .mean().unstack("day_type").fillna(0) / 1e3)
    fig_hol = go.Figure()
    for dtype, clr, lbl in [("H","#F78166","Holiday"),
                              ("W", ACCENT,  "Working Day")]:
        if dtype in hol_g.columns:
            fig_hol.add_trace(go.Bar(
                name=lbl, x=[a.replace(" ATM","") for a in hol_g.index],
                y=hol_g[dtype].values,
                marker_color=clr,
                hovertemplate=f"<b>%{{y:.0f}}K</b><extra>{lbl}</extra>",
            ))
    apply_layout(fig_hol, "Holiday vs Working Day (₹K avg)", extra=dict(
        barmode="group", bargap=0.25,
        yaxis=dict(ticksuffix="K", showgrid=True, gridcolor=BORDER, zeroline=False),
    ))

    # ── Chart 6: Monthly seasonality radar ──────────────
    mon_avg = (dfc.groupby("month_name")["total_amount"]
                  .mean().reindex(MONTH_ORDER).fillna(0))
    fig_mon = go.Figure(go.Scatterpolar(
        r=np.append(mon_avg.values, mon_avg.values[0]),
        theta=MONTH_ORDER + [MONTH_ORDER[0]],
        fill="toself",
        fillcolor=f"rgba(88,166,255,0.15)",
        line=dict(color=ACCENT, width=2),
        hovertemplate="<b>%{theta}</b><br>₹%{r:,.0f}<extra></extra>",
    ))
    apply_layout(fig_mon, "Monthly Seasonality (Avg Amount)", extra=dict(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(showticklabels=False, gridcolor=BORDER,
                            linecolor=BORDER),
            angularaxis=dict(gridcolor=BORDER, linecolor=BORDER,
                             tickfont=dict(color=TEXT, size=11)),
        ),
    ))

    # ── Chart 7: Festival impact ─────────────────────────
    fest = (dfc.groupby("festival_label")["total_amount"]
               .mean().sort_values(ascending=True).reset_index())
    fig_fest = go.Figure(go.Bar(
        x=fest["total_amount"] / 1e3,
        y=fest["festival_label"],
        orientation="h",
        marker_color=[ACCENT, "#3FB950", "#F78166", "#D2A8FF", "#FFA657"][:len(fest)],
        hovertemplate="<b>₹%{x:.0f}K</b> avg<extra>%{y}</extra>",
        text=[f"₹{v/1e3:.0f}K" for v in fest["total_amount"]],
        textposition="outside",
        textfont=dict(color=TEXT, size=10),
    ))
    apply_layout(fig_fest, "Avg Withdrawal by Festival Type", extra=dict(
        xaxis=dict(ticksuffix="K", showgrid=True, gridcolor=BORDER, zeroline=False),
        bargap=0.35,
    ))

    # ── Chart 8: Distribution violin ────────────────────
    fig_dist = go.Figure()
    for atm in sorted(dfc["atm_name"].unique()):
        sub = dfc[dfc["atm_name"] == atm]["total_withdrawals"]
        fig_dist.add_trace(go.Violin(
            x=[atm.replace(" ATM","")] * len(sub), y=sub,
            name=atm,
            fillcolor=f"rgba({','.join(str(int(ATM_PALETTE.get(atm,'#58A6FF').lstrip('#')[i:i+2],16)) for i in (0,2,4))},0.25)",
            line_color=ATM_PALETTE.get(atm, ACCENT),
            box_visible=True, meanline_visible=True,
            hovertemplate="<b>%{y}</b> txns<extra>%{x}</extra>",
        ))
    apply_layout(fig_dist, "Daily Withdrawal Volume Distribution by ATM", extra=dict(
        violinmode="overlay", showlegend=False,
        yaxis=dict(title="Daily Transactions",
                   showgrid=True, gridcolor=BORDER, zeroline=False),
    ))

    return kpi_vals + [fig_trend, fig_atm, fig_wd, fig_cd,
                       fig_hol, fig_mon, fig_fest, fig_dist]


# ═════════════════════════════════════════════════════════════
# RUN
# ═════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n  ◈ ATM Analytics Dashboard")
    print("  ─────────────────────────────────")
    print("  Running at:  http://127.0.0.1:8050")
    print("  Press  Ctrl+C  to stop\n")
    app.run(debug=False, host="127.0.0.1", port=8050)