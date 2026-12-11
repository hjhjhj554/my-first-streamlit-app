
from pathlib import Path

import pandas as pd
import streamlit as st
import yfinance as yf

st.set_page_config(
    page_title="Finance Dashboard",
    page_icon="💰",
    layout="wide"
)

DATA = Path("data")
DATA.mkdir(exist_ok=True)


SCHEMA = {
    # amount: positive = income, negative = expense
    "transactions": ["date", "description", "category", "amount"],
    # cost_basis and price are per share; update price by hand for now
    "holdings": ["ticker", "shares", "cost_basis", "price"],
    # quarter format sorts correctly: 2025Q1, 2025Q2, ...
    "earnings": ["ticker", "quarter", "revenue", "net_income", "eps_actual", "eps_estimate"],
}


def load(name: str) -> pd.DataFrame:
    p = DATA / f"{name}.csv"
    df = pd.read_csv(p) if p.exists() else pd.DataFrame(columns=SCHEMA[name])
    return df.reindex(columns=SCHEMA[name])


def num(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def editor(name: str, key: str) -> pd.DataFrame:
    """Editable table with a save button; returns the saved data."""
    df = st.data_editor(load(name), num_rows="dynamic", use_container_width=True, key=key)
    if st.button("Save", key=f"save_{key}"):
        df.to_csv(DATA / f"{name}.csv", index=False)
        st.success("Saved.")
    return df


# ---------- analysis ----------
def budget_summary(tx: pd.DataFrame):
    tx = num(tx, ["amount"])
    tx["date"] = pd.to_datetime(tx["date"], errors="coerce")
    tx = tx.dropna(subset=["date", "amount"])
    if tx.empty:
        return None
    month = tx[tx.date.dt.to_period("M") == tx.date.dt.to_period("M").max()]
    income = month[month.amount > 0].amount.sum()
    spend = -month[month.amount < 0].amount.sum()
    by_cat = (-month[month.amount < 0].groupby("category").amount.sum()).sort_values(ascending=False)
    return income, spend, by_cat, month.date.dt.strftime("%B %Y").iloc[0]


def portfolio_summary(h: pd.DataFrame):
    h = num(h, ["shares", "cost_basis", "price"]).dropna(subset=["ticker", "shares", "price"])
    if h.empty:
        return None
    h["value"] = h.shares * h.price
    h["gain"] = h.value - h.shares * h.cost_basis
    h["weight"] = h.value / h.value.sum()
    return h


def earnings_insights(earn: pd.DataFrame, weights: dict) -> list[tuple[str, str]]:
    out = []
    earn = num(earn, ["revenue", "net_income", "eps_actual", "eps_estimate"])
    for t, g in earn.dropna(subset=["ticker", "quarter"]).groupby("ticker"):
        g = g.sort_values("quarter").reset_index(drop=True)
        last, w = g.iloc[-1], weights.get(t)
        held = f" ({w:.0%} of your portfolio)" if w else ""
        if pd.notna(last.eps_estimate) and last.eps_estimate != 0 and pd.notna(last.eps_actual):
            s = (last.eps_actual - last.eps_estimate) / abs(last.eps_estimate)
            if s <= -0.05:
                out.append(("warning", f"{t}{held}: {last.quarter} EPS missed estimates by {abs(s):.0%}."))
            elif s >= 0.05:
                out.append(("success", f"{t}{held}: {last.quarter} EPS beat estimates by {s:.0%}."))
        if len(g) >= 5 and g.iloc[-5].revenue:
            yoy = last.revenue / g.iloc[-5].revenue - 1
            lvl = "success" if yoy > 0.05 else "warning" if yoy < 0 else "info"
            out.append((lvl, f"{t}{held}: revenue {yoy:+.1%} year over year in {last.quarter}."))
        margin = (g.net_income / g.revenue).tail(3).dropna()
        if len(margin) == 3 and margin.diff().dropna().lt(0).all():
            out.append(("warning", f"{t}{held}: net margin has fallen three quarters in a row "
                                   f"({margin.iloc[0]:.1%} to {margin.iloc[-1]:.1%})."))
    return out


def portfolio_insights(h, spend_info) -> list[tuple[str, str]]:
    out = []
    if h is not None:
        top = h.sort_values("weight", ascending=False).iloc[0]
        if top.weight > 0.30:
            out.append(("warning", f"{top.ticker} is {top.weight:.0%} of your portfolio. "
                                   "Heavy concentration means one bad quarter moves your whole picture."))
    if spend_info:
        income, spend, _, _ = spend_info
        if income > 0:
            rate = (income - spend) / income
            lvl = "success" if rate >= 0.20 else "warning" if rate < 0.10 else "info"
            out.append((lvl, f"Savings rate last month: {rate:.0%} (a common benchmark is 15-20%)."))
    return out


def stock_research_candidates(earn, holdings):
    """Find companies with positive earnings indicators.
    This creates a research watchlist, not buy recommendations.
    """
    earn = num(
        earn,
        ["revenue", "net_income", "eps_actual", "eps_estimate"]
    )

    candidates = []

    for ticker, group in earn.dropna(
        subset=["ticker", "quarter"]
    ).groupby("ticker"):

        group = group.sort_values("quarter").reset_index(drop=True)
        latest = group.iloc[-1]

        score = 0
        signals = []

        # 1. EPS performance
        eps_surprise = None

        if pd.notna(latest.eps_actual) and pd.notna(latest.eps_estimate):
            if latest.eps_estimate != 0:
                eps_surprise = (
                    latest.eps_actual - latest.eps_estimate
                ) / abs(latest.eps_estimate)

                if eps_surprise >= 0.05:
                    score += 1
                    signals.append("Beat EPS estimates")

        # 2. Revenue growth year over year
        revenue_growth = None

        if len(group) >= 5:
            old_revenue = group.iloc[-5].revenue

            if pd.notna(old_revenue) and old_revenue > 0:
                revenue_growth = (
                    latest.revenue / old_revenue
                ) - 1

                if revenue_growth > 0.05:
                    score += 1
                    signals.append("Revenue growing")

        # 3. Positive net income
        if pd.notna(latest.net_income):
            if latest.net_income > 0:
                score += 1
                signals.append("Profitable")

        # Only display companies with at least 2 positive indicators
        if score >= 2:
            candidates.append({
                "Ticker": ticker,
                "Latest Quarter": latest.quarter,
                "Research Score": f"{score}/3",
                "EPS Surprise": (
                    f"{eps_surprise:+.1%}"
                    if eps_surprise is not None else "N/A"
                ),
                "Revenue Growth": (
                    f"{revenue_growth:+.1%}"
                    if revenue_growth is not None else "N/A"
                ),
                "Signals": ", ".join(signals)
            })

    return pd.DataFrame(candidates).sort_values(
        "Research Score",
        ascending=False
    ) if candidates else pd.DataFrame()
def portfolio_insights(h, spend_info):
    # Your existing portfolio insights code
    ...


# Your stock_research_candidates function
# (if you added it earlier)


# PASTE THE THIRD FUNCTION HERE
@st.cache_data(ttl=900)
def fetch_market_data(ticker_text):
    # Entire automatic stock-data function goes here
    ...


# ---------- UI ----------
st.title("Finance Dashboard")
# ---------- UI ----------
st.title("Finance Dashboard")
tab_over, tab_budget, tab_port, tab_earn = st.tabs(["Overview", "Budget", "Portfolio", "Earnings"])

with tab_budget:
    st.caption("Income positive, expenses negative. Dates as YYYY-MM-DD.")
    up = st.file_uploader("Import transactions CSV (date, description, category, amount)", type="csv")
    if up:
        pd.read_csv(up).reindex(columns=SCHEMA["transactions"]).to_csv(DATA / "transactions.csv", index=False)
        st.rerun()
    tx = editor("transactions", "tx")

with tab_port:
    st.caption("Cost basis and price are per share. Update prices by hand until an API is added.")
    hold = editor("holdings", "hold")

with tab_earn:
    st.caption("One row per ticker per quarter, e.g. 2025Q3. Pull figures from the company's earnings release.")
    earn = editor("earnings", "earn")

with tab_over:
    bs, ps = budget_summary(tx), portfolio_summary(hold)
    c1, c2, c3, c4 = st.columns(4)
    if bs:
        c1.metric(f"Income ({bs[3]})", f"${bs[0]:,.0f}")
        c2.metric("Spending", f"${bs[1]:,.0f}")
    if ps is not None:
        c3.metric("Portfolio value", f"${ps.value.sum():,.0f}")
        c4.metric("Unrealized gain", f"${ps.gain.sum():,.0f}")
    left, right = st.columns(2)
    if bs and not bs[2].empty:
        left.subheader("Spending by category")
        left.bar_chart(bs[2])
    if ps is not None:
        right.subheader("Allocation")
        right.bar_chart(ps.set_index("ticker").weight)

   
    st.subheader("Insights")

    weights = dict(zip(ps.ticker, ps.weight)) if ps is not None else {}

    portfolio_results = portfolio_insights(ps, bs)
    earnings_results = earnings_insights(earn, weights)

    items = list(portfolio_results) + list(earnings_results)

    if not items:
        st.info("Add transactions, holdings, and quarterly earnings to generate insights.")

    for level, msg in items:
        getattr(st, level)(msg)

    st.caption(
        "These are rule-based observations from your own data, "
        "not personalized financial advice."
    )


st.write("Portfolio results:", portfolio_results)
st.write("Earnings results:", earnings_results)

items = list(portfolio_results) + list(earnings_results)
    if not items:
        st.info("Add transactions, holdings, and quarterly earnings to generate insights.")
    for level, msg in items:
        getattr(st, level)(msg)
    st.caption("These are rule-based observations from your own data, not personalized financial advice.")
    return out
def portfolio_insights(h, spend_info):
    out = []

    if h is not None:
        top = h.sort_values("weight", ascending=False).iloc[0]
        if top.weight > 0.30:
            out.append(("warning", "High portfolio concentration"))

    if spend_info:
        income, spend, _, _ = spend_info
        if income > 0:
            rate = (income - spend) / income
            out.append(("info", f"Savings rate: {rate:.0%}"))

    return out

with tab_over:
    # Existing insights code

    st.caption("These are rule-based observations from your own data, not personalized financial advice.")

    # PASTE SECOND CODE HERE
