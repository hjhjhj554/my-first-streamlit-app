
from pathlib import Path
from datetime import date

import pandas as pd
import streamlit as st
import yfinance as yf


# ------------------------------------------------------------
# PAGE CONFIGURATION
# ------------------------------------------------------------
st.set_page_config(
    page_title="Personal Finance Dashboard",
    page_icon="💰",
    layout="wide",
)

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

SCHEMA = {
    "transactions": ["date", "description", "category", "amount"],
    "holdings": ["ticker", "shares", "cost_basis", "price"],
}

DEFAULT_TICKERS = "AAPL, MSFT, NVDA, AMZN, GOOGL"


# ------------------------------------------------------------
# FILE / TABLE HELPERS
# ------------------------------------------------------------
def load_table(name: str) -> pd.DataFrame:
    path = DATA_DIR / f"{name}.csv"
    if path.exists():
        try:
            frame = pd.read_csv(path)
        except (pd.errors.EmptyDataError, OSError):
            frame = pd.DataFrame(columns=SCHEMA[name])
    else:
        frame = pd.DataFrame(columns=SCHEMA[name])
    return frame.reindex(columns=SCHEMA[name])


def save_table(name: str, frame: pd.DataFrame) -> None:
    frame.reindex(columns=SCHEMA[name]).to_csv(
        DATA_DIR / f"{name}.csv", index=False
    )


def to_numbers(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    result = frame.copy()
    for column in columns:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    return result


def show_editor(name: str, key: str, help_text: str = "") -> pd.DataFrame:
    st.caption(help_text)
    original = load_table(name)
    edited = st.data_editor(
        original,
        num_rows="dynamic",
        use_container_width=True,
        key=f"editor_{key}",
    )
    if st.button(f"Save {name}", key=f"save_{key}"):
        save_table(name, edited)
        st.success(f"{name.capitalize()} saved.")
    return edited


def clean_tickers(ticker_text: str) -> list[str]:
    return list(
        dict.fromkeys(
            item.strip().upper()
            for item in ticker_text.split(",")
            if item.strip()
        )
    )


# ------------------------------------------------------------
# AUTOMATIC MARKET DATA
# ------------------------------------------------------------
@st.cache_data(ttl=900, show_spinner=False)
def fetch_stock_data(ticker_text: str) -> pd.DataFrame:
    """Fetch market and recent financial data from Yahoo Finance.

    Data availability varies by ticker. Yahoo Finance data may be delayed,
    incomplete, or unavailable. This function does not place trades.
    """
    symbols = clean_tickers(ticker_text)
    rows = []

    for symbol in symbols:
        try:
            stock = yf.Ticker(symbol)
            info = stock.get_info() or {}
            history = stock.history(period="5d", auto_adjust=False)

            if history.empty or history["Close"].dropna().empty:
                rows.append({
                    "Ticker": symbol,
                    "Company": info.get("shortName", symbol),
                    "Data status": "No recent price data returned",
                })
                continue

            closes = history["Close"].dropna()
            latest_price = float(closes.iloc[-1])
            previous_price = (
                float(closes.iloc[-2]) if len(closes) > 1 else None
            )
            change_pct = (
                ((latest_price / previous_price) - 1) * 100
                if previous_price not in (None, 0)
                else None
            )

            quarterly = stock.quarterly_income_stmt
            revenue = None
            net_income = None
            quarter_label = "Unavailable"
            revenue_yoy = None

            if quarterly is not None and not quarterly.empty:
                columns = sorted(quarterly.columns)
                latest_column = columns[-1]
                quarter_label = pd.Timestamp(latest_column).strftime("%Y-%m-%d")

                row_names = {str(index).strip().lower(): index for index in quarterly.index}

                revenue_row = row_names.get("total revenue")
                income_row = row_names.get("net income")

                if revenue_row is not None:
                    revenue_value = quarterly.loc[revenue_row, latest_column]
                    if pd.notna(revenue_value):
                        revenue = float(revenue_value)

                    # Compare with the same quarter approximately one year earlier.
                    if len(columns) >= 5:
                        prior_value = quarterly.loc[revenue_row, columns[-5]]
                        if pd.notna(prior_value) and float(prior_value) > 0:
                            revenue_yoy = (float(revenue_value) / float(prior_value) - 1) * 100

                if income_row is not None:
                    income_value = quarterly.loc[income_row, latest_column]
                    if pd.notna(income_value):
                        net_income = float(income_value)

            eps_actual = None
            eps_estimate = None
            try:
                earnings_history = stock.get_earnings_history()
                if earnings_history is not None and not earnings_history.empty:
                    latest_earnings = earnings_history.iloc[-1]
                    actual = latest_earnings.get("epsActual")
                    estimate = latest_earnings.get("epsEstimate")
                    if pd.notna(actual):
                        eps_actual = float(actual)
                    if pd.notna(estimate):
                        eps_estimate = float(estimate)
            except Exception:
                pass

            eps_surprise = None
            if (
                eps_actual is not None
                and eps_estimate not in (None, 0)
            ):
                eps_surprise = (
                    (eps_actual - eps_estimate) / abs(eps_estimate) * 100
                )

            rows.append({
                "Ticker": symbol,
                "Company": info.get("shortName", symbol),
                "Price": latest_price,
                "5-day change (%)": change_pct,
                "Market cap": info.get("marketCap"),
                "P/E": info.get("trailingPE"),
                "Sector": info.get("sector"),
                "Latest quarter": quarter_label,
                "Quarterly revenue": revenue,
                "Quarterly net income": net_income,
                "Revenue YoY (%)": revenue_yoy,
                "EPS actual": eps_actual,
                "EPS estimate": eps_estimate,
                "EPS surprise (%)": eps_surprise,
                "Data status": "OK",
            })

        except Exception as error:
            rows.append({
                "Ticker": symbol,
                "Company": symbol,
                "Data status": f"Could not retrieve data: {str(error)[:140]}",
            })

    return pd.DataFrame(rows)


def format_market_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a display-friendly copy without changing stored numeric data."""
    if frame.empty:
        return frame
    display = frame.copy()
    money_columns = ["Price"]
    percent_columns = [
        "5-day change (%)", "Revenue YoY (%)", "EPS surprise (%)"
    ]
    for column in money_columns:
        if column in display:
            display[column] = display[column].map(
                lambda value: f"${value:,.2f}" if pd.notna(value) else "N/A"
            )
    for column in percent_columns:
        if column in display:
            display[column] = display[column].map(
                lambda value: f"{value:+.2f}%" if pd.notna(value) else "N/A"
            )
    if "Market cap" in display:
        display["Market cap"] = display["Market cap"].map(
            lambda value: f"${value:,.0f}" if pd.notna(value) else "N/A"
        )
    if "P/E" in display:
        display["P/E"] = display["P/E"].map(
            lambda value: f"{value:.2f}" if pd.notna(value) else "N/A"
        )
    return display


# ------------------------------------------------------------
# BUDGET / PORTFOLIO ANALYSIS
# ------------------------------------------------------------
def budget_summary(transactions: pd.DataFrame):
    tx = to_numbers(transactions, ["amount"])
    tx["date"] = pd.to_datetime(tx["date"], errors="coerce")
    tx = tx.dropna(subset=["date", "amount"])

    if tx.empty:
        return None

    latest_month = tx["date"].dt.to_period("M").max()
    month = tx[tx["date"].dt.to_period("M") == latest_month]
    income = float(month.loc[month["amount"] > 0, "amount"].sum())
    spending = float(-month.loc[month["amount"] < 0, "amount"].sum())

    expenses = month[month["amount"] < 0].copy()
    by_category = (
        -expenses.groupby("category")["amount"].sum()
    ).sort_values(ascending=False)

    month_label = latest_month.strftime("%B %Y")
    return income, spending, by_category, month_label


def portfolio_summary(holdings: pd.DataFrame, market: pd.DataFrame):
    h = holdings.copy()
    h["ticker"] = h["ticker"].astype(str).str.strip().str.upper()
    h = to_numbers(h, ["shares", "cost_basis", "price"])
    h = h.dropna(subset=["ticker", "shares", "cost_basis"])
    h = h[h["ticker"] != ""]

    if h.empty:
        return None

    # Use fetched market price where available; otherwise keep entered price.
    current_prices = {}
    if not market.empty and {"Ticker", "Price"}.issubset(market.columns):
        current_prices = (
            market.dropna(subset=["Price"])
            .set_index("Ticker")["Price"]
            .to_dict()
        )

    h["market_price"] = h.apply(
        lambda row: current_prices.get(row["ticker"], row["price"]),
        axis=1,
    )
    h = h.dropna(subset=["market_price"])
    if h.empty:
        return None

    h["value"] = h["shares"] * h["market_price"]
    h["cost_value"] = h["shares"] * h["cost_basis"]
    h["gain"] = h["value"] - h["cost_value"]

    total_value = h["value"].sum()
    h["weight"] = h["value"] / total_value if total_value else 0
    return h


def portfolio_insights(portfolio: pd.DataFrame, budget):
    messages = []

    if portfolio is not None and not portfolio.empty:
        largest = portfolio.sort_values("weight", ascending=False).iloc[0]
        if largest["weight"] > 0.30:
            messages.append((
                "warning",
                f"{largest['ticker']} is {largest['weight']:.0%} of the "
                "tracked portfolio. This indicates concentration in one holding."
            ))

    if budget is not None:
        income, spending, _, _ = budget
        if income > 0:
            savings_rate = (income - spending) / income
            level = (
                "success" if savings_rate >= 0.20
                else "warning" if savings_rate < 0.10
                else "info"
            )
            messages.append((
                level,
                f"Estimated savings rate for the latest month: {savings_rate:.0%}."
            ))

    return messages


def market_research_candidates(market: pd.DataFrame) -> pd.DataFrame:
    """Create a research watchlist from available public financial indicators.

    This is an educational screen, not a personalized buy/sell recommendation.
    It only screens the tickers entered by the user.
    """
    if market.empty:
        return pd.DataFrame()

    candidates = []
    for _, row in market.iterrows():
        if row.get("Data status") != "OK":
            continue

        score = 0
        signals = []

        eps_surprise = row.get("EPS surprise (%)")
        if pd.notna(eps_surprise) and eps_surprise >= 5:
            score += 1
            signals.append("EPS above estimate")

        revenue_growth = row.get("Revenue YoY (%)")
        if pd.notna(revenue_growth) and revenue_growth > 5:
            score += 1
            signals.append("Revenue growing")

        net_income = row.get("Quarterly net income")
        if pd.notna(net_income) and net_income > 0:
            score += 1
            signals.append("Positive net income")

        if score >= 2:
            candidates.append({
                "Ticker": row["Ticker"],
                "Company": row.get("Company", row["Ticker"]),
                "Research indicators": f"{score}/3",
                "Signals": ", ".join(signals),
                "P/E": row.get("P/E"),
            })

    if not candidates:
        return pd.DataFrame()

    result = pd.DataFrame(candidates)
    result["_score"] = result["Research indicators"].str.split("/").str[0].astype(int)
    result = result.sort_values("_score", ascending=False).drop(columns="_score")
    return result


def market_insights(market: pd.DataFrame):
    messages = []
    if market.empty:
        return messages

    for _, row in market.iterrows():
        if row.get("Data status") != "OK":
            continue

        ticker = row["Ticker"]
        change = row.get("5-day change (%)")
        if pd.notna(change) and change <= -8:
            messages.append((
                "warning",
                f"{ticker} has fallen {abs(change):.1f}% over the available "
                "five-trading-day window. Review the reason before drawing conclusions."
            ))
        elif pd.notna(change) and change >= 8:
            messages.append((
                "info",
                f"{ticker} has risen {change:.1f}% over the available "
                "five-trading-day window. Recent gains do not guarantee future returns."
            ))

    return messages


# ------------------------------------------------------------
# APP HEADER / TABS
# ------------------------------------------------------------
st.title("💰 Personal Finance Dashboard")
st.caption(
    "Track a budget, monitor holdings, and research market data. "
    "Market information is supplied by Yahoo Finance and may be delayed or incomplete."
)

tab_overview, tab_budget, tab_portfolio, tab_market = st.tabs(
    ["Overview & Insights", "Budget", "Portfolio", "Market Research"]
)


# ------------------------------------------------------------
# BUDGET TAB
# ------------------------------------------------------------
with tab_budget:
    st.subheader("Transactions")
    st.write("Enter income as a positive amount and expenses as negative amounts.")
    transactions = show_editor(
        "transactions",
        "transactions",
        "Use dates such as 2026-12-11. Your entries are saved to data/transactions.csv.",
    )

    upload = st.file_uploader(
        "Or import a transactions CSV",
        type=["csv"],
        key="transactions_upload",
    )
    if upload is not None:
        try:
            imported = pd.read_csv(upload).reindex(columns=SCHEMA["transactions"])
            save_table("transactions", imported)
            st.success("Transactions imported and saved.")
            st.rerun()
        except Exception as error:
            st.error(f"Could not import that CSV: {error}")


# ------------------------------------------------------------
# PORTFOLIO TAB
# ------------------------------------------------------------
with tab_portfolio:
    st.subheader("Your Holdings")
    st.write(
        "Enter the ticker, number of shares, and your average cost per share. "
        "The app will try to retrieve the latest available price automatically."
    )
    holdings = show_editor(
        "holdings",
        "holdings",
        "Example ticker: AAPL. Shares and cost basis should be numeric.",
    )


# ------------------------------------------------------------
# MARKET RESEARCH TAB
# ------------------------------------------------------------
with tab_market:
    st.subheader("Automatic Stock Market Data")
    st.write(
        "Enter ticker symbols separated by commas. The app retrieves available "
        "prices and selected financial information without an earnings CSV."
    )

    ticker_text = st.text_input(
        "Stocks to research",
        value=DEFAULT_TICKERS,
        help="Examples: AAPL, MSFT, SHOP.TO, RY.TO. Canadian tickers often use .TO.",
        key="market_ticker_input",
    )

    fetch_clicked = st.button("Fetch / Refresh Market Data", type="primary")

    if fetch_clicked:
        fetch_stock_data.clear()
        with st.spinner("Retrieving available market information..."):
            st.session_state["market_data"] = fetch_stock_data(ticker_text)

    # Fetch on first visit so the tab is useful without a button click.
    if "market_data" not in st.session_state:
        with st.spinner("Loading initial market information..."):
            st.session_state["market_data"] = fetch_stock_data(ticker_text)

    market_data = st.session_state["market_data"]

    if not market_data.empty:
        st.dataframe(
            format_market_table(market_data),
            use_container_width=True,
            hide_index=True,
        )

        failed = market_data[
            market_data["Data status"].fillna("").str.startswith("Could not")
            | market_data["Data status"].fillna("").str.startswith("No recent")
        ]
        if not failed.empty:
            st.warning(
                "Some tickers did not return complete data. Check the symbols "
                "and try again later."
            )
    else:
        st.info("Enter one or more ticker symbols to retrieve market data.")

    st.caption(
        "This is a research tool, not a trading system. It does not predict prices "
        "or determine whether a stock is suitable for you."
    )


# ------------------------------------------------------------
# OVERVIEW / INSIGHTS TAB
# ------------------------------------------------------------
with tab_overview:
    # Reload saved values so the overview reflects saved editor data.
    transactions_saved = load_table("transactions")
    holdings_saved = load_table("holdings")
    budget = budget_summary(transactions_saved)

    current_market = st.session_state.get("market_data", pd.DataFrame())
    portfolio = portfolio_summary(holdings_saved, current_market)

    metric1, metric2, metric3, metric4 = st.columns(4)

    if budget is not None:
        metric1.metric(f"Income ({budget[3]})", f"${budget[0]:,.2f}")
        metric2.metric("Spending", f"${budget[1]:,.2f}")
    else:
        metric1.metric("Income", "Add transactions")
        metric2.metric("Spending", "Add transactions")

    if portfolio is not None:
        metric3.metric("Portfolio value", f"${portfolio['value'].sum():,.2f}")
        metric4.metric("Unrealized gain/loss", f"${portfolio['gain'].sum():,.2f}")
    else:
        metric3.metric("Portfolio value", "Add holdings")
        metric4.metric("Unrealized gain/loss", "Add holdings")

    left, right = st.columns(2)

    if budget is not None and not budget[2].empty:
        left.subheader("Spending by category")
        left.bar_chart(budget[2])
    else:
        left.info("Add saved transactions to see spending by category.")

    if portfolio is not None:
        right.subheader("Portfolio allocation")
        right.bar_chart(portfolio.set_index("ticker")["weight"])
    else:
        right.info("Add saved holdings to see portfolio allocation.")

    st.divider()
    st.subheader("Insights")

    weights = (
        dict(zip(portfolio["ticker"], portfolio["weight"]))
        if portfolio is not None else {}
    )

    insight_items = portfolio_insights(portfolio, budget)
    insight_items.extend(market_insights(current_market))

    if not insight_items:
        st.info(
            "Save transactions or holdings, and fetch market data, "
            "to generate insights."
        )
    else:
        for level, message in insight_items:
            if level == "success":
                st.success(message)
            elif level == "warning":
                st.warning(message)
            else:
                st.info(message)

    st.subheader("Stock Research Watchlist")
    st.write(
        "These are companies from your market search that meet at least two "
        "positive screening indicators. They are research candidates, not "
        "personalized recommendations to buy."
    )

    candidates = market_research_candidates(current_market)
    if candidates.empty:
        st.info(
            "No searched companies currently meet the screening rules, or "
            "the required financial data was unavailable. Try refreshing "
            "market data or entering additional tickers."
        )
    else:
        st.dataframe(candidates, use_container_width=True, hide_index=True)

        st.caption(
        "Educational information only. A positive screen does not mean a stock "
        "is undervalued, low-risk, or suitable for your circumstances. "
        "Consider valuation, debt, competition, diversification, fees, and risk."
    )
