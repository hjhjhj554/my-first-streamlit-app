from pathlib import Path
from datetime import date

import pandas as pd
import streamlit as st
import yfinance as yf


# ------------------------------------------------------------
# PAGE CONFIGURATION AND APP SETTINGS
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
# THEME
# ------------------------------------------------------------
if "theme_choice" not in st.session_state:
    st.session_state["theme_choice"] = "Dark"

with st.sidebar:
    st.title("💰 Finance Hub")
    st.caption("Your personal money dashboard")
    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Budget",
            "Monthly Analysis",
            "Portfolio",
            "Market Research",
            "Stock Comparison",
        ],
        key="main_navigation",
    )
    st.divider()
    theme_choice = st.radio(
        "Appearance",
        ["Dark", "Light"],
        horizontal=True,
        key="theme_choice",
    )
    st.caption("Your entries are stored in this app's data folder.")

if theme_choice == "Dark":
    st.markdown(
        """
        <style>
        .stApp { background-color: #101827; color: #eef2f7; }
        [data-testid="stSidebar"] { background-color: #0b1220; }
        [data-testid="stMetric"] {
            background: #1b2940; padding: 14px; border-radius: 12px;
            border: 1px solid #30415d;
        }
        [data-testid="stDataFrame"], [data-testid="stTable"] {
            border-radius: 10px;
        }
        h1, h2, h3 { color: #f5f7fb; }
        </style>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        """
        <style>
        .stApp { background-color: #f5f7fb; color: #182230; }
        [data-testid="stSidebar"] { background-color: #e9eef6; }
        [data-testid="stMetric"] {
            background: #ffffff; padding: 14px; border-radius: 12px;
            border: 1px solid #dce3ed;
        }
        [data-testid="stDataFrame"], [data-testid="stTable"] {
            border-radius: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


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
        if column in result.columns:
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
    if st.button(f"Save {name}", key=f"save_{key}", type="primary"):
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


def money(value) -> str:
    return f"${value:,.2f}" if pd.notna(value) else "N/A"


def percent(value) -> str:
    return f"{value:+.2f}%" if pd.notna(value) else "N/A"


# ------------------------------------------------------------
# AUTOMATIC MARKET DATA
# ------------------------------------------------------------
@st.cache_data(ttl=900, show_spinner=False)
def fetch_stock_data(ticker_text: str) -> pd.DataFrame:
    """Retrieve available market data from Yahoo Finance.

    Yahoo Finance data may be delayed, incomplete, or unavailable.
    The app is for research and tracking only; it does not place trades.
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
            previous_price = float(closes.iloc[-2]) if len(closes) > 1 else None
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
                row_names = {
                    str(index).strip().lower(): index
                    for index in quarterly.index
                }
                revenue_row = row_names.get("total revenue")
                income_row = row_names.get("net income")

                if revenue_row is not None:
                    revenue_value = quarterly.loc[revenue_row, latest_column]
                    if pd.notna(revenue_value):
                        revenue = float(revenue_value)

                    if len(columns) >= 5:
                        prior_value = quarterly.loc[revenue_row, columns[-5]]
                        if (
                            pd.notna(prior_value)
                            and pd.notna(revenue_value)
                            and float(prior_value) > 0
                        ):
                            revenue_yoy = (
                                float(revenue_value) / float(prior_value) - 1
                            ) * 100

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
            if eps_actual is not None and eps_estimate not in (None, 0):
                eps_surprise = (
                    (eps_actual - eps_estimate) / abs(eps_estimate) * 100
                )

            dividend_rate = info.get("dividendRate")
            dividend_yield = info.get("dividendYield")
            rows.append({
                "Ticker": symbol,
                "Company": info.get("shortName", symbol),
                "Price": latest_price,
                "5-day change (%)": change_pct,
                "Market cap": info.get("marketCap"),
                "P/E": info.get("trailingPE"),
                "Sector": info.get("sector"),
                "Currency": info.get("currency"),
                "Latest quarter": quarter_label,
                "Quarterly revenue": revenue,
                "Quarterly net income": net_income,
                "Revenue YoY (%)": revenue_yoy,
                "EPS actual": eps_actual,
                "EPS estimate": eps_estimate,
                "EPS surprise (%)": eps_surprise,
                "Dividend rate": dividend_rate,
                "Dividend yield": dividend_yield,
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
    if frame.empty:
        return frame
    display = frame.copy()
    for column in ["Price", "Dividend rate"]:
        if column in display:
            display[column] = display[column].map(
                lambda value: money(value) if pd.notna(value) else "N/A"
            )
    for column in [
        "5-day change (%)", "Revenue YoY (%)", "EPS surprise (%)"
    ]:
        if column in display:
            display[column] = display[column].map(
                lambda value: percent(value) if pd.notna(value) else "N/A"
            )
    if "Dividend yield" in display:
        display["Dividend yield"] = display["Dividend yield"].map(
            lambda value: f"{value:.2%}" if pd.notna(value) else "N/A"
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
# BUDGET AND MONTHLY ANALYSIS
# ------------------------------------------------------------
def prepare_transactions(transactions: pd.DataFrame) -> pd.DataFrame:
    tx = transactions.copy()
    if tx.empty:
        return tx
    tx = to_numbers(tx, ["amount"])
    tx["date"] = pd.to_datetime(tx["date"], errors="coerce")
    tx = tx.dropna(subset=["date", "amount"])
    tx["category"] = tx["category"].fillna("Uncategorized").astype(str)
    tx["month"] = tx["date"].dt.to_period("M").astype(str)
    return tx


def budget_summary(transactions: pd.DataFrame):
    tx = prepare_transactions(transactions)
    if tx.empty:
        return None

    latest_month = tx["date"].dt.to_period("M").max()
    month = tx[tx["date"].dt.to_period("M") == latest_month]
    income = float(month.loc[month["amount"] > 0, "amount"].sum())
    spending = float(-month.loc[month["amount"] < 0, "amount"].sum())
    expenses = month[month["amount"] < 0]
    by_category = (
        -expenses.groupby("category")["amount"].sum()
    ).sort_values(ascending=False)
    return income, spending, by_category, latest_month.strftime("%B %Y")


def monthly_totals(transactions: pd.DataFrame) -> pd.DataFrame:
    tx = prepare_transactions(transactions)
    if tx.empty:
        return pd.DataFrame(columns=["Month", "Income", "Spending", "Net"])
    tx["income"] = tx["amount"].clip(lower=0)
    tx["spending"] = -tx["amount"].clip(upper=0)
    result = tx.groupby("month").agg(
        Income=("income", "sum"),
        Spending=("spending", "sum"),
    ).reset_index()
    result["Net"] = result["Income"] - result["Spending"]
    return result.rename(columns={"month": "Month"})


# ------------------------------------------------------------
# PORTFOLIO ANALYSIS
# ------------------------------------------------------------
def portfolio_summary(holdings: pd.DataFrame, market: pd.DataFrame):
    h = holdings.copy()
    if h.empty:
        return None

    h["ticker"] = h["ticker"].astype(str).str.strip().str.upper()
    h = to_numbers(h, ["shares", "cost_basis", "price"])
    h = h.dropna(subset=["ticker", "shares", "cost_basis"])
    h = h[(h["ticker"] != "") & (h["shares"] > 0)]
    if h.empty:
        return None

    current_prices = {}
    market_by_ticker = {}
    if not market.empty and "Ticker" in market.columns:
        market_by_ticker = market.drop_duplicates("Ticker").set_index("Ticker").to_dict("index")
        if "Price" in market.columns:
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
    h["return_pct"] = h.apply(
        lambda row: (row["gain"] / row["cost_value"] * 100)
        if row["cost_value"] else None,
        axis=1,
    )

    dividend_rates = []
    dividend_yields = []
    for _, row in h.iterrows():
        info = market_by_ticker.get(row["ticker"], {})
        rate = info.get("Dividend rate")
        yield_value = info.get("Dividend yield")
        rate = float(rate) if pd.notna(rate) else None
        yield_value = float(yield_value) if pd.notna(yield_value) else None
        if rate is None and yield_value is not None:
            rate = float(row["market_price"]) * yield_value
        dividend_rates.append(rate)
        dividend_yields.append(yield_value)

    h["dividend_rate"] = dividend_rates
    h["dividend_yield"] = dividend_yields
    h["estimated_annual_dividends"] = h.apply(
        lambda row: row["shares"] * row["dividend_rate"]
        if pd.notna(row["dividend_rate"]) else 0,
        axis=1,
    )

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
                f"{largest['ticker']} represents {largest['weight']:.0%} "
                "of the tracked portfolio. This is a concentration observation."
            ))

    if budget is not None:
        income, spending, _, _ = budget
        if income > 0:
            savings_rate = (income - spending) / income
            messages.append((
                "info",
                f"Estimated savings rate for the latest month: {savings_rate:.0%}."
            ))
    return messages


# ------------------------------------------------------------
# STOCK RESEARCH HELPERS
# ------------------------------------------------------------
def market_research_candidates(market: pd.DataFrame) -> pd.DataFrame:
    """Educational indicator screen, not a personalized buy/sell recommendation."""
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
    return result.sort_values("_score", ascending=False).drop(columns="_score")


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
                "five-trading-day window. Review the context before drawing conclusions."
            ))
        elif pd.notna(change) and change >= 8:
            messages.append((
                "info",
                f"{ticker} has risen {change:.1f}% over the available "
                "five-trading-day window. Recent gains do not guarantee future returns."
            ))
    return messages


# ------------------------------------------------------------
# LOAD SHARED APP DATA
# ------------------------------------------------------------
transactions_saved = load_table("transactions")
holdings_saved = load_table("holdings")
market_data = st.session_state.get("market_data", pd.DataFrame())


# ------------------------------------------------------------
# PAGE: OVERVIEW
# ------------------------------------------------------------
if page == "Overview":
    st.title("Welcome to your Finance Dashboard")
    st.caption(
        "A simple place to understand your spending, track holdings, "
        "and explore company information."
    )

    budget = budget_summary(transactions_saved)
    portfolio = portfolio_summary(holdings_saved, market_data)

    col1, col2, col3, col4 = st.columns(4)
    if budget is not None:
        col1.metric(f"Income · {budget[3]}", money(budget[0]))
        col2.metric("Spending · latest month", money(budget[1]))
    else:
        col1.metric("Monthly income", "Add transactions")
        col2.metric("Monthly spending", "Add transactions")

    if portfolio is not None:
        col3.metric("Portfolio value", money(portfolio["value"].sum()))
        col4.metric("Unrealized gain/loss", money(portfolio["gain"].sum()))
    else:
        col3.metric("Portfolio value", "Add holdings")
        col4.metric("Unrealized gain/loss", "Add holdings")

    left, right = st.columns(2)
    if budget is not None and not budget[2].empty:
        left.subheader("Latest month's spending")
        left.bar_chart(budget[2])
    else:
        left.info("Save some transactions to see your spending chart.")

    if portfolio is not None:
        right.subheader("Portfolio allocation")
        chart_data = portfolio[["ticker", "value"]].rename(
            columns={"ticker": "Holding", "value": "Value"}
        )
        right.vega_lite_chart(
            chart_data,
            {
                "mark": {"type": "arc", "innerRadius": 55},
                "encoding": {
                    "theta": {"field": "Value", "type": "quantitative"},
                    "color": {"field": "Holding", "type": "nominal"},
                    "tooltip": [
                        {"field": "Holding", "type": "nominal"},
                        {"field": "Value", "type": "quantitative", "format": "$,.2f"},
                    ],
                },
                "view": {"stroke": None},
            },
            use_container_width=True,
        )
    else:
        right.info("Save holdings to see your portfolio allocation.")

    st.divider()
    st.subheader("Insights")
    insight_items = portfolio_insights(portfolio, budget)
    insight_items.extend(market_insights(market_data))
    if not insight_items:
        st.info("Save transactions or holdings and load market data to see insights.")
    else:
        for level, message in insight_items:
            if level == "warning":
                st.warning(message)
            else:
                st.info(message)

    st.caption(
        "Market information may be delayed or incomplete. Portfolio figures are "
        "estimates based on the entries and market data available to the app."
    )


# ------------------------------------------------------------
# PAGE: BUDGET
# ------------------------------------------------------------
elif page == "Budget":
    st.title("Budget & Transactions")
    st.write(
        "Enter income as a positive amount and expenses as negative amounts. "
        "For example, a $25 purchase should be entered as -25."
    )
    show_editor(
        "transactions",
        "transactions",
        "Use dates such as 2026-12-11. Add a category such as Food, Transport, or Entertainment.",
    )

    upload = st.file_uploader(
        "Or import transactions from a CSV file",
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

    st.subheader("Latest month at a glance")
    budget = budget_summary(load_table("transactions"))
    if budget is None:
        st.info("Add and save transactions to see your monthly summary.")
    else:
        a, b, c = st.columns(3)
        a.metric("Income", money(budget[0]))
        b.metric("Spending", money(budget[1]))
        c.metric("Difference", money(budget[0] - budget[1]))


# ------------------------------------------------------------
# PAGE: MONTHLY SPENDING ANALYSIS
# ------------------------------------------------------------
elif page == "Monthly Analysis":
    st.title("Monthly Spending Analysis")
    st.caption("Compare your income and expenses over time using your saved transactions.")

    tx = prepare_transactions(load_table("transactions"))
    totals = monthly_totals(load_table("transactions"))

    if tx.empty:
        st.info("Add and save transactions in the Budget section to unlock this analysis.")
    else:
        latest = totals.iloc[-1]
        previous = totals.iloc[-2] if len(totals) > 1 else None

        a, b, c = st.columns(3)
        a.metric("Latest month income", money(latest["Income"]))
        b.metric("Latest month spending", money(latest["Spending"]))
        c.metric("Latest month net", money(latest["Net"]))

        st.subheader("Income vs. spending by month")
        st.bar_chart(totals.set_index("Month")[["Income", "Spending"]])

        st.subheader("Monthly net amount")
        st.line_chart(totals.set_index("Month")[["Net"]])

        if previous is not None:
            spend_change = latest["Spending"] - previous["Spending"]
            st.info(
                f"Spending changed by {money(spend_change)} compared with "
                f"{previous['Month']}. A positive number means spending increased."
            )

        st.subheader("Spending categories")
        available_months = totals["Month"].tolist()
        selected_month = st.selectbox(
            "Choose a month",
            available_months,
            index=len(available_months) - 1,
        )
        selected = tx[
            (tx["month"] == selected_month) & (tx["amount"] < 0)
        ].copy()
        if selected.empty:
            st.info("There are no recorded expenses for this month.")
        else:
            category_totals = (
                -selected.groupby("category")["amount"].sum()
            ).sort_values(ascending=False)
            st.bar_chart(category_totals)
            st.dataframe(
                category_totals.rename("Total spent").reset_index(),
                use_container_width=True,
                hide_index=True,
            )


# ------------------------------------------------------------
# PAGE: PORTFOLIO
# ------------------------------------------------------------
elif page == "Portfolio":
    st.title("Your Investment Portfolio")
    st.caption(
        "Track the value of your holdings, understand your allocation, "
        "and follow your portfolio over time."
    )

    # Holdings editor: the existing CSV columns remain unchanged.
    with st.expander("✏️ Add or edit holdings", expanded=False):
        st.write(
            "Enter one row per holding. Average cost is the amount paid per "
            "share. The manual price is used only when a market price is unavailable."
        )
        show_editor(
            "holdings",
            "holdings",
            "Columns: ticker, shares, cost_basis, price. Example: AAPL | 2 | 180 | 195.",
        )

    holdings_now = load_table("holdings")
    portfolio_tickers = []
    if not holdings_now.empty and "ticker" in holdings_now.columns:
        portfolio_tickers = clean_tickers(
            ",".join(holdings_now["ticker"].dropna().astype(str).tolist())
        )

    # Refresh prices directly from the holdings list, without requiring the
    # user to visit Market Research first.
    refresh_col, status_col = st.columns([1, 2])
    with refresh_col:
        refresh_prices = st.button(
            "🔄 Refresh portfolio prices",
            type="primary",
            use_container_width=True,
            disabled=not portfolio_tickers,
        )
    with status_col:
        st.caption(
            "Prices are fetched from Yahoo Finance and may be delayed, "
            "unavailable, or different from your broker's displayed price."
        )

    if refresh_prices and portfolio_tickers:
        ticker_string = ", ".join(portfolio_tickers)
        with st.spinner("Updating prices for your holdings..."):
            refreshed = fetch_stock_data(ticker_string)
            existing_market = st.session_state.get("market_data", pd.DataFrame())
            if not existing_market.empty and "Ticker" in existing_market.columns:
                existing_market = existing_market[
                    ~existing_market["Ticker"].isin(portfolio_tickers)
                ]
                refreshed = pd.concat(
                    [existing_market, refreshed], ignore_index=True
                )
            st.session_state["market_data"] = refreshed
        st.success("Portfolio prices have been refreshed.")
        st.rerun()

    current_market = st.session_state.get("market_data", pd.DataFrame())
    portfolio = portfolio_summary(holdings_now, current_market)

    if portfolio is None:
        st.info(
            "Add and save at least one holding above. Then refresh prices "
            "to see your portfolio dashboard."
        )
    else:
        total_value = float(portfolio["value"].sum())
        total_cost = float(portfolio["cost_value"].sum())
        total_gain = float(portfolio["gain"].sum())
        total_dividends = float(portfolio["estimated_annual_dividends"].sum())
        total_return = (total_gain / total_cost * 100) if total_cost else 0.0

        # Determine whether the tracked holdings appear to use one currency.
        currency_by_ticker = {}
        if not current_market.empty and "Ticker" in current_market.columns:
            if "Currency" in current_market.columns:
                currency_by_ticker = (
                    current_market.drop_duplicates("Ticker")
                    .set_index("Ticker")["Currency"]
                    .to_dict()
                )
        portfolio["currency"] = portfolio["ticker"].map(
            lambda ticker: currency_by_ticker.get(ticker) or "Unknown"
        )
        known_currencies = sorted(
            currency for currency in portfolio["currency"].dropna().unique()
            if currency != "Unknown"
        )
        mixed_currencies = len(known_currencies) > 1

        if mixed_currencies:
            st.warning(
                "Your holdings appear to use more than one currency "
                f"({', '.join(known_currencies)}). The combined portfolio totals "
                "below add the numbers together without currency conversion, "
                "so they are not a valid single-currency total. Use holdings in "
                "one currency or add currency conversion before relying on totals."
            )
        elif len(known_currencies) == 1:
            st.caption(f"Displayed portfolio currency: {known_currencies[0]}")
        else:
            st.caption(
                "Currency information was unavailable. Check that your manual "
                "prices and cost basis use the same currency."
            )

        # Main overview cards.
        st.subheader("Portfolio overview")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Current value", money(total_value))
        m2.metric("Amount invested", money(total_cost))
        m3.metric(
            "Unrealized gain / loss",
            money(total_gain),
            delta=f"{total_return:+.2f}% return",
            delta_color="normal",
        )
        m4.metric("Est. annual dividends", money(total_dividends))

        st.caption(
            "Returns shown are unrealized estimates based on your entered "
            "average cost and the latest available price. They do not include "
            "fees, taxes, deposits, withdrawals, or dividends already paid."
        )

        st.divider()

        # Performance summary and strongest/weakest holding.
        st.subheader("Performance by holding")
        best = portfolio.sort_values("return_pct", ascending=False).iloc[0]
        worst = portfolio.sort_values("return_pct", ascending=True).iloc[0]
        p1, p2, p3 = st.columns(3)
        p1.metric("Holdings tracked", f"{len(portfolio)}")
        p2.metric(
            "Highest return",
            str(best["ticker"]),
            delta=percent(best["return_pct"]),
        )
        p3.metric(
            "Lowest return",
            str(worst["ticker"]),
            delta=percent(worst["return_pct"]),
            delta_color="inverse",
        )

        # Allocation visualization and weights.
        st.divider()
        left, right = st.columns([1.1, 1])

        with left:
            st.subheader("Portfolio allocation")
            allocation = (
                portfolio.groupby("ticker", as_index=False)["value"]
                .sum()
                .rename(columns={"ticker": "Holding", "value": "Value"})
                .sort_values("Value", ascending=False)
            )
            st.vega_lite_chart(
                allocation,
                {
                    "mark": {"type": "arc", "innerRadius": 65},
                    "encoding": {
                        "theta": {"field": "Value", "type": "quantitative"},
                        "color": {"field": "Holding", "type": "nominal"},
                        "tooltip": [
                            {"field": "Holding", "type": "nominal"},
                            {
                                "field": "Value",
                                "type": "quantitative",
                                "format": "$,.2f",
                            },
                        ],
                    },
                    "view": {"stroke": None},
                },
                use_container_width=True,
            )

        with right:
            st.subheader("Portfolio weight")
            weights = (
                portfolio.groupby("ticker", as_index=False)["value"]
                .sum()
                .sort_values("value", ascending=False)
            )
            weights["Weight"] = (
                weights["value"] / weights["value"].sum()
                if weights["value"].sum() else 0
            )
            weights = weights.rename(columns={"ticker": "Holding"})
            st.dataframe(
                weights[["Holding", "Weight"]].style.format(
                    {"Weight": "{:.1%}"}
                ),
                use_container_width=True,
                hide_index=True,
            )

            largest = weights.iloc[0]
            if largest["Weight"] >= 0.30:
                st.warning(
                    f"{largest['Holding']} makes up {largest['Weight']:.1%} "
                    "of the tracked portfolio. This is a concentration note, "
                    "not a recommendation."
                )

        # Detailed positions table.
        st.divider()
        st.subheader("Your holdings")
        detail = portfolio[
            [
                "ticker",
                "shares",
                "cost_basis",
                "market_price",
                "value",
                "gain",
                "return_pct",
                "weight",
                "dividend_yield",
                "estimated_annual_dividends",
            ]
        ].copy()
        detail = detail.rename(columns={
            "ticker": "Ticker",
            "shares": "Shares",
            "cost_basis": "Average cost",
            "market_price": "Latest price",
            "value": "Market value",
            "gain": "Unrealized gain/loss",
            "return_pct": "Return",
            "weight": "Portfolio weight",
            "dividend_yield": "Dividend yield",
            "estimated_annual_dividends": "Est. annual dividends",
        })
        st.dataframe(
            detail.style.format({
                "Shares": "{:,.4f}",
                "Average cost": "${:,.2f}",
                "Latest price": "${:,.2f}",
                "Market value": "${:,.2f}",
                "Unrealized gain/loss": "${:,.2f}",
                "Return": "{:+.2f}%",
                "Portfolio weight": "{:.1%}",
                "Dividend yield": "{:.2%}",
                "Est. annual dividends": "${:,.2f}",
            }, na_rep="N/A"),
            use_container_width=True,
            hide_index=True,
        )

        # Dividend detail.
        st.divider()
        st.subheader("Dividend overview")
        dividend_holdings = portfolio[
            portfolio["estimated_annual_dividends"] > 0
        ].copy()
        if dividend_holdings.empty:
            st.info(
                "No dividend estimates are available for these holdings. "
                "Some companies do not pay dividends, and some providers "
                "do not return dividend data."
            )
        else:
            dividend_table = dividend_holdings[
                ["ticker", "dividend_yield", "estimated_annual_dividends"]
            ].rename(columns={
                "ticker": "Ticker",
                "dividend_yield": "Dividend yield",
                "estimated_annual_dividends": "Est. annual income",
            })
            st.dataframe(
                dividend_table.style.format({
                    "Dividend yield": "{:.2%}",
                    "Est. annual income": "${:,.2f}",
                }, na_rep="N/A"),
                use_container_width=True,
                hide_index=True,
            )
            st.caption(
                "Dividend estimates use the latest available annual dividend "
                "rate or yield multiplied by the number of shares. Actual "
                "payments can change and may be paid on a different schedule."
            )

        # User-triggered snapshots provide a real record of how the portfolio
        # changes over time; the app does not invent historical account values.
        st.divider()
        st.subheader("Portfolio history")
        st.write(
            "Save a snapshot when you want to record your portfolio's value. "
            "After you have saved snapshots on multiple dates, the chart will "
            "show how the recorded value has changed."
        )
        history_path = DATA_DIR / "portfolio_history.csv"
        if history_path.exists():
            try:
                history = pd.read_csv(history_path)
            except (pd.errors.EmptyDataError, OSError):
                history = pd.DataFrame(
                    columns=["date", "portfolio_value", "amount_invested"]
                )
        else:
            history = pd.DataFrame(
                columns=["date", "portfolio_value", "amount_invested"]
            )

        if st.button(
            "📌 Save today's portfolio snapshot",
            use_container_width=True,
        ):
            today = date.today().isoformat()
            new_snapshot = pd.DataFrame([{
                "date": today,
                "portfolio_value": total_value,
                "amount_invested": total_cost,
            }])
            if not history.empty and "date" in history.columns:
                history = history[history["date"].astype(str) != today]
            history = pd.concat([history, new_snapshot], ignore_index=True)
            history.to_csv(history_path, index=False)
            st.success("Today's portfolio snapshot has been saved.")
            st.rerun()

        if not history.empty:
            history["date"] = pd.to_datetime(history["date"], errors="coerce")
            history["portfolio_value"] = pd.to_numeric(
                history["portfolio_value"], errors="coerce"
            )
            history["amount_invested"] = pd.to_numeric(
                history["amount_invested"], errors="coerce"
            )
            history = history.dropna(subset=["date", "portfolio_value"])
            history = history.sort_values("date")

            if not history.empty:
                history_chart = history.set_index("date")[
                    ["portfolio_value", "amount_invested"]
                ].rename(columns={
                    "portfolio_value": "Portfolio value",
                    "amount_invested": "Amount invested",
                })
                st.line_chart(history_chart)
                st.caption(
                    "This chart uses only snapshots you saved. It is not a "
                    "broker-verified time-weighted return and may be affected "
                    "by deposits, withdrawals, and changes to your holdings."
                )
            else:
                st.info("No usable portfolio snapshots have been saved yet.")
        else:
            st.info(
                "No history yet. Save today's snapshot, then save another "
                "snapshot on a later date to start building your chart."
            )

        st.caption(
            "Market prices and dividend information are supplied by Yahoo "
            "Finance and can be delayed, incomplete, or unavailable. This "
            "section is for tracking and education, not a personalized "
            "recommendation to buy or sell investments."
        )


# ------------------------------------------------------------
# PAGE: MARKET RESEARCH
# ------------------------------------------------------------
elif page == "Market Research":
    st.title("Market Research")
    st.write(
        "Look up price information and selected company financial metrics. "
        "Data is provided by Yahoo Finance and may be delayed or incomplete."
    )

    ticker_text = st.text_input(
        "Stocks to research",
        value=st.session_state.get("ticker_text", DEFAULT_TICKERS),
        help="Enter symbols separated by commas. Examples: AAPL, MSFT, SHOP.TO, RY.TO.",
        key="market_ticker_input",
    )
    st.session_state["ticker_text"] = ticker_text

    if st.button("Fetch / Refresh Market Data", type="primary"):
        fetch_stock_data.clear()
        with st.spinner("Retrieving available market information..."):
            st.session_state["market_data"] = fetch_stock_data(ticker_text)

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

        st.subheader("Research watchlist")
        candidates = market_research_candidates(market_data)
        if candidates.empty:
            st.info(
                "No searched companies currently meet the screen's indicators, "
                "or the required data was unavailable."
            )
        else:
            st.dataframe(candidates, use_container_width=True, hide_index=True)
    else:
        st.info("Enter one or more ticker symbols and refresh market data.")

    st.caption(
        "This is an educational research tool, not a trading system or a "
        "personalized recommendation to buy or sell any investment."
    )


# ------------------------------------------------------------
# PAGE: STOCK COMPARISON
# ------------------------------------------------------------
elif page == "Stock Comparison":
    st.title("Stock Comparison")
    st.write(
        "Compare available company metrics side by side. First load the ticker "
        "symbols in Market Research."
    )

    current_market = st.session_state.get("market_data", pd.DataFrame())
    if current_market.empty or "Ticker" not in current_market.columns:
        st.info("Go to Market Research, enter some tickers, and fetch market data first.")
    else:
        available = current_market["Ticker"].dropna().astype(str).tolist()
        selected_tickers = st.multiselect(
            "Choose companies to compare",
            options=available,
            default=available[: min(3, len(available))],
            max_selections=5,
        )

        comparison = current_market[
            current_market["Ticker"].isin(selected_tickers)
        ].copy()

        if len(comparison) < 2:
            st.info("Select at least two companies to create a comparison.")
        else:
            comparison_columns = [
                "Company",
                "Price",
                "5-day change (%)",
                "Market cap",
                "P/E",
                "Sector",
                "Quarterly revenue",
                "Quarterly net income",
                "Revenue YoY (%)",
                "EPS surprise (%)",
                "Dividend yield",
            ]
            available_columns = [
                column for column in comparison_columns
                if column in comparison.columns
            ]
            comparison = comparison.set_index("Ticker")[available_columns].T
            st.subheader("Side-by-side metrics")
            st.dataframe(comparison, use_container_width=True)

            st.caption(
                "Metrics may use different reporting periods or be unavailable "
                "for some companies. A lower P/E or higher growth figure alone "
                "does not establish that a company is a better investment."
            )


# ------------------------------------------------------------
# FOOTER
# ------------------------------------------------------------
st.divider()
st.caption(
    "Educational information only. Market data may be delayed, incomplete, "
    "or subject to provider changes. Portfolio returns shown here are "
    "unrealized estimates and do not include all fees, taxes, or cash flows. "
    "This app does not provide personalized investment advice or place trades."
)
