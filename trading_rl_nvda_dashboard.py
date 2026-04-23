#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from trading_rl_core import TradingProjectRunner, CostConfig, RewardConfig, QLearningConfig


def find_default_csv() -> str:
    matches = sorted(Path.cwd().glob("*NVDA*.csv"))
    return matches[0].name if matches else ""


DEFAULT_CSV = find_default_csv()

st.set_page_config(page_title="NVIDIA RL Backtest", layout="wide")
st.title("NVIDIA Historical RL Backtest")
st.caption(
    "Evaluate a **risk-aware tabular Q-learning agent** trained on synthetic market data "
    "and tested on real NVIDIA (NVDA) historical prices. "
    "The agent learns a position-sizing policy that balances returns against transaction costs and drawdown risk."
)

with st.sidebar:
    st.header("Backtest Controls")
    csv_name = st.text_input("Historical CSV file", value=DEFAULT_CSV)
    initial_investment = st.number_input("Initial investment ($)", min_value=100.0, value=1000.0, step=100.0)
    train_fraction = st.slider("Training fraction", min_value=0.20, max_value=0.80, value=0.25, step=0.05)
    train_episodes = st.slider("Training episodes", min_value=200, max_value=1200, value=800, step=100)
    alpha = st.slider("Learning rate (alpha)", min_value=0.01, max_value=0.30, value=0.15, step=0.01)
    gamma = st.slider("Discount factor (gamma)", min_value=0.80, max_value=0.99, value=0.97, step=0.01)
    epsilon_init = st.slider("Initial epsilon", min_value=0.10, max_value=1.00, value=1.00, step=0.05)
    epsilon_decay = st.slider("Epsilon decay", min_value=0.900, max_value=0.999, value=0.997, step=0.001)
    epsilon_min = st.slider("Minimum epsilon", min_value=0.01, max_value=0.20, value=0.05, step=0.01)
    commission = st.slider("Commission rate", min_value=0.0000, max_value=0.0050, value=0.0005, step=0.0001, format="%.4f")
    spread = st.slider("Spread rate", min_value=0.0000, max_value=0.0050, value=0.0002, step=0.0001, format="%.4f")
    slippage = st.slider("Slippage scale", min_value=0.0000, max_value=0.0100, value=0.0000, step=0.0005, format="%.4f")
    drawdown_penalty = st.slider("Drawdown penalty", min_value=0.0, max_value=1.0, value=0.0, step=0.05)
    turnover_penalty = st.slider("Turnover penalty", min_value=0.0, max_value=0.2, value=0.0, step=0.01)
    exposure_penalty = st.slider("Exposure penalty", min_value=0.0, max_value=0.2, value=0.0, step=0.01)
    inventory_penalty = st.slider("Inventory penalty", min_value=0.0, max_value=0.2, value=0.0, step=0.01)
    seed = st.number_input("Seed", value=42, step=1)
    run_button = st.button("Run Historical Backtest", type="primary")

if "historical_results" not in st.session_state:
    st.session_state.historical_results = None

if run_button:
    csv_path = Path(csv_name)
    if not csv_path.is_absolute():
        csv_path = Path.cwd() / csv_path

    if not csv_path.exists():
        st.error(f"CSV file not found: {csv_path}")
    else:
        runner = TradingProjectRunner(
            cost_cfg=CostConfig(
                commission_rate=commission,
                base_spread_rate=spread,
                slippage_scale=slippage,
            ),
            reward_cfg=RewardConfig(
                drawdown_penalty=drawdown_penalty,
                turnover_penalty=turnover_penalty,
                exposure_penalty=exposure_penalty,
                inventory_penalty=inventory_penalty,
            ),
            q_cfg=QLearningConfig(
                alpha=alpha,
                gamma=gamma,
                epsilon_init=epsilon_init,
                epsilon_decay=epsilon_decay,
                epsilon_min=epsilon_min,
                episodes=train_episodes,
            ),
        )

        with st.spinner("Training the RL model and running the NVIDIA backtest..."):
            results = runner.backtest_historical_csv(
                csv_path=csv_path,
                train_fraction=float(train_fraction),
                init_cash=float(initial_investment),
                train_seed=int(seed),
            )
            results["csv_path"] = str(csv_path)
            st.session_state.historical_results = results

results = st.session_state.historical_results
if results is None:
    st.info("Choose the NVIDIA CSV in the sidebar and click Run Historical Backtest.")
    st.stop()

comparison_df = results["comparison_df"].copy()
comparison_df["total_return_pct"] = comparison_df["total_return"] * 100.0
curves_df = results["investment_curves"].copy()
curves_df["Strategy"] = curves_df["strategy"].map({
    "rl_model": "Q-Learning (RL)",
    "buy_and_hold": "Buy & Hold",
})

rl_row = comparison_df.loc[comparison_df["strategy"] == "rl_model"].iloc[0]
hold_row = comparison_df.loc[comparison_df["strategy"] == "buy_and_hold"].iloc[0]
delta_value = rl_row["final_portfolio_value"] - hold_row["final_portfolio_value"]
delta_sign = "+" if delta_value >= 0 else ""

st.markdown("---")
st.subheader("Investment Outcome Summary")
st.caption(
    "Side-by-side comparison of the Q-learning agent's portfolio against a passive buy-and-hold "
    "strategy over the held-out evaluation period."
)
metric1, metric2, metric3, metric4 = st.columns(4)
metric1.metric(
    "RL Model — Final Value",
    f"${rl_row['final_portfolio_value']:,.2f}",
    f"{rl_row['total_return_pct']:+.2f}% return",
)
metric2.metric(
    "Buy & Hold — Final Value",
    f"${hold_row['final_portfolio_value']:,.2f}",
    f"{hold_row['total_return_pct']:+.2f}% return",
)
metric3.metric(
    "Model Advantage",
    f"${delta_value:,.2f}",
    f"{delta_sign}{delta_value / max(hold_row['final_portfolio_value'], 1e-9) * 100:.2f}% vs. Buy & Hold",
    delta_color="normal",
)
metric4.metric(
    "Total RL Trades",
    f"{int(rl_row['number_of_trades'])}",
    "positions adjusted",
    delta_color="off",
)

st.markdown("")
range_col1, range_col2 = st.columns(2)
range_col1.info(
    f"**Training Period:**  {results['train_start'].date()}  →  {results['train_end'].date()}  "
    f"&nbsp;&nbsp;·&nbsp;&nbsp; {len(results['train_df'])} trading days"
)
range_col2.info(
    f"**Evaluation Period:**  {results['test_start'].date()}  →  {results['test_end'].date()}  "
    f"&nbsp;&nbsp;·&nbsp;&nbsp; {len(results['test_df'])} trading days"
)

st.markdown("---")
st.subheader("Portfolio Growth — RL Agent vs. Buy & Hold")
st.caption(
    f"How a **${results['init_cash']:,.0f}** investment evolves over the evaluation period "
    "under each strategy."
)

fig_curve = go.Figure()
colors = {
    "Q-Learning (RL)": "#0f766e",
    "Buy & Hold": "#b45309",
}
for label, frame in curves_df.groupby("Strategy"):
    fig_curve.add_trace(go.Scatter(
        x=frame["date"],
        y=frame["portfolio_value"],
        mode="lines",
        name=label,
        line=dict(width=3, color=colors.get(label)),
    ))

# Reference line at initial investment
fig_curve.add_hline(
    y=results["init_cash"],
    line_dash="dash",
    line_color="grey",
    opacity=0.5,
    annotation_text=f"Initial ${results['init_cash']:,.0f}",
    annotation_position="bottom left",
)

fig_curve.update_layout(
    title=f"Growth of ${results['init_cash']:,.0f} — Evaluation Period",
    xaxis_title="Date",
    yaxis_title="Portfolio Value ($)",
    yaxis_tickprefix="$",
    yaxis_tickformat=",.0f",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    height=460,
)
st.plotly_chart(fig_curve, use_container_width=True)

st.markdown("---")
st.subheader("Training Overview")
st.caption(
    "The Q-learning agent was trained on **synthetic regime-switching market data** "
    "(not on NVDA prices) to learn a generalizable position-sizing policy. "
    "The curves below show learning progress across training episodes."
)
train_df = results["training_df"]
train_left, train_right = st.columns([1.3, 1])
with train_left:
    fig_train = go.Figure()
    fig_train.add_trace(go.Scatter(
        x=train_df["episode"],
        y=train_df["episode_reward"],
        mode="lines",
        name="Episode Reward",
        line=dict(color="#2563eb"),
    ))
    fig_train.add_trace(go.Scatter(
        x=train_df["episode"],
        y=train_df["final_portfolio_value"],
        mode="lines",
        name="Final Portfolio Value ($)",
        line=dict(color="#dc2626"),
    ))
    fig_train.update_layout(
        title="Q-Learning Training Progress — Reward & Portfolio Value",
        height=360,
        xaxis_title="Episode",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_train, use_container_width=True)
with train_right:
    st.markdown("**Strategy Performance Comparison**")
    display_comparison = comparison_df[[
        "strategy",
        "final_portfolio_value",
        "total_return_pct",
        "max_drawdown",
        "number_of_trades",
        "turnover",
        "sharpe_like",
    ]].copy()
    display_comparison.columns = [
        "Strategy",
        "Final Value ($)",
        "Return (%)",
        "Max Drawdown",
        "Trades",
        "Turnover",
        "Sharpe Ratio",
    ]
    display_comparison["Strategy"] = display_comparison["Strategy"].map({
        "rl_model": "Q-Learning (RL)",
        "buy_and_hold": "Buy & Hold",
    }).fillna(display_comparison["Strategy"])
    display_comparison["Final Value ($)"] = display_comparison["Final Value ($)"].map("${:,.2f}".format)
    display_comparison["Return (%)"] = display_comparison["Return (%)"].map("{:+.2f}%".format)
    display_comparison["Max Drawdown"] = (display_comparison["Max Drawdown"] * 100).map("{:.2f}%".format)
    display_comparison["Turnover"] = display_comparison["Turnover"].map("{:.4f}".format)
    display_comparison["Sharpe Ratio"] = display_comparison["Sharpe Ratio"].map("{:.3f}".format)
    st.dataframe(
        display_comparison,
        use_container_width=True,
        hide_index=True,
    )

st.markdown("---")
st.subheader("RL Agent Trade Signals on NVDA")
rl_history = results["rl_history"].copy()
if rl_history.empty:
    st.warning("The RL policy did not place any trades on the evaluation period.")
else:
    n_buys = int(rl_history["action_label"].str.contains("Buy").sum())
    n_sells = int(rl_history["action_label"].str.contains("Sell").sum())
    n_holds = int(rl_history["action_label"].str.contains("Hold").sum())
    st.caption(
        f"The trained agent executed **{n_buys} buy** and **{n_sells} sell** signals "
        f"across {len(rl_history)} evaluation steps ({n_holds} holds). "
        "Buy signals are marked with green triangles and sell signals with red triangles on the price chart."
    )

    rl_history["buy_marker"] = np.where(rl_history["action_label"].str.contains("Buy"), rl_history["price"], np.nan)
    rl_history["sell_marker"] = np.where(rl_history["action_label"].str.contains("Sell"), rl_history["price"], np.nan)

    trades_left, trades_right = st.columns([1.3, 1])
    with trades_left:
        fig_price = go.Figure()
        fig_price.add_trace(go.Scatter(
            x=rl_history["date"],
            y=rl_history["price"],
            mode="lines",
            name="NVDA Close Price",
            line=dict(color="#1f2937", width=2),
        ))
        fig_price.add_trace(go.Scatter(
            x=rl_history["date"],
            y=rl_history["buy_marker"],
            mode="markers",
            name="Buy Signal",
            marker=dict(symbol="triangle-up", size=10, color="#15803d"),
        ))
        fig_price.add_trace(go.Scatter(
            x=rl_history["date"],
            y=rl_history["sell_marker"],
            mode="markers",
            name="Sell Signal",
            marker=dict(symbol="triangle-down", size=10, color="#b91c1c"),
        ))
        fig_price.update_layout(
            title="NVDA Price with RL Trade Signals",
            height=380,
            xaxis_title="Date",
            yaxis_title="Price ($)",
            yaxis_tickprefix="$",
            yaxis_tickformat=",.2f",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_price, use_container_width=True)
    with trades_right:
        st.markdown("**Recent Trade Log** (last 20 actions)")
        trade_display = (
            rl_history[["date", "action_label", "price", "position", "portfolio_value", "reward"]]
            .tail(20)
            .copy()
        )
        trade_display.columns = ["Date", "Action", "Price ($)", "Position", "Portfolio Value ($)", "Reward"]
        trade_display = trade_display.round({"Price ($)": 2, "Position": 2, "Portfolio Value ($)": 2, "Reward": 3})
        st.dataframe(
            trade_display,
            use_container_width=True,
            hide_index=True,
        )

st.markdown("---")
st.subheader("Export Results")
st.caption("Download the raw data from each stage of the backtest for further analysis.")
download1, download2, download3 = st.columns(3)
download1.download_button(
    "Investment Curves (CSV)",
    curves_df.to_csv(index=False).encode("utf-8"),
    "nvda_investment_curves.csv",
    "text/csv",
    help="Portfolio value time-series for both strategies over the evaluation period.",
)
download2.download_button(
    "RL Trade History (CSV)",
    rl_history.to_csv(index=False).encode("utf-8"),
    "nvda_rl_trade_history.csv",
    "text/csv",
    help="Step-by-step record of every action, position, cost, and reward from the RL agent.",
)
download3.download_button(
    "Training Log (CSV)",
    train_df.to_csv(index=False).encode("utf-8"),
    "nvda_rl_training_log.csv",
    "text/csv",
    help="Per-episode training metrics: reward, portfolio value, drawdown, and epsilon.",
)
