
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import time
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from trading_rl_core import TradingProjectRunner, MarketConfig, CostConfig, RewardConfig, QLearningConfig, REGIME_LABELS

st.set_page_config(page_title="Risk-Aware Trading RL Dashboard", layout="wide")
st.title("Risk-Aware Tabular Q-Learning for Single-Asset Trading")
st.caption("Live simulation dashboard for a synthetic single-asset trading project with regime shifts, costs, and risk-aware rewards.")

with st.sidebar:
    st.header("Simulation Controls")
    episode_length = st.slider("Episode length", 200, 500, 300, step=20)
    train_episodes = st.slider("Training episodes", 100, 1200, 600, step=50)
    alpha = st.slider("Q-learning α", 0.01, 0.30, 0.12, step=0.01)
    gamma = st.slider("Discount γ", 0.80, 0.99, 0.97, step=0.01)
    epsilon_init = st.slider("Initial ε", 0.10, 1.00, 1.00, step=0.05)
    epsilon_decay = st.slider("ε decay", 0.900, 0.999, 0.994, step=0.001)
    epsilon_min = st.slider("ε min", 0.01, 0.20, 0.05, step=0.01)
    commission = st.slider("Commission rate", 0.0000, 0.0050, 0.0010, step=0.0001, format="%.4f")
    spread = st.slider("Base spread rate", 0.0000, 0.0050, 0.0008, step=0.0001, format="%.4f")
    slippage = st.slider("Slippage scale", 0.0000, 0.0100, 0.0025, step=0.0005, format="%.4f")
    drawdown_penalty = st.slider("Drawdown penalty", 0.0, 1.0, 0.35, step=0.05)
    turnover_penalty = st.slider("Turnover penalty", 0.0, 0.2, 0.03, step=0.01)
    exposure_penalty = st.slider("Exposure penalty", 0.0, 0.2, 0.02, step=0.01)
    seed = st.number_input("Seed", value=42, step=1)
    live_delay = st.slider("Live playback delay (sec)", 0.0, 0.2, 0.03, step=0.01)
    run_button = st.button("Train + Run Dashboard", type="primary")

if "results" not in st.session_state:
    st.session_state.results = None

if run_button:
    market_cfg = MarketConfig(episode_length=episode_length)
    cost_cfg = CostConfig(commission_rate=commission, base_spread_rate=spread, slippage_scale=slippage)
    reward_cfg = RewardConfig(drawdown_penalty=drawdown_penalty, turnover_penalty=turnover_penalty, exposure_penalty=exposure_penalty)
    q_cfg = QLearningConfig(alpha=alpha, gamma=gamma, epsilon_init=epsilon_init, epsilon_decay=epsilon_decay, epsilon_min=epsilon_min, episodes=train_episodes)
    runner = TradingProjectRunner(market_cfg=market_cfg, cost_cfg=cost_cfg, reward_cfg=reward_cfg, q_cfg=q_cfg)

    with st.spinner("Training tabular Q-learning agent..."):
        learner, train_df = runner.train_agent(train_seed=int(seed))
        history_rl, metrics_rl = runner.evaluate_policy("q_learning", learner=learner, seed=int(seed) + 1)
        comparison_df = runner.compare_baselines(learner, seed=int(seed) + 1)
        robustness_df = runner.robustness_test(learner, eval_seeds=[int(seed) + i for i in range(2, 7)])

    st.session_state.results = {
        "train_df": train_df,
        "history_rl": history_rl,
        "metrics_rl": metrics_rl,
        "comparison_df": comparison_df,
        "robustness_df": robustness_df,
        "live_delay": live_delay,
    }

results = st.session_state.results
if results is None:
    st.info("Set parameters in the sidebar and click Train + Run Dashboard.")
    st.stop()

train_df = results["train_df"]
history_rl = results["history_rl"]
metrics_rl = results["metrics_rl"]
comparison_df = results["comparison_df"]
robustness_df = results["robustness_df"]
delay = results["live_delay"]

st.subheader("Training Overview")
col1, col2 = st.columns([1.2, 1])
with col1:
    fig_train = go.Figure()
    fig_train.add_trace(go.Scatter(x=train_df["episode"], y=train_df["episode_reward"], mode="lines", name="Episode reward"))
    fig_train.add_trace(go.Scatter(x=train_df["episode"], y=train_df["final_portfolio_value"], mode="lines", name="Final portfolio"))
    fig_train.update_layout(height=380, title="Q-learning training progress", xaxis_title="Episode")
    st.plotly_chart(fig_train, use_container_width=True)
with col2:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Final value", f"${metrics_rl.final_portfolio_value:,.2f}")
    m2.metric("Total return", f"{metrics_rl.total_return * 100:.2f}%")
    m3.metric("Max drawdown", f"{metrics_rl.max_drawdown * 100:.2f}%")
    m4.metric("Trades", f"{metrics_rl.number_of_trades}")
    m5, m6, m7 = st.columns(3)
    m5.metric("Turnover", f"{metrics_rl.turnover:.2f}")
    m6.metric("Cumulative reward", f"{metrics_rl.cumulative_reward:.2f}")
    m7.metric("Sharpe-like", f"{metrics_rl.sharpe_like:.2f}")
    st.dataframe(comparison_df.round(4), use_container_width=True)

st.subheader("Live Simulation")
left, right = st.columns([1.4, 1])
with left:
    price_placeholder = st.empty()
with right:
    table_placeholder = st.empty()
    status_placeholder = st.empty()

history_live = history_rl.copy()
history_live["buy_marker"] = np.where(history_live["action_label"].str.contains("Buy"), history_live["price"], np.nan)
history_live["sell_marker"] = np.where(history_live["action_label"].str.contains("Sell"), history_live["price"], np.nan)

playback_len = st.slider("Playback steps", 20, len(history_live), min(len(history_live), 150), step=10)

for i in range(1, playback_len + 1):
    live = history_live.iloc[:i]
    fig_live = go.Figure()
    fig_live.add_trace(go.Scatter(x=live["step"], y=live["price"], mode="lines", name="Price"))
    fig_live.add_trace(go.Scatter(x=live["step"], y=live["buy_marker"], mode="markers", name="Buy", marker=dict(symbol="triangle-up", size=10, color="green")))
    fig_live.add_trace(go.Scatter(x=live["step"], y=live["sell_marker"], mode="markers", name="Sell", marker=dict(symbol="triangle-down", size=10, color="red")))
    fig_live.update_layout(title="Live trading simulation", xaxis_title="Step", yaxis_title="Price", height=440)
    price_placeholder.plotly_chart(fig_live, use_container_width=True)

    latest = live.iloc[-1]
    table_placeholder.dataframe(pd.DataFrame({
        "Metric": ["Step", "Action", "Regime", "Position", "Portfolio value", "Cost", "Drawdown", "Reward"],
        "Value": [
            int(latest["step"]), latest["action_label"], latest["regime_label"], f"{latest['position']:.2f}",
            f"${latest['portfolio_value']:,.2f}", f"${latest['cost']:.2f}",
            f"{latest['drawdown'] * 100:.2f}%", f"{latest['reward']:.3f}"
        ]
    }), use_container_width=True, hide_index=True)
    status_placeholder.progress(min(i / playback_len, 1.0), text=f"Playback progress: {i}/{playback_len}")
    time.sleep(delay)

st.subheader("Portfolio Value vs Baselines")
fig_compare = go.Figure()
for _, row in comparison_df.iterrows():
    fig_compare.add_bar(name=row["policy"], x=[row["policy"]], y=[row["final_portfolio_value"]])
fig_compare.update_layout(height=380, yaxis_title="Final portfolio value")
st.plotly_chart(fig_compare, use_container_width=True)

st.subheader("Robustness Test")
st.dataframe(robustness_df.round(4), use_container_width=True)

csv1 = train_df.to_csv(index=False).encode("utf-8")
csv2 = history_rl.to_csv(index=False).encode("utf-8")
csv3 = comparison_df.to_csv(index=False).encode("utf-8")
c1, c2, c3 = st.columns(3)
c1.download_button("Download training log CSV", csv1, "training_log.csv", "text/csv")
c2.download_button("Download simulation history CSV", csv2, "simulation_history.csv", "text/csv")
c3.download_button("Download baseline comparison CSV", csv3, "baseline_comparison.csv", "text/csv")
