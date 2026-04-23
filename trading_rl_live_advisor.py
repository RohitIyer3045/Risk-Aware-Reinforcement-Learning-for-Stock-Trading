#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Live RL Trading Advisor — step-by-step trading signals from a Q-learning agent."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from trading_rl_core import (
    Action,
    ACTION_LABELS,
    CostConfig,
    QLearningConfig,
    REGIME_LABELS,
    RewardConfig,
    TradingEnvironment,
    TradingProjectRunner,
    buy_and_hold_curve,
    load_historical_market,
)

# ── Helpers ──────────────────────────────────────────────────────────────────

POSITION_LABELS = {0: "None / Minimal", 1: "Partial", 2: "Heavy"}
TREND_LABELS = {0: "Downtrend", 1: "Neutral", 2: "Uptrend"}
VOL_LABELS = {0: "Low", 1: "Medium", 2: "High"}
DRAWDOWN_LABELS = {0: "Negligible", 1: "Moderate", 2: "Severe"}

ACTION_STYLE = {
    Action.HOLD: ("●  HOLD", "#6b7280", "#f3f4f6", "⏸️"),
    Action.BUY_SMALL: ("▲  BUY SMALL (+25 %)", "#15803d", "#dcfce7", "🟢"),
    Action.BUY_LARGE: ("▲▲  BUY LARGE (+50 %)", "#166534", "#bbf7d0", "🟢"),
    Action.SELL_SMALL: ("▼  SELL SMALL (−25 %)", "#b91c1c", "#fee2e2", "🔴"),
    Action.SELL_ALL: ("▼▼  SELL ALL → 0 %", "#991b1b", "#fecaca", "🔴"),
}


def _action_banner_html(action: int) -> str:
    label, fg, bg, icon = ACTION_STYLE[Action(action)]
    return (
        f'<div style="background:{bg};border-left:6px solid {fg};'
        f'padding:18px 24px;border-radius:8px;margin:4px 0 12px 0;">'
        f'<span style="font-size:2rem;font-weight:800;color:{fg};">'
        f'{icon} {label}</span></div>'
    )


def _qvalue_chart(q_values: np.ndarray, chosen: int) -> go.Figure:
    actions = [ACTION_LABELS[Action(i)] for i in range(5)]
    colors = ["#15803d" if i == chosen else "#d1d5db" for i in range(5)]
    fig = go.Figure(go.Bar(
        y=actions,
        x=q_values,
        orientation="h",
        marker_color=colors,
        text=[f"{v:+.3f}" for v in q_values],
        textposition="outside",
    ))
    fig.update_layout(
        height=200,
        margin=dict(l=0, r=30, t=10, b=10),
        xaxis_title="Q-Value",
        yaxis=dict(autorange="reversed"),
        bargap=0.35,
    )
    return fig


def _price_chart(history: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=history["date"], y=history["price"],
        mode="lines", name="NVDA Price",
        line=dict(color="#1f2937", width=2),
    ))
    buys = history[history["action_label"].str.contains("Buy")]
    sells = history[history["action_label"].str.contains("Sell")]
    if not buys.empty:
        fig.add_trace(go.Scatter(
            x=buys["date"], y=buys["price"],
            mode="markers", name="Buy",
            marker=dict(symbol="triangle-up", size=10, color="#15803d"),
        ))
    if not sells.empty:
        fig.add_trace(go.Scatter(
            x=sells["date"], y=sells["price"],
            mode="markers", name="Sell",
            marker=dict(symbol="triangle-down", size=10, color="#b91c1c"),
        ))
    fig.update_layout(
        height=370, xaxis_title="Date",
        yaxis_title="Price ($)", yaxis_tickprefix="$", yaxis_tickformat=",.2f",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=0, r=10, t=30, b=0),
    )
    return fig


def _portfolio_chart(history: pd.DataFrame, init_cash: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=history["date"], y=history["portfolio_value"],
        mode="lines", name="Portfolio",
        line=dict(color="#0f766e", width=2.5),
        fill="tozeroy", fillcolor="rgba(15,118,110,0.08)",
    ))
    fig.add_hline(
        y=init_cash, line_dash="dash", line_color="grey", opacity=0.5,
        annotation_text=f"Initial ${init_cash:,.0f}", annotation_position="bottom left",
    )
    fig.update_layout(
        height=370, xaxis_title="Date",
        yaxis_title="Value ($)", yaxis_tickprefix="$", yaxis_tickformat=",.0f",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=0, r=10, t=30, b=0),
    )
    return fig


# ── Page config ──────────────────────────────────────────────────────────────

def find_default_csv() -> str:
    matches = sorted(Path.cwd().glob("*NVDA*.csv"))
    return matches[0].name if matches else ""


DEFAULT_CSV = find_default_csv()

st.set_page_config(page_title="Live RL Trading Advisor", layout="wide")
st.title("Live RL Trading Advisor")
st.caption(
    "A Q-learning agent trained on historical data steps through unseen market days "
    "one at a time, giving you a **real-time BUY / SELL / HOLD recommendation** "
    "with its confidence level at each step."
)

# ── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("Setup")
    csv_name = st.text_input("Historical CSV file", value=DEFAULT_CSV)
    initial_investment = st.number_input(
        "Initial investment ($)", min_value=100.0, value=1000.0, step=100.0,
    )
    train_fraction = st.slider(
        "Training fraction", min_value=0.20, max_value=0.80, value=0.25, step=0.05,
        help="Portion of historical data used for training. The rest becomes the live simulation.",
    )

    st.markdown("---")
    st.subheader("Hyperparameters")
    train_episodes = st.slider("Training episodes", 200, 1200, 800, step=100)
    alpha = st.slider("Learning rate (α)", 0.01, 0.30, 0.15, step=0.01)
    gamma = st.slider("Discount factor (γ)", 0.80, 0.99, 0.97, step=0.01)
    epsilon_init = st.slider("Initial ε", 0.10, 1.00, 1.00, step=0.05)
    epsilon_decay = st.slider("ε decay", 0.900, 0.999, 0.997, step=0.001)
    epsilon_min = st.slider("ε min", 0.01, 0.20, 0.05, step=0.01)

    st.markdown("---")
    st.subheader("Transaction Costs")
    commission = st.slider("Commission", 0.0000, 0.0050, 0.0005, step=0.0001, format="%.4f")
    spread = st.slider("Spread", 0.0000, 0.0050, 0.0002, step=0.0001, format="%.4f")
    slippage = st.slider("Slippage", 0.0000, 0.0100, 0.0000, step=0.0005, format="%.4f")

    st.markdown("---")
    st.subheader("Reward Penalties")
    drawdown_penalty = st.slider("Drawdown", 0.0, 1.0, 0.0, step=0.05)
    turnover_penalty = st.slider("Turnover", 0.0, 0.2, 0.0, step=0.01)
    exposure_penalty = st.slider("Exposure", 0.0, 0.2, 0.0, step=0.01)
    inventory_penalty = st.slider("Inventory", 0.0, 0.2, 0.0, step=0.01)

    st.markdown("---")
    st.subheader("Playback")
    playback_speed = st.slider(
        "Speed (sec / step)", 0.05, 2.0, 0.30, step=0.05,
        help="Delay between steps in auto-play mode.",
    )
    seed = st.number_input("Seed", value=42, step=1)

    train_button = st.button("Train Agent", type="primary")

# ── Session state defaults ───────────────────────────────────────────────────

for key, default in [
    ("trained", False),
    ("learner", None),
    ("runner", None),
    ("training_df", None),
    ("test_df", None),
    ("train_df", None),
    ("init_cash", 1000.0),
    ("env", None),
    ("step_idx", 0),
    ("history", []),
    ("done", False),
    ("last_info", None),
    ("last_action", 0),
    ("last_qvals", None),
    ("last_state", None),
    ("autoplay_running", False),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── Training ─────────────────────────────────────────────────────────────────

if train_button:
    csv_path = Path(csv_name)
    if not csv_path.is_absolute():
        csv_path = Path.cwd() / csv_path
    if not csv_path.exists():
        st.error(f"CSV file not found: {csv_path}")
        st.stop()

    runner = TradingProjectRunner(
        cost_cfg=CostConfig(commission, spread, slippage),
        reward_cfg=RewardConfig(drawdown_penalty, turnover_penalty, exposure_penalty, inventory_penalty),
        q_cfg=QLearningConfig(alpha, gamma, epsilon_init, epsilon_decay, epsilon_min, train_episodes),
    )

    market_df = load_historical_market(str(csv_path))
    split_idx = max(30, min(len(market_df) - 20, int(len(market_df) * train_fraction)))
    train_df = market_df.iloc[:split_idx].reset_index(drop=True)
    test_df = market_df.iloc[split_idx:].reset_index(drop=True)
    train_df["step"] = np.arange(len(train_df))
    test_df["step"] = np.arange(len(test_df))

    with st.spinner(f"Training on {len(train_df)} days of historical data ({train_episodes} episodes)…"):
        learner, training_df = runner.train_on_market_history(
            train_df, init_cash=float(initial_investment), train_seed=int(seed),
        )

    env = runner.make_env_from_market(test_df, init_cash=float(initial_investment))
    env.reset()

    # Store everything in session
    st.session_state.update(
        trained=True,
        learner=learner,
        runner=runner,
        training_df=training_df,
        train_df=train_df,
        test_df=test_df,
        init_cash=float(initial_investment),
        env=env,
        step_idx=0,
        history=[],
        done=False,
        last_info=None,
        last_action=0,
        last_qvals=np.zeros(5),
        last_state=env._get_state(),
        autoplay_running=False,
    )
    st.rerun()

# ── Gate: must be trained ────────────────────────────────────────────────────

if not st.session_state.trained:
    st.info("Configure settings in the sidebar and click **Train Agent** to begin.")
    st.stop()

# Shorthand aliases
learner = st.session_state.learner
env: TradingEnvironment = st.session_state.env
test_df = st.session_state.test_df
init_cash = st.session_state.init_cash
total_steps = len(test_df) - 2  # env runs from 0 to max_steps-1

# ── Training summary (collapsed) ────────────────────────────────────────────

with st.expander("Training Summary", expanded=False):
    t_df = st.session_state.training_df
    tcol1, tcol2 = st.columns([1.3, 1])
    with tcol1:
        fig_t = go.Figure()
        fig_t.add_trace(go.Scatter(
            x=t_df["episode"], y=t_df["episode_reward"],
            mode="lines", name="Episode Reward", line=dict(color="#2563eb"),
        ))
        fig_t.add_trace(go.Scatter(
            x=t_df["episode"], y=t_df["final_portfolio_value"],
            mode="lines", name="Final Portfolio ($)", line=dict(color="#dc2626"),
        ))
        fig_t.update_layout(
            title="Training Progress", height=320, xaxis_title="Episode",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_t, use_container_width=True)
    with tcol2:
        st.markdown(
            f"**Training data:** {st.session_state.train_df['date'].iloc[0].date()} → "
            f"{st.session_state.train_df['date'].iloc[-1].date()}  \n"
            f"**Days trained on:** {len(st.session_state.train_df)}  \n"
            f"**Episodes:** {len(t_df)}  \n"
            f"**Q-table states learned:** {len(learner.q_table)}  \n\n"
            f"**Evaluation data:** {test_df['date'].iloc[0].date()} → "
            f"{test_df['date'].iloc[-1].date()}  \n"
            f"**Days to simulate:** {total_steps}"
        )

st.markdown("---")

# ── Playback controls ────────────────────────────────────────────────────────

ctrl_cols = st.columns([1, 1, 1, 3])
with ctrl_cols[0]:
    auto_play = st.button("▶  Auto-Play", type="primary", disabled=st.session_state.done)
with ctrl_cols[1]:
    next_step = st.button("Next Day →", disabled=st.session_state.done)
with ctrl_cols[2]:
    reset = st.button("↺  Reset")
with ctrl_cols[3]:
    progress_text = (
        f"Day **{st.session_state.step_idx}** / {total_steps}"
        if not st.session_state.done
        else "Simulation complete ✓"
    )
    st.markdown(progress_text)

if reset:
    env.reset()
    st.session_state.update(
        step_idx=0, history=[], done=False, last_info=None,
        last_action=0, last_qvals=np.zeros(5),
        last_state=env._get_state(), autoplay_running=False,
    )
    st.rerun()

# ── Step function ────────────────────────────────────────────────────────────


def advance_one_step():
    """Advance the environment by one day and store results in session state."""
    state = env._get_state()
    learner._ensure_state(state)
    q_vals = learner.q_table[state].copy()
    action = learner.greedy_action(state)
    next_state, reward, done, info = env.step(action)

    st.session_state.step_idx += 1
    st.session_state.history.append(info)
    st.session_state.done = done
    st.session_state.last_info = info
    st.session_state.last_action = action
    st.session_state.last_qvals = q_vals
    st.session_state.last_state = state


# ── Manual step ──────────────────────────────────────────────────────────────

if next_step and not st.session_state.done:
    advance_one_step()
    st.rerun()

# ── Auto-play loop ───────────────────────────────────────────────────────────

if auto_play and not st.session_state.done:
    # Create persistent placeholder containers for the live loop
    banner_ph = st.empty()
    metrics_ph = st.empty()
    qval_ph = st.empty()
    charts_ph = st.empty()
    bottom_ph = st.empty()
    progress_ph = st.empty()

    while not st.session_state.done:
        advance_one_step()
        idx = st.session_state.step_idx
        info = st.session_state.last_info
        action = st.session_state.last_action
        q_vals = st.session_state.last_qvals
        state = st.session_state.last_state
        hist_df = pd.DataFrame(st.session_state.history)

        # -- Banner
        banner_ph.markdown(_action_banner_html(action), unsafe_allow_html=True)

        # -- Metrics row
        with metrics_ph.container():
            mc = st.columns(5)
            date_str = info["date"].strftime("%Y-%m-%d") if hasattr(info["date"], "strftime") else str(info["date"])
            mc[0].metric("Date", date_str)
            mc[1].metric("NVDA Price", f"${info['price']:,.2f}")
            mc[2].metric("Portfolio Value", f"${info['portfolio_value']:,.2f}")
            pnl = info["portfolio_value"] - init_cash
            mc[3].metric("Total P&L", f"${pnl:,.2f}", f"{pnl / init_cash * 100:+.2f}%")
            mc[4].metric("Position", f"{info['position'] * 100:.0f}%")

        # -- Q-value chart
        qval_ph.plotly_chart(_qvalue_chart(q_vals, action), use_container_width=True)

        # -- Charts
        with charts_ph.container():
            ch1, ch2 = st.columns(2)
            with ch1:
                st.plotly_chart(_price_chart(hist_df), use_container_width=True)
            with ch2:
                st.plotly_chart(_portfolio_chart(hist_df, init_cash), use_container_width=True)

        # -- Bottom: state + trade log
        with bottom_ph.container():
            bl, br = st.columns(2)
            with bl:
                st.markdown("**Agent State (Discretized)**")
                st.dataframe(pd.DataFrame({
                    "Dimension": ["Position", "Trend", "Volatility", "Regime", "Drawdown"],
                    "Bucket": list(state),
                    "Interpretation": [
                        POSITION_LABELS.get(state[0], "?"),
                        TREND_LABELS.get(state[1], "?"),
                        VOL_LABELS.get(state[2], "?"),
                        REGIME_LABELS.get(state[3], "?"),
                        DRAWDOWN_LABELS.get(state[4], "?"),
                    ],
                }), use_container_width=True, hide_index=True)
            with br:
                st.markdown("**Trade Log** (most recent first)")
                log_df = hist_df[["date", "action_label", "price", "position", "portfolio_value", "reward"]].copy()
                log_df.columns = ["Date", "Action", "Price ($)", "Position", "Portfolio ($)", "Reward"]
                st.dataframe(
                    log_df.iloc[::-1].head(20).round(
                        {"Price ($)": 2, "Position": 2, "Portfolio ($)": 2, "Reward": 3}
                    ),
                    use_container_width=True, hide_index=True,
                )

        # -- Progress
        progress_ph.progress(
            min(idx / total_steps, 1.0),
            text=f"Day {idx} / {total_steps}",
        )

        time.sleep(playback_speed)

    st.rerun()

# ── Static display (after manual steps or completed auto-play) ───────────────

hist_list = st.session_state.history
if not hist_list:
    st.info("Click **▶ Auto-Play** to watch the agent trade day-by-day, or **Next Day →** to step manually.")
    st.stop()

hist_df = pd.DataFrame(hist_list)
info = st.session_state.last_info
action = st.session_state.last_action
q_vals = st.session_state.last_qvals
state = st.session_state.last_state

# Action banner
st.markdown(_action_banner_html(action), unsafe_allow_html=True)

# Metrics row
mc = st.columns(5)
date_str = info["date"].strftime("%Y-%m-%d") if hasattr(info["date"], "strftime") else str(info["date"])
mc[0].metric("Date", date_str)
mc[1].metric("NVDA Price", f"${info['price']:,.2f}")
mc[2].metric("Portfolio Value", f"${info['portfolio_value']:,.2f}")
pnl = info["portfolio_value"] - init_cash
mc[3].metric("Total P&L", f"${pnl:,.2f}", f"{pnl / init_cash * 100:+.2f}%")
mc[4].metric("Position", f"{info['position'] * 100:.0f}%")

# Q-value chart
st.markdown("**Agent Confidence — Q-Values for Each Action**")
st.plotly_chart(_qvalue_chart(q_vals, action), use_container_width=True)

# Charts row
ch1, ch2 = st.columns(2)
with ch1:
    st.markdown("**NVDA Price with Trade Signals**")
    st.plotly_chart(_price_chart(hist_df), use_container_width=True)
with ch2:
    st.markdown("**Portfolio Value**")
    st.plotly_chart(_portfolio_chart(hist_df, init_cash), use_container_width=True)

# Bottom row: state + trade log
bl, br = st.columns(2)
with bl:
    st.markdown("**Agent State (Discretized)**")
    st.dataframe(pd.DataFrame({
        "Dimension": ["Position", "Trend", "Volatility", "Regime", "Drawdown"],
        "Bucket": list(state),
        "Interpretation": [
            POSITION_LABELS.get(state[0], "?"),
            TREND_LABELS.get(state[1], "?"),
            VOL_LABELS.get(state[2], "?"),
            REGIME_LABELS.get(state[3], "?"),
            DRAWDOWN_LABELS.get(state[4], "?"),
        ],
    }), use_container_width=True, hide_index=True)
with br:
    st.markdown("**Trade Log** (most recent first)")
    log_df = hist_df[["date", "action_label", "price", "position", "portfolio_value", "reward"]].copy()
    log_df.columns = ["Date", "Action", "Price ($)", "Position", "Portfolio ($)", "Reward"]
    st.dataframe(
        log_df.iloc[::-1].head(20).round(
            {"Price ($)": 2, "Position": 2, "Portfolio ($)": 2, "Reward": 3}
        ),
        use_container_width=True, hide_index=True,
    )

# ── End-of-simulation summary ────────────────────────────────────────────────

if st.session_state.done:
    st.markdown("---")
    st.subheader("Simulation Complete — Final Results")

    rl_final = info["portfolio_value"]
    rl_return = (rl_final / init_cash - 1) * 100
    rl_trades = int((hist_df["trade_abs"] > 0).sum())
    rl_max_dd = hist_df["drawdown"].max() * 100

    hold_curve = buy_and_hold_curve(test_df, init_cash=init_cash)
    hold_final = float(hold_curve["portfolio_value"].iloc[-1])
    hold_return = (hold_final / init_cash - 1) * 100
    hold_max_dd = float(hold_curve["drawdown"].max()) * 100

    delta = rl_final - hold_final

    sc = st.columns(4)
    sc[0].metric("RL Agent — Final Value", f"${rl_final:,.2f}", f"{rl_return:+.2f}% return")
    sc[1].metric("Buy & Hold — Final Value", f"${hold_final:,.2f}", f"{hold_return:+.2f}% return")
    sc[2].metric(
        "Agent Advantage",
        f"${delta:,.2f}",
        f"{'+'if delta >= 0 else ''}{delta / max(hold_final, 1e-9) * 100:.2f}% vs B&H",
        delta_color="normal",
    )
    sc[3].metric("Total RL Trades", str(rl_trades), f"Max drawdown {rl_max_dd:.2f}%", delta_color="off")

    # Overlay chart
    st.markdown("**Growth Comparison — RL Agent vs. Buy & Hold**")
    fig_cmp = go.Figure()
    fig_cmp.add_trace(go.Scatter(
        x=hist_df["date"], y=hist_df["portfolio_value"],
        mode="lines", name="Q-Learning (RL)", line=dict(color="#0f766e", width=3),
    ))
    fig_cmp.add_trace(go.Scatter(
        x=hold_curve["date"], y=hold_curve["portfolio_value"],
        mode="lines", name="Buy & Hold", line=dict(color="#b45309", width=3),
    ))
    fig_cmp.add_hline(y=init_cash, line_dash="dash", line_color="grey", opacity=0.5)
    fig_cmp.update_layout(
        height=420, xaxis_title="Date",
        yaxis_title="Portfolio Value ($)", yaxis_tickprefix="$", yaxis_tickformat=",.0f",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_cmp, use_container_width=True)

    # Export
    st.markdown("---")
    st.subheader("Export")
    dl1, dl2 = st.columns(2)
    dl1.download_button(
        "Trade History (CSV)",
        hist_df.to_csv(index=False).encode("utf-8"),
        "rl_live_trade_history.csv", "text/csv",
        help="Full step-by-step trade log from the live simulation.",
    )
    dl2.download_button(
        "Training Log (CSV)",
        st.session_state.training_df.to_csv(index=False).encode("utf-8"),
        "rl_training_log.csv", "text/csv",
        help="Episode-level metrics from the training phase.",
    )
