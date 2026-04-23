# Risk-Aware Tabular Q-Learning for Stock Trading

**Project Report — Reinforcement Learning Programming**

**Group 2**

| Name | Student ID |
|------|------------|
| Jose George | 9082825 |
| Rohit Krishnamurthy Iyer | 8993045 |
| Andrew Silveira | 5077086 |

**April 23, 2026**

---

# Risk-Aware Tabular Q-Learning for Single-Asset Trading

Files:
- `trading_rl_core.py` — core simulator, Q-learning, baselines, metrics
- `trading_rl_dashboard.py` — live Streamlit dashboard

## Install
```bash
pip install streamlit plotly pandas numpy
```

## Run dashboard
```bash
streamlit run trading_rl_dashboard.py
```

## Run NVIDIA historical dashboard
```bash
streamlit run trading_rl_nvda_dashboard.py
```

---

## Conclusions & Findings

### Key Findings

**Synthetic Market Performance**

The Q-learning agent achieved a **+12.31% return** on the synthetic evaluation market, outperforming all baselines:

| Strategy | Return | Max Drawdown | Sharpe |
|----------|--------|-------------|--------|
| Q-Learning | +12.31% | 12.12% | 0.64 |
| Buy & Hold | −11.15% | 39.80% | −0.15 |
| Random | −8.58% | 18.93% | −0.35 |
| Moving Average | +6.03% | 7.35% | 0.60 |

The penalty-shaped reward function successfully constrained downside risk — the agent reduced maximum drawdown by **~70%** compared to buy-and-hold (12.12% vs 39.80%).

**Robustness Across Seeds**

Across 10 random market seeds, the agent produced a mean return of **+0.39%** with a mean max drawdown of **8.98%**, demonstrating consistent generalization to unseen synthetic market paths.

**NVDA Historical Backtest**

On 251 real trading days of NVDA data, the agent underperformed buy-and-hold (−7.08% vs +89.08%), reflecting the **domain shift** between synthetic training environments and live market dynamics (fat tails, news events, microstructure noise). However, the agent maintained tighter risk control with a 12.15% max drawdown versus 20.22% for buy-and-hold.

**Learned Policy**

The Q-table populated 153 of 243 possible states and exhibited regime-aware behavior: favoring **Buy Large** in bull/up-trend states and **Sell All** in bear/down-trend states, confirming the agent learned economically meaningful patterns.

### Conclusions

1. **Tabular Q-learning can learn viable trading policies** on synthetic markets, outperforming passive baselines in both return and risk-adjusted metrics when the reward function explicitly penalizes drawdown and transaction costs.

2. **Risk-shaping via reward engineering works**: the drawdown penalty $\lambda_{dd} \cdot DD_t$ was the primary driver of the agent's capital-preservation behavior, demonstrating that reward design is at least as important as algorithm choice in financial RL.

3. **The synthetic-to-real transfer gap remains the central challenge**: the agent's strong synthetic performance did not transfer to NVDA's 2024–2025 bull market, highlighting that training distribution coverage is critical for real-world deployment.

4. **Coarse state discretization limits expressiveness**: the 3-bin discretization forces the agent to treat qualitatively different market conditions as identical states, which is a fundamental bottleneck that deep RL methods (DQN, PPO) are better positioned to overcome.

5. **The framework is a sound foundation for extension**: the modular design (simulator → agent → evaluator → dashboard) is well-structured for upgrading to continuous state spaces, multi-asset portfolios, and real-time data feeds.

### Recommendations

- Replace the Q-table with a **Deep Q-Network (DQN)** to eliminate discretization loss and handle continuous features.
- Apply **domain randomization** during training (wider drift/volatility ranges, fat-tail shocks) to reduce the sim-to-real gap.
- Use **Bayesian optimization** to systematically tune reward penalty weights $(\lambda_{dd}, \lambda_{tc})$.
- Extend backtesting to **multi-year NVDA data** (2018–2026) covering diverse market regimes for more conclusive validation.

---

*Project completed April 2026 — CSCN8020 Reinforcement Learning Programming*
