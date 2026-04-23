# Risk-Aware Tabular Q-Learning for Stock Trading — Project Report

**CSCN8020: Reinforcement Learning Programming**
Jose George (9082825) · Rohit Krishnamurthy Iyer (8993045) · Andrew Silveira (5077086)

---

## 1. Objective

This project investigates whether a tabular Q-learning agent trained on a regime-switching synthetic market can learn a position-sizing policy that outperforms passive baselines (buy-and-hold, random trading, moving-average crossover) while managing downside risk through a penalty-shaped reward function.

## 2. Methodology

| Component | Design |
|-----------|--------|
| **State Space** | 5D discrete tuple: (position, trend, volatility, regime, drawdown) × 3 bins = 243 states |
| **Action Space** | Hold, Buy Small (+0.25), Buy Large (+0.50), Sell Small (−0.25), Sell All (→ 0) |
| **Reward** | $r_t = \Delta V_t - \lambda_{tc} \cdot TC_t - \lambda_{dd} \cdot DD_t$ — PnL minus cost & drawdown penalties |
| **Training** | 500 episodes on diverse synthetic markets; $\alpha = 0.20$, $\gamma = 0.97$, $\varepsilon$-decay 0.992 → 0.05 |
| **Market Simulator** | Regime-switching GBM (Bull +0.40%, Bear −0.05%, Sideways +0.05% daily drift) with shocks |

## 3. Key Results

### Synthetic Market Evaluation (seed = 7)

| Strategy | Final Value | Return | Max Drawdown | Trades | Sharpe |
|----------|------------|--------|-------------|--------|--------|
| **Q-Learning** | **$11,231** | **+12.31%** | **12.12%** | 130 | **0.64** |
| Buy & Hold | $8,885 | −11.15% | 39.80% | 6 | −0.15 |
| Random | $9,142 | −8.58% | 18.93% | 218 | −0.35 |
| Moving Average | $10,603 | +6.03% | 7.35% | 126 | 0.60 |

The Q-learning agent achieves the highest return (+12.31%) while constraining drawdown to 12.12% — a 70% reduction versus buy-and-hold (39.80%).

### Robustness Test (10 random seeds)

Mean final value: **$10,039** (±$937) · Mean return: **+0.39%** · Mean max drawdown: **8.98%** · Trades per seed: 111–161

The agent generalizes across unseen market paths, consistently trading actively rather than defaulting to a degenerate hold-cash policy.

### NVDA Historical Backtest (251 trading days)

| Strategy | Final Value | Return | Max Drawdown | Trades |
|----------|------------|--------|-------------|--------|
| Q-Learning (RL) | $9,292 | −7.08% | 12.15% | 169 |
| Buy & Hold | $18,908 | +89.08% | 20.22% | 1 |

The agent underperforms buy-and-hold on NVDA's strong bull run, reflecting the **domain shift** between synthetic training data and real market dynamics. However, it maintains tighter risk control (12.15% vs 20.22% max drawdown).

### Learned Policy (Q-Table Analysis)

The agent populates 153 of 243 possible states and exhibits regime-aware behavior: **Buy Large** in Bull/up-trend states, **Sell All** in Bear/down-trend states, with position-dependent nuance at different drawdown levels.

## 4. Limitations

- **Coarse discretization** (3 bins per feature) discards fine-grained market signals
- **Synthetic-to-real gap**: the simulator lacks fat tails, news shocks, order-book microstructure, and intraday dynamics present in real markets
- **Single-asset scope**: no portfolio diversification or cross-asset correlation modeling
- **Fixed penalty weights**: the reward coefficients were hand-tuned rather than systematically optimized

## 5. Recommendations for Further Improvement

1. **Deep Q-Networks (DQN)**: Replace the Q-table with a neural network to handle continuous state features, eliminate discretization loss, and leverage GPU acceleration for faster training.
2. **Prioritized Experience Replay**: Store and re-sample rare but high-impact transitions (e.g., regime switches, market shocks) to improve sample efficiency.
3. **Domain Randomization**: Widen synthetic market parameter distributions during training to reduce the sim-to-real transfer gap observed in the NVDA backtest.
4. **Automated Penalty Tuning**: Use grid search or Bayesian optimization over $(\lambda_{dd}, \lambda_{tc})$ to systematically map the return-risk Pareto frontier.
5. **Multi-Asset Extension**: Extend the framework to portfolio allocation across correlated assets, adding diversification as an implicit risk-reduction mechanism.
6. **Longer Historical Validation**: Backtest across multiple years covering bull, bear, and crisis regimes (e.g., 2018–2026 NVDA data) for more conclusive real-world evaluation.
7. **Transaction Cost Modeling**: Incorporate volume-dependent slippage and market-impact models for more realistic cost estimation.

---

*Generated from notebook `Trading_RL_Q_Learning.ipynb` — April 2026*
