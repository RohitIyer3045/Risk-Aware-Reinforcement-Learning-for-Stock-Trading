
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

from dataclasses import dataclass, asdict
from enum import IntEnum
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import math
import random
import numpy as np
import pandas as pd


class Action(IntEnum):
    HOLD = 0
    BUY_SMALL = 1
    BUY_LARGE = 2
    SELL_SMALL = 3
    SELL_ALL = 4


ACTION_LABELS = {
    Action.HOLD: "Hold",
    Action.BUY_SMALL: "Buy small",
    Action.BUY_LARGE: "Buy large",
    Action.SELL_SMALL: "Sell small",
    Action.SELL_ALL: "Sell all",
}

REGIME_LABELS = {0: "Bull", 1: "Bear", 2: "Sideways"}


@dataclass
class MarketConfig:
    episode_length: int = 300
    init_price: float = 100.0
    bull_drift: float = 0.0015
    bear_drift: float = -0.0015
    side_drift: float = 0.0001
    bull_vol: float = 0.010
    bear_vol: float = 0.013
    side_vol: float = 0.018
    shock_prob: float = 0.02
    shock_scale: float = 0.06
    switch_prob: float = 0.08
    regime_persistence_bias: float = 0.84


@dataclass
class CostConfig:
    commission_rate: float = 0.0010
    base_spread_rate: float = 0.0008
    slippage_scale: float = 0.0025


@dataclass
class RewardConfig:
    drawdown_penalty: float = 0.35
    turnover_penalty: float = 0.03
    exposure_penalty: float = 0.02
    inventory_penalty: float = 0.01


@dataclass
class QLearningConfig:
    alpha: float = 0.12
    gamma: float = 0.97
    epsilon_init: float = 1.0
    epsilon_decay: float = 0.994
    epsilon_min: float = 0.05
    episodes: int = 800


@dataclass
class TradingMetrics:
    final_portfolio_value: float
    total_return: float
    max_drawdown: float
    number_of_trades: int
    turnover: float
    cumulative_reward: float
    sharpe_like: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def infer_regime_proxy(trend: float, volatility: float) -> int:
    if trend > 0.02:
        return 0
    if trend < -0.02:
        return 1
    if volatility > 0.03:
        return 1
    return 2


def prepare_market_dataframe(
    raw_df: pd.DataFrame,
    price_col: str = "Close",
    date_col: str = "Date",
    volume_col: str = "Volume",
) -> pd.DataFrame:
    df = raw_df.copy()
    if date_col in df.columns:
        df["date"] = pd.to_datetime(df[date_col])
        df = df.sort_values("date")
    else:
        df["date"] = pd.RangeIndex(len(df))

    if volume_col in df.columns and df[volume_col].dtype == object:
        df[volume_col] = (
            df[volume_col]
            .astype(str)
            .str.replace(",", "", regex=False)
            .replace("", np.nan)
            .astype(float)
        )

    for column in ["Open", "High", "Low", "Close", price_col]:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    df["price"] = pd.to_numeric(df[price_col], errors="coerce")
    df = df.dropna(subset=["price"]).reset_index(drop=True)
    df["step"] = np.arange(len(df))
    df["log_return"] = np.log(df["price"]).diff().fillna(0.0)
    df["rolling_vol"] = df["log_return"].rolling(10, min_periods=1).std().fillna(0.0)
    df["rolling_trend"] = df["price"].pct_change(5).fillna(0.0)
    df["regime_proxy"] = [
        infer_regime_proxy(trend, vol)
        for trend, vol in zip(df["rolling_trend"], df["rolling_vol"])
    ]
    return df


def load_historical_market(csv_path: str | Path, price_col: str = "Close") -> pd.DataFrame:
    return prepare_market_dataframe(pd.read_csv(csv_path), price_col=price_col)


def buy_and_hold_curve(market_df: pd.DataFrame, init_cash: float = 1000.0) -> pd.DataFrame:
    price0 = float(market_df["price"].iloc[0])
    shares = init_cash / price0 if price0 > 0 else 0.0
    portfolio = shares * market_df["price"]
    out = pd.DataFrame({
        "date": market_df["date"],
        "step": market_df["step"],
        "price": market_df["price"],
        "portfolio_value": portfolio,
        "strategy": "buy_and_hold",
    })
    out["drawdown"] = (out["portfolio_value"].cummax() - out["portfolio_value"]) / out["portfolio_value"].cummax().replace(0.0, np.nan)
    out["drawdown"] = out["drawdown"].fillna(0.0)
    return out


class RegimeSwitchingMarket:
    def __init__(self, config: MarketConfig, seed: int = 42):
        self.config = config
        self.rng = np.random.default_rng(seed)

    def _sample_next_regime(self, current_regime: int) -> int:
        if self.rng.random() > self.config.switch_prob:
            return current_regime
        if self.rng.random() < self.config.regime_persistence_bias:
            return current_regime
        other = [r for r in (0, 1, 2) if r != current_regime]
        return int(self.rng.choice(other))

    def generate(self) -> pd.DataFrame:
        cfg = self.config
        prices = [cfg.init_price]
        returns = [0.0]
        regimes = [int(self.rng.choice([0, 1, 2], p=[0.4, 0.3, 0.3]))]
        vols = [cfg.bull_vol if regimes[0] == 0 else cfg.bear_vol if regimes[0] == 1 else cfg.side_vol]

        for _ in range(1, cfg.episode_length):
            regime = self._sample_next_regime(regimes[-1])
            regimes.append(regime)
            if regime == 0:
                mu, sigma = cfg.bull_drift, cfg.bull_vol
            elif regime == 1:
                mu, sigma = cfg.bear_drift, cfg.bear_vol
            else:
                mu, sigma = cfg.side_drift, cfg.side_vol
            shock = self.rng.normal(0.0, cfg.shock_scale) if self.rng.random() < cfg.shock_prob else 0.0
            ret = float(np.clip(self.rng.normal(mu, sigma) + shock, -0.25, 0.25))
            prices.append(max(1.0, prices[-1] * math.exp(ret)))
            returns.append(ret)
            vols.append(sigma)

        df = pd.DataFrame({
            "step": np.arange(cfg.episode_length),
            "price": np.array(prices, dtype=float),
            "log_return": np.array(returns, dtype=float),
            "true_regime": np.array(regimes, dtype=int),
            "base_vol": np.array(vols, dtype=float),
        })
        df["rolling_vol"] = df["log_return"].rolling(10, min_periods=1).std().fillna(0.0)
        df["rolling_trend"] = df["price"].pct_change(5).fillna(0.0)
        df["regime_proxy"] = [
            infer_regime_proxy(trend, vol)
            for trend, vol in zip(df["rolling_trend"], df["rolling_vol"])
        ]
        return df


class TradingEnvironment:
    def __init__(
        self,
        market_df: pd.DataFrame,
        cost_cfg: Optional[CostConfig] = None,
        reward_cfg: Optional[RewardConfig] = None,
        init_cash: float = 10000.0,
    ):
        self.market_df = market_df.reset_index(drop=True)
        self.cost_cfg = cost_cfg or CostConfig()
        self.reward_cfg = reward_cfg or RewardConfig()
        self.init_cash = init_cash
        self.max_steps = len(self.market_df)
        self.reset()

    def reset(self):
        self.t = 0
        self.cash = float(self.init_cash)
        self.position = 0.0
        self.shares = 0.0
        self.portfolio_value = float(self.init_cash)
        self.peak_value = float(self.init_cash)
        self.cumulative_reward = 0.0
        self.trade_count = 0
        self.turnover = 0.0
        self.history: List[Dict[str, Any]] = []
        return self._get_state()

    def current_price(self) -> float:
        return float(self.market_df.loc[self.t, "price"])

    def _portfolio_value(self, price: float) -> float:
        return float(self.cash + self.shares * price)

    def _drawdown(self, value: Optional[float] = None) -> float:
        val = self.portfolio_value if value is None else value
        if self.peak_value <= 0:
            return 0.0
        return max(0.0, (self.peak_value - val) / self.peak_value)

    def _bucket_trend(self) -> int:
        trend = float(self.market_df.loc[self.t, "rolling_trend"])
        if trend > 0.01:
            return 2
        if trend < -0.01:
            return 0
        return 1

    def _bucket_volatility(self) -> int:
        vol = float(self.market_df.loc[self.t, "rolling_vol"])
        if vol < 0.008:
            return 0
        if vol < 0.018:
            return 1
        return 2

    def _bucket_position(self) -> int:
        if self.position < 0.05:
            return 0
        if self.position < 0.5:
            return 1
        return 2

    def _bucket_drawdown(self) -> int:
        dd = self._drawdown()
        if dd < 0.03:
            return 0
        if dd < 0.08:
            return 1
        return 2

    def _regime_proxy(self) -> int:
        if "regime_proxy" in self.market_df.columns:
            return int(self.market_df.loc[self.t, "regime_proxy"])
        if "true_regime" in self.market_df.columns:
            return int(self.market_df.loc[self.t, "true_regime"])
        return 2

    def _get_state(self) -> Tuple[int, int, int, int, int]:
        return (
            self._bucket_position(),
            self._bucket_trend(),
            self._bucket_volatility(),
            self._regime_proxy(),
            self._bucket_drawdown(),
        )

    def _target_position_for_action(self, action: int) -> float:
        if action == Action.HOLD:
            return self.position
        if action == Action.BUY_SMALL:
            return min(1.0, self.position + 0.25)
        if action == Action.BUY_LARGE:
            return min(1.0, self.position + 0.50)
        if action == Action.SELL_SMALL:
            return max(0.0, self.position - 0.25)
        if action == Action.SELL_ALL:
            return 0.0
        raise ValueError(action)

    def _execute_rebalance(self, target_position: float, price: float, volatility: float):
        old_value = self._portfolio_value(price)
        target_position = float(np.clip(target_position, 0.0, 1.0))
        target_notional = target_position * old_value
        current_notional = self.shares * price
        trade_notional = target_notional - current_notional

        if abs(trade_notional) < 1e-9:
            self.position = target_position
            return 0.0, 0.0

        trade_abs = abs(trade_notional)
        commission = trade_abs * self.cost_cfg.commission_rate
        spread = trade_abs * self.cost_cfg.base_spread_rate
        slippage = trade_abs * (self.cost_cfg.slippage_scale * max(volatility, 1e-6) * 50)
        total_cost = commission + spread + slippage

        self.cash -= trade_notional
        self.cash -= total_cost
        self.shares += trade_notional / price
        self.trade_count += 1
        self.turnover += trade_abs / max(old_value, 1e-9)
        self.position = target_position
        return total_cost, trade_abs

    def step(self, action: int):
        price = self.current_price()
        volatility = float(self.market_df.loc[self.t, "rolling_vol"])
        old_value = self._portfolio_value(price)
        target_position = self._target_position_for_action(action)
        total_cost, trade_abs = self._execute_rebalance(target_position, price, volatility)

        self.t += 1
        done = self.t >= self.max_steps - 1
        next_price = self.current_price()
        new_value = self._portfolio_value(next_price)
        self.portfolio_value = new_value
        self.peak_value = max(self.peak_value, new_value)

        value_change = new_value - old_value
        drawdown_pen = self.reward_cfg.drawdown_penalty * self._drawdown(new_value) * 100.0
        turnover_pen = self.reward_cfg.turnover_penalty * trade_abs / max(old_value, 1e-9) * 100.0
        exposure_pen = self.reward_cfg.exposure_penalty * (self.position ** 2)
        inventory_pen = self.reward_cfg.inventory_penalty * self.position

        reward = (
            value_change / self.init_cash * 100.0
            - total_cost / self.init_cash * 100.0
            - drawdown_pen
            - turnover_pen
            - exposure_pen
            - inventory_pen
        )
        self.cumulative_reward += reward
        regime_value = self._regime_proxy()

        info = {
            "step": self.t,
            "date": self.market_df.loc[self.t, "date"] if "date" in self.market_df.columns else self.t,
            "price": next_price,
            "old_value": old_value,
            "new_value": new_value,
            "portfolio_value": new_value,
            "cash": self.cash,
            "shares": self.shares,
            "position": self.position,
            "action": int(action),
            "action_label": ACTION_LABELS[Action(action)],
            "true_regime": regime_value,
            "regime_label": REGIME_LABELS[regime_value],
            "cost": total_cost,
            "trade_abs": trade_abs,
            "value_change": value_change,
            "drawdown": self._drawdown(new_value),
            "reward": reward,
        }
        self.history.append(info)
        return self._get_state(), float(reward), bool(done), info

    def run_policy(self, policy_fn, reset: bool = True) -> pd.DataFrame:
        if reset:
            self.reset()
        done = False
        state = self._get_state()
        while not done:
            action = int(policy_fn(state, self))
            state, _, done, _ = self.step(action)
        return pd.DataFrame(self.history)

    def metrics(self, history_df: Optional[pd.DataFrame] = None) -> TradingMetrics:
        hist = history_df if history_df is not None else pd.DataFrame(self.history)
        final_value = float(hist["portfolio_value"].iloc[-1]) if not hist.empty else self.init_cash
        total_return = final_value / self.init_cash - 1.0
        max_drawdown = float(hist["drawdown"].max()) if not hist.empty else 0.0
        number_of_trades = int((hist["trade_abs"] > 0).sum()) if not hist.empty else 0
        turnover = float(hist["trade_abs"].sum() / self.init_cash) if not hist.empty else 0.0
        cumulative_reward = float(hist["reward"].sum()) if not hist.empty else 0.0
        returns = hist["portfolio_value"].pct_change().fillna(0.0)
        sharpe_like = float(returns.mean() / (returns.std() + 1e-9) * math.sqrt(252)) if not hist.empty else 0.0
        return TradingMetrics(final_value, total_return, max_drawdown, number_of_trades, turnover, cumulative_reward, sharpe_like)


class TabularQLearner:
    def __init__(self, config: QLearningConfig, action_count: int = 5, seed: int = 42):
        self.config = config
        self.action_count = action_count
        self.rng = np.random.default_rng(seed)
        self.q_table: Dict[Tuple[int, int, int, int, int], np.ndarray] = {}
        self.training_log: List[Dict[str, float]] = []

    def _ensure_state(self, state):
        if state not in self.q_table:
            self.q_table[state] = np.zeros(self.action_count, dtype=float)

    def choose_action(self, state, epsilon: float) -> int:
        self._ensure_state(state)
        if self.rng.random() < epsilon:
            return int(self.rng.integers(0, self.action_count))
        return int(np.argmax(self.q_table[state]))

    def greedy_action(self, state) -> int:
        self._ensure_state(state)
        return int(np.argmax(self.q_table[state]))

    def train(self, env_factory):
        epsilon = self.config.epsilon_init
        self.training_log.clear()
        for ep in range(1, self.config.episodes + 1):
            env = env_factory()
            state = env.reset()
            done = False
            episode_reward = 0.0
            while not done:
                self._ensure_state(state)
                action = self.choose_action(state, epsilon)
                next_state, reward, done, _ = env.step(action)
                self._ensure_state(next_state)
                td_target = reward + (0.0 if done else self.config.gamma * np.max(self.q_table[next_state]))
                self.q_table[state][action] += self.config.alpha * (td_target - self.q_table[state][action])
                state = next_state
                episode_reward += reward
            metrics = env.metrics()
            self.training_log.append({
                "episode": ep,
                "episode_reward": episode_reward,
                "final_portfolio_value": metrics.final_portfolio_value,
                "max_drawdown": metrics.max_drawdown,
                "trades": metrics.number_of_trades,
                "epsilon": epsilon,
            })
            epsilon = max(self.config.epsilon_min, epsilon * self.config.epsilon_decay)
        return pd.DataFrame(self.training_log)

    def run_trained_policy(self, env: TradingEnvironment) -> pd.DataFrame:
        return env.run_policy(lambda s, e: self.greedy_action(s))


def buy_and_hold_policy(state, env: TradingEnvironment) -> int:
    return int(Action.BUY_LARGE if env.position < 0.95 else Action.HOLD)


def random_policy(state, env: TradingEnvironment) -> int:
    return random.randint(0, 4)


def moving_average_policy(state, env: TradingEnvironment) -> int:
    t = env.t
    if t < 20:
        return int(Action.HOLD)
    price = env.market_df["price"]
    short_ma = price.iloc[max(0, t - 5):t].mean()
    long_ma = price.iloc[max(0, t - 20):t].mean()
    if short_ma > long_ma * 1.002:
        return int(Action.BUY_SMALL if env.position < 0.5 else Action.HOLD)
    if short_ma < long_ma * 0.998:
        return int(Action.SELL_SMALL if env.position > 0.0 else Action.HOLD)
    return int(Action.HOLD)


class TradingProjectRunner:
    def __init__(self, market_cfg=None, cost_cfg=None, reward_cfg=None, q_cfg=None):
        self.market_cfg = market_cfg or MarketConfig()
        self.cost_cfg = cost_cfg or CostConfig()
        self.reward_cfg = reward_cfg or RewardConfig()
        self.q_cfg = q_cfg or QLearningConfig()

    def make_env(self, seed: int = 42) -> TradingEnvironment:
        market = RegimeSwitchingMarket(self.market_cfg, seed=seed).generate()
        return TradingEnvironment(market_df=market, cost_cfg=self.cost_cfg, reward_cfg=self.reward_cfg)

    def make_env_from_market(self, market_df: pd.DataFrame, init_cash: float = 10000.0) -> TradingEnvironment:
        return TradingEnvironment(
            market_df=market_df.reset_index(drop=True),
            cost_cfg=self.cost_cfg,
            reward_cfg=self.reward_cfg,
            init_cash=init_cash,
        )

    def train_agent(self, train_seed: int = 42):
        learner = TabularQLearner(self.q_cfg, action_count=5, seed=train_seed)
        training_df = learner.train(lambda: self.make_env(seed=int(np.random.randint(0, 1000000))))
        return learner, training_df

    def evaluate_policy(self, policy_name: str, learner: Optional[TabularQLearner] = None, seed: int = 7):
        env = self.make_env(seed=seed)
        if policy_name == "q_learning":
            if learner is None:
                raise ValueError("learner required")
            history = learner.run_trained_policy(env)
        elif policy_name == "buy_and_hold":
            history = env.run_policy(buy_and_hold_policy)
        elif policy_name == "random":
            history = env.run_policy(random_policy)
        elif policy_name == "moving_average":
            history = env.run_policy(moving_average_policy)
        else:
            raise ValueError(policy_name)
        metrics = env.metrics(history)
        return history, metrics

    def compare_baselines(self, learner: TabularQLearner, seed: int = 7) -> pd.DataFrame:
        rows = []
        for name in ["q_learning", "buy_and_hold", "random", "moving_average"]:
            _, metrics = self.evaluate_policy(name, learner=learner if name == "q_learning" else None, seed=seed)
            row = {"policy": name}
            row.update(metrics.to_dict())
            rows.append(row)
        return pd.DataFrame(rows)

    def robustness_test(self, learner: TabularQLearner, eval_seeds: List[int]) -> pd.DataFrame:
        rows = []
        for seed in eval_seeds:
            _, metrics = self.evaluate_policy("q_learning", learner=learner, seed=seed)
            row = {"seed": seed}
            row.update(metrics.to_dict())
            rows.append(row)
        return pd.DataFrame(rows)

    def train_on_market_history(
        self,
        market_df: pd.DataFrame,
        init_cash: float = 1000.0,
        train_seed: int = 42,
    ):
        learner = TabularQLearner(self.q_cfg, action_count=5, seed=train_seed)
        training_df = learner.train(lambda: self.make_env_from_market(market_df, init_cash=init_cash))
        return learner, training_df

    def _portfolio_curve_with_start(
        self,
        history_df: pd.DataFrame,
        market_df: pd.DataFrame,
        init_cash: float,
        strategy: str,
    ) -> pd.DataFrame:
        start_row = pd.DataFrame([{
            "date": market_df.loc[0, "date"] if "date" in market_df.columns else 0,
            "step": int(market_df.loc[0, "step"]) if "step" in market_df.columns else 0,
            "price": float(market_df.loc[0, "price"]),
            "portfolio_value": float(init_cash),
            "drawdown": 0.0,
            "strategy": strategy,
        }])
        if history_df.empty:
            return start_row
        curve = history_df.copy()
        curve["strategy"] = strategy
        keep_cols = ["date", "step", "price", "portfolio_value", "drawdown", "strategy"]
        return pd.concat([start_row, curve[keep_cols]], ignore_index=True)

    def backtest_historical_csv(
        self,
        csv_path: str | Path,
        train_fraction: float = 0.7,
        init_cash: float = 1000.0,
        train_seed: int = 42,
        price_col: str = "Close",
    ) -> Dict[str, Any]:
        market_df = load_historical_market(csv_path, price_col=price_col)
        if len(market_df) < 40:
            raise ValueError("historical dataset is too short for train/test splitting")

        split_idx = int(len(market_df) * train_fraction)
        split_idx = max(30, min(len(market_df) - 20, split_idx))

        train_df = market_df.iloc[:split_idx].reset_index(drop=True)
        test_df = market_df.iloc[split_idx:].reset_index(drop=True)
        train_df["step"] = np.arange(len(train_df))
        test_df["step"] = np.arange(len(test_df))

        learner, training_df = self.train_on_market_history(train_df, init_cash=init_cash, train_seed=train_seed)

        env = self.make_env_from_market(test_df, init_cash=init_cash)
        rl_history = learner.run_trained_policy(env)
        rl_metrics = env.metrics(rl_history)
        rl_curve = self._portfolio_curve_with_start(rl_history, test_df, init_cash, strategy="rl_model")

        hold_curve = buy_and_hold_curve(test_df, init_cash=init_cash)
        hold_final_value = float(hold_curve["portfolio_value"].iloc[-1])
        comparison_df = pd.DataFrame([
            {
                "strategy": "rl_model",
                "final_portfolio_value": rl_metrics.final_portfolio_value,
                "total_return": rl_metrics.total_return,
                "max_drawdown": rl_metrics.max_drawdown,
                "number_of_trades": rl_metrics.number_of_trades,
                "turnover": rl_metrics.turnover,
                "sharpe_like": rl_metrics.sharpe_like,
            },
            {
                "strategy": "buy_and_hold",
                "final_portfolio_value": hold_final_value,
                "total_return": hold_final_value / init_cash - 1.0,
                "max_drawdown": float(hold_curve["drawdown"].max()),
                "number_of_trades": 1,
                "turnover": 1.0,
                "sharpe_like": float(
                    hold_curve["portfolio_value"].pct_change().fillna(0.0).mean()
                    / (hold_curve["portfolio_value"].pct_change().fillna(0.0).std() + 1e-9)
                    * math.sqrt(252)
                ),
            },
        ])

        investment_curves = pd.concat([rl_curve, hold_curve], ignore_index=True)
        return {
            "market_df": market_df,
            "train_df": train_df,
            "test_df": test_df,
            "training_df": training_df,
            "rl_history": rl_history,
            "rl_curve": rl_curve,
            "buy_hold_curve": hold_curve,
            "comparison_df": comparison_df,
            "investment_curves": investment_curves,
            "split_index": split_idx,
            "init_cash": float(init_cash),
            "train_start": train_df["date"].iloc[0],
            "train_end": train_df["date"].iloc[-1],
            "test_start": test_df["date"].iloc[0],
            "test_end": test_df["date"].iloc[-1],
        }


if __name__ == "__main__":
    runner = TradingProjectRunner()
    learner, train_df = runner.train_agent(train_seed=42)
    print(train_df.tail())
    comparison = runner.compare_baselines(learner, seed=7)
    print(comparison.round(4).to_string(index=False))
