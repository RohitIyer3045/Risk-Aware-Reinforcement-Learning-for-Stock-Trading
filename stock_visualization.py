#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""$1,000 buy-and-hold investment simulation on NVDA over 1 year."""

import pandas as pd
import matplotlib.pyplot as plt

INITIAL_INVESTMENT = 1_000.00

df = pd.read_csv("Download Data - STOCK_US_XNAS_NVDA.csv")
df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
df["Close"] = df["Close"].astype(str).str.replace(",", "").astype(float)
df = df.sort_values("Date").reset_index(drop=True)

# Simulate buy-and-hold: buy shares at first close, track portfolio value daily
shares = INITIAL_INVESTMENT / df["Close"].iloc[0]
df["Portfolio"] = shares * df["Close"]

start_date = df["Date"].iloc[0].strftime("%b %d, %Y")
end_date = df["Date"].iloc[-1].strftime("%b %d, %Y")
final_value = df["Portfolio"].iloc[-1]
total_return = (final_value / INITIAL_INVESTMENT - 1) * 100

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(df["Date"], df["Portfolio"], linewidth=1.2, color="steelblue")
ax.axhline(
    INITIAL_INVESTMENT,
    color="gray",
    linestyle="--",
    linewidth=0.8,
    label=f"Initial ${INITIAL_INVESTMENT:,.0f}",
)
ax.fill_between(df["Date"], INITIAL_INVESTMENT, df["Portfolio"],
                where=df["Portfolio"] >= INITIAL_INVESTMENT, alpha=0.15, color="green")
ax.fill_between(df["Date"], INITIAL_INVESTMENT, df["Portfolio"],
                where=df["Portfolio"] < INITIAL_INVESTMENT, alpha=0.15, color="red")

ax.set_title(
    f"${INITIAL_INVESTMENT:,.0f} Buy-and-Hold Investment in NVDA ({start_date} \u2013 {end_date})",
    fontsize=14,
)
ax.set_xlabel("Date")
ax.set_ylabel("Portfolio Value (USD)")
ax.legend(loc="upper left")
ax.grid(True, alpha=0.3)

ax.annotate(f"Final: ${final_value:,.2f}\n({total_return:+.2f}%)",
            xy=(df["Date"].iloc[-1], final_value),
            xytext=(-120, 20), textcoords="offset points",
            fontsize=11, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="black"),
            bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", ec="gray"))

plt.tight_layout()
plt.show()

print(f"\nInvestment Summary")
print(f"  Start:  {start_date}  |  NVDA Close: ${df['Close'].iloc[0]:,.2f}")
print(f"  End:    {end_date}  |  NVDA Close: ${df['Close'].iloc[-1]:,.2f}")
print(f"  Shares: {shares:.4f}")
print(f"  Final value: ${final_value:,.2f}  ({total_return:+.2f}%)")
