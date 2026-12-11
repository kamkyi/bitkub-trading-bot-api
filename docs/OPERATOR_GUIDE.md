# Trading Bot Operator Guide

This guide explains what the bot does, how a candidate becomes a position, and
which dashboard page answers each operational question. It documents the
current behaviour; it does not define or change trading rules.

## Does AUTO buy every candidate?

No. A `BUY_CANDIDATE` is an opportunity that passed the strategy score. It is
not an approved trade and it is not an order.

Each candidate must pass this pipeline:

1. **Market scanner** reads the active watchlist and calculates indicators.
2. **Strategy** scores the symbol and emits `BUY_CANDIDATE`, `WATCH`, or `WAIT`.
3. **Allocation Advisor** calculates a deployable-capital ceiling from the
   number of opportunities, volatility, and market regime.
4. **Risk Manager** checks balance, exposure, open-position limits, per-symbol
   limits, drawdown, daily loss, reward:risk, spread, liquidity, and data age.
5. **Position sizing** calculates the proposed amount and may reduce it.
6. **Pre-trade check** rechecks price drift, quote freshness, frozen markets,
   and duplicate or pending orders immediately before submission.
7. **Order Manager** submits and records the order and its fills.

The number of positions actually held is limited by the tightest applicable
constraint. With the application defaults, the bot can hold at most two open
positions, at most one position per symbol, and at most 60% of allocated
capital in total. Five candidates therefore do not mean five holdings.

## Policy modes

- **AUTO** selects a bounded ATR profile from measured volatility. It may
  reduce size and adjust the stop and trailing distances within fixed bounds.
- **MANUAL** uses operator-selected adaptive parameters that still pass backend
  validation and all hard controls.
- **LEGACY** uses the classic stop-loss, take-profit, and trailing settings.
  LIVE defaults to LEGACY.

Open positions keep the risk plan stored when they were opened. Changing a
policy affects new positions.

## Important settings

- **Allocated capital** is the capital budget used by risk calculations.
- **Maximum portfolio exposure** caps the combined marked value of positions.
- **Maximum simultaneous positions** caps total open positions.
- **Maximum positions per symbol** prevents repeated exposure to one symbol.
- **Maximum risk per trade** caps estimated loss at the initial stop.
- **Minimum reward:risk** rejects entries with insufficient expected upside.
- **Minimum signal score** controls which strategy scores can become candidates.
- **Spread, volume, and data-age limits** reject poor or unreliable markets.
- **Daily maximum loss, consecutive losses, and cooldown** can block new entries.
- **Drawdown tiers** reduce risk as equity falls below its high-water mark.
- **Position check interval** controls how often open positions are checked
  independently of the slower entry scan.

Capital, sizing, and risk settings are currently shared by PAPER and LIVE. The
PAPER and LIVE policy selectors are separate.

## Reset controls

### Reset PAPER or LIVE defaults

The Settings page can load application defaults into the form. This creates a
draft for review and sets `Trading enabled` to off. No value changes until the
operator presses **Save settings**. Resetting one preset preserves the other
mode's policy selector, but shared capital and risk values affect both modes.

### Reset paper wallet

Restores the virtual THB balance and rebases paper equity. It keeps trades,
positions, daily counters, and audit history.

### Start fresh PAPER session

Restores the virtual THB balance and clears the current paper daily-loss,
cooldown, loss-streak, profit-floor, and drawdown blockers. Historical trades
and audit records remain visible. The action requires:

- effective mode is PAPER;
- bot state is PAUSED;
- no open paper positions;
- no pending paper orders; and
- the exact confirmation phrase `RESET PAPER TRADING`.

The bot remains paused after the reset. There is no equivalent action for LIVE
trading.

## Dashboard pages

| Page | Purpose |
|---|---|
| Overview | Account summary, blockers, exposure, capital, and current P&L |
| Markets | Prices, charts, market quality, and watchlist management |
| Signals | Strategy scores and candidate explanations |
| Risk Manager | Approval, reduction, or rejection stage and exact reason |
| Orders | Submission and exchange lifecycle |
| Positions / Holdings | Open coin holdings and their frozen risk plans |
| Trades | Completed round trips and net results |
| P&L | Daily and historical performance and drawdown |
| Backtesting | Historical simulation; never submits an exchange order |
| Target Calculator | Target feasibility from capital, costs, and assumptions |
| Settings | Versioned strategy, sizing, and risk configuration |
| System | Runtime health, data coverage, connections, and audit logs |
