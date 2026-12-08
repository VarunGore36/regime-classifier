#!/usr/bin/env python3
"""
QQQ session-level mean-reversion backtest (numpy only).
Implements the core logic of the Pine Script 'session_close_heatmap':
  - Rolling realized vol / Hurst / autocorrelation regime classifier
    (mean-reverting / directional / expansion / compression)
  - Clustered support/resistance levels from recent session highs/lows,
    pivots, and VWAP +/- SD bands
  - Entry on approach + touch + rejection of a qualifying level when
    regime alignment (extension) holds
  - Barrier exit: target first = win, adverse barrier first = loss,
    12-bar timeout = neutral
Outputs equity curve PNG + trades CSV + metrics JSON.
"""
import csv, json, math, os, sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from options_levels import options_levels, price_on_options_level

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

DATA = "/home/geronimo/Projects/regime-classifier/data/QQQ_1d_2y.csv"
OUTDIR = "/home/geronimo/Projects/regime-classifier/output"
os.makedirs(OUTDIR, exist_ok=True)

QUALIFY = 0.54
EXPIRE_AT = 0.38
PATIENCE = 3
LIMIT = 3
N = 32
MERGE_FRAC = 0.065
WIDTH_FRAC = 0.017
OUTCOME_STEP_FRAC = 0.12
INVALIDATE_FRAC = 0.09
TIMEOUT_BARS = 12
ELIGIBILITY_SESSIONS = 5
INITIAL_CAPITAL = 100000.0
REWARD_RISK = 2.0      # target = 2 x stop
ATR_LEN = 14
ENTRY_EXTENSION_MIN = 1.2   # stronger extension requirement
MAX_ENTRIES_PER_DAY = 1
# Options alignment filter
OPTIONS_TOLERANCE = 0.003   # 0.3% of strike
IV_LOOKBACK = 20            # realized-vol proxy for IV


def load_csv(path):
    t, o, h, l, c, v = [], [], [], [], [], []
    with open(path) as f:
        r = csv.reader(f)
        header = next(r)
        for row in r:
            if not row or row[0] == "timestamp":
                continue
            t.append(int(row[0]))
            o.append(float(row[1])); h.append(float(row[2]))
            l.append(float(row[3])); c.append(float(row[4])); v.append(float(row[5]))
    return np.array(t), np.array(o), np.array(h), np.array(l), np.array(c), np.array(v)


def unit(x):
    return np.clip(x, 0.0, 1.0)


def yz_len(close, open_, high, low, i, n=20):
    if i < n:
        return np.nan
    gap = np.log(open_[i-n+1:i+1] / np.concatenate([[close[i-n]], close[i-n+1:i]]))
    oc = np.log(close[i-n+1:i+1] / open_[i-n+1:i+1])
    rs = (np.log(high[i-n+1:i+1]/close[i-n+1:i+1]) * np.log(high[i-n+1:i+1]/open_[i-n+1:i+1]) +
          np.log(low[i-n+1:i+1]/close[i-n+1:i+1]) * np.log(low[i-n+1:i+1]/open_[i-n+1:i+1]))
    k = 0.34 / (1.34 + (n + 1.0) / (n - 1.0))
    def var(x):
        m = x.mean(); return float(np.mean((x - m) ** 2))
    return max(0.0, var(gap) + k * var(oc) + (1 - k) * np.mean(rs))


def main():
    ts, o, h, l, c, v = load_csv(DATA)
    nbar = len(ts)
    dates = [datetime.fromtimestamp(int(x), tz=timezone.utc) for x in ts]

    # Rolling realized vol & regime features
    lp = np.log(c)
    r = np.diff(lp, prepend=lp[0])
    sigma = np.array([np.std(r[max(0,i-N+1):i+1]) for i in range(nbar)])
    iv = sigma * math.sqrt(252)   # realized-vol proxy for implied vol
    s4 = np.array([np.std(lp[max(0,i-N+1):i+1] - np.roll(lp,4)[max(0,i-N+1):i+1]) for i in range(nbar)])
    hurst = np.where((sigma > 0) & (s4 > 0),
                     np.clip(np.log(s4/sigma)/np.log(4.0), 0, 1), 0.5)
    rho = np.array([np.corrcoef(r[max(0,i-N+1):i+1], np.roll(r,1)[max(0,i-N+1):i+1])[0,1]
                    if i >= N else np.nan for i in range(nbar)])
    rho = np.nan_to_num(rho, nan=0.0)
    path = np.array([np.sum(np.abs(r[max(0,i-N+1):i+1])) for i in range(nbar)])
    er = np.where(path > 0, np.abs(lp - np.roll(lp,N))/np.roll(path,1), 0.0)
    er = np.nan_to_num(er, nan=0.0)
    vol_mean = np.array([np.mean(sigma[max(0,i-N+1):i+1]) for i in range(nbar)])
    vov = np.where(vol_mean > 0,
                   np.array([np.std(sigma[max(0,i-N+1):i+1]) for i in range(nbar)]) / vol_mean, 0.0)
    vol_ratio = np.where(vol_mean > 0, sigma/vol_mean, 1.0)
    mom = np.array([np.mean(r[max(0,i-4):i+1]) for i in range(nbar)])  # EMA approx
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c,1)), np.abs(l - np.roll(c,1))))
    atr = np.array([np.mean(tr[max(0,i-ATR_LEN+1):i+1]) for i in range(nbar)])

    # Daily Yang-Zhang scale
    daily_yz = np.array([yz_len(c, o, h, l, i) for i in range(nbar)])
    daily_yz = np.nan_to_num(daily_yz, nan=0.0004)
    day_scale = c * np.sqrt(daily_yz)

    # Session POC approximation: use day typical price as POC proxy on daily
    poc = (h + l + c) / 3.0
    vah = np.maximum(h, c)
    val = np.minimum(l, c)

    prev_hi = np.roll(h, 1); prev_lo = np.roll(l, 1)
    prev_poc = np.roll(poc, 1); prev_vah = np.roll(vah, 1); prev_val = np.roll(val, 1)

    # Pivot highs/lows (simple 3-bar)
    upper_pivot = np.where((h[1:-1] > h[:-2]) & (h[1:-1] > h[2:]), h[1:-1], np.nan)
    upper_pivot = np.concatenate([[np.nan], upper_pivot, [np.nan]])
    lower_pivot = np.where((l[1:-1] < l[:-2]) & (l[1:-1] < l[2:]), l[1:-1], np.nan)
    lower_pivot = np.concatenate([[np.nan], lower_pivot, [np.nan]])

    # State arrays
    regime = np.zeros(nbar, dtype=int)   # 0 MR, 1 trend, 2 expand, 3 compress
    vw = np.full(nbar, np.nan)
    sd = np.full(nbar, np.nan)
    upper_ex = np.zeros(nbar)
    lower_ex = np.zeros(nbar)
    slope = np.zeros(nbar)

    # Session VWAP rolling (daily: use day's hlc3 as single sample -> just hlc3)
    # Approximate session VWAP with rolling mean of hlc3
    tp = (h + l + c) / 3.0
    vw_n = N
    vw_roll = np.array([np.mean(tp[max(0,i-vw_n+1):i+1]) for i in range(nbar)])
    sd_roll = np.array([np.std(tp[max(0,i-vw_n+1):i+1]) for i in range(nbar)])

    # Levels list: each is dict
    levels = []   # active levels
    trials = []   # active entry trials
    trades = []
    equity = np.full(nbar, INITIAL_CAPITAL)
    cum_pnl = 0.0
    session_number = 0
    prev_day = None

    # Regime helpers
    def reg_name(k):
        return ["Mean reverting","Directional","Vol expansion","Vol compression"][k]

    def extension_ratio(p, upper, f):
        sign = 1.0 if upper else -1.0
        norm = sign * (p - f["vw"]) / max(f["sd"], 0.23 * f["scale"])
        denom = 1 + 0.65*f["trend"] + 0.65*f["expand"] - 0.2*f["compress"]
        return norm / denom

    def strength(p, upper, structure, f):
        sign = 1.0 if upper else -1.0
        extension = unit(extension_ratio(p, upper, f) / 2.4)
        exhaustion = f["upper_ex"] if upper else f["lower_ex"]
        follow = f["trend"] * unit(sign * f["slope"])
        we = 0.28 + 0.12*f["mr"]; ws = 0.25 + 0.12*f["compress"]
        wx = 0.16 + 0.16*f["trend"]; wf = 0.17 + 0.10*f["expand"]
        score = (we*extension + ws*structure + wx*exhaustion + wf*0.5) / (we+ws+wx+wf)
        score -= 0.14*follow + 0.10*unit(abs(p - f["close_px"])/f["scale"] - 1)
        return unit(score)

    def cell(upper, k):
        return k + (0 if upper else 4)

    good = np.zeros(8, dtype=int)
    observations = np.zeros(8, dtype=int)

    def make_level(price, width, upper, structure, score, basis, born, session_num):
        return {
            "price": price, "width": width, "upper": upper,
            "structure": structure, "initial": score, "score": score,
            "basis": basis, "born": born, "birth_session": session_num,
            "weak": 0, "dead": False, "entry_bar": None, "entry_price": None,
            "outcome_cell": None, "outcome_step": None,
        }

    def calibrate(f, born, hi, lo, p, vah_, val_):
        sources = []
        def add(pp, fam, name):
            if pp is not None and not (isinstance(pp, float) and np.isnan(pp)):
                sources.append((round(pp, 4), fam, name))
        add(prev_hi[born] if born < nbar else None, 0, "Prev session high")
        add(prev_lo[born] if born < nbar else None, 0, "Prev session low")
        add(hi, 0, "Session high"); add(lo, 0, "Session low")
        add(p, 1, "Session POC"); add(vah_, 1, "Session VAH"); add(val_, 1, "Session VAL")
        add(prev_poc[born] if born < nbar else None, 1, "Prev POC")
        add(prev_vah[born] if born < nbar else None, 1, "Prev VAH")
        add(prev_val[born] if born < nbar else None, 1, "Prev VAL")
        # recent pivots
        ru = upper_pivot[born] if born < nbar else np.nan
        rl = lower_pivot[born] if born < nbar else np.nan
        add(ru if not np.isnan(ru) else None, 2, "Upper rejection")
        add(rl if not np.isnan(rl) else None, 2, "Lower rejection")
        for kk in (1,2,3):
            add(f["vw"] + kk*f["sd"], 3, f"VWAP+{kk}SD")
            add(f["vw"] - kk*f["sd"], 3, f"VWAP-{kk}SD")

        if f["scale"] <= 0 or f["sd"] <= 0:
            return
        merge = max(0.01, MERGE_FRAC * f["scale"])
        sources.sort(key=lambda x: x[0])
        picks = []
        i = 0
        while i < len(sources):
            first = sources[i][0]
            used = [False, False, False, False]
            total = 0.0; count = 0; families = 0; desc = ""
            j = i
            while j < len(sources) and sources[j][0] - first <= merge:
                pp, fam, name = sources[j]
                if not used[fam]:
                    families += 1; used[fam] = True
                total += pp; count += 1
                desc += ("\n" if count > 1 else "") + name
                j += 1
            p = round(total / count, 4)
            upper = p > f["close_px"]
            structural = unit(0.27*families + 0.07*min(3, count - families))
            sc = strength(p, upper, structural, f)
            dist = abs(p - f["close_px"])
            if (sc >= QUALIFY and extension_ratio(p, upper, f) >= 1 and
                dist >= merge and dist <= 2.5*f["scale"] and
                (used[0] or used[1] or used[2])):
                picks.append({"p": p, "score": sc, "upper": upper,
                              "basis": desc, "structural": structural})
                i = j
            else:
                i += 1
        picks.sort(key=lambda x: -x["score"])
        made = 0
        for ck in picks:
            if made >= LIMIT:
                break
            width = max(0.01, WIDTH_FRAC * f["scale"])
            upper = ck["upper"]
            lvl = make_level(ck["p"], width, upper, ck["structural"], ck["score"],
                             ck["basis"], born, session_number)
            levels.append(lvl)
            made += 1

    def stop_at(z, reason, end_idx):
        z["dead"] = True

    # Main loop
    for i in range(nbar):
        ci = c[i]
        # Session tracking (new day)
        d = dates[i].date()
        if prev_day is None or d != prev_day:
            session_number += 1
            prev_day = d
            # finalize previous session profile into calibrate inputs at next open
        # Roll levels: expire by eligibility
        for z in levels:
            if not z["dead"] and (session_number - z["birth_session"]) > ELIGIBILITY_SESSIONS:
                stop_at(z, "Five-session eligibility ended", i)

        # Compute regime frame at bar i (use previous bar's values where Pine uses [1])
        if i < N:
            equity[i] = INITIAL_CAPITAL + cum_pnl
            continue

        f = {
            "mr": 0.0, "trend": 0.0, "expand": 0.0, "compress": 0.0,
            "regime": 0, "slope": slope[i-1], "scale": day_scale[i-1],
            "vw": vw_roll[i-1], "sd": sd_roll[i-1], "close_px": c[i-1],
            "upper_ex": upper_ex[i-1], "lower_ex": lower_ex[i-1],
        }
        # regime weights (mirror Pine, using bar i-1 values)
        persistent = unit(0.5 + (hurst[i-1]-0.5)*2)
        vchange = unit(vov[i-1])
        shock = 1.0 if (i>0 and abs(r[i-1]) > 3*sigma[i-1]) else 0.0
        trend = math.exp(1.5*persistent + rho[i-1] + 1.8*er[i-1] + unit(abs(slope[i-1])) + 0.5*shock)
        mr = math.exp(1.5*(1-persistent) - rho[i-1] + 1.2*(1-er[i-1]) + 0.8*(1-unit(abs(slope[i-1]))))
        expansion = math.exp(1.0 + 1.8*unit(vol_ratio[i-1]-0.75) + vchange + shock)
        compression = math.exp(1.1 + 2.4*unit(1.15-vol_ratio[i-1]) + 0.7*(1-vchange) - shock)
        tw = trend + mr + expansion + compression
        f["mr"] = mr/tw; f["trend"] = trend/tw; f["expand"] = expansion/tw; f["compress"] = compression/tw
        largest = max(trend, mr, expansion, compression)
        f["regime"] = 0 if largest==mr else (1 if largest==trend else (2 if largest==expansion else 3))
        regime[i] = f["regime"]
        vw[i] = f["vw"]; sd[i] = f["sd"]
        span = max(0.01, h[i]-l[i])
        decel = (mom[i-1]-mom[i]) / sigma[i-1] if sigma[i-1] > 0 else 0.0
        f["upper_ex"] = unit((h[i]-max(o[i],c[i]))/span + 0.5 + decel)
        f["lower_ex"] = unit((min(o[i],c[i])-l[i])/span + 0.5 - decel)
        upper_ex[i] = f["upper_ex"]; lower_ex[i] = f["lower_ex"]
        slope[i] = (vw_roll[i]-vw_roll[i-5])/day_scale[i] if i>=5 and day_scale[i]>0 else 0.0

        # Resolve trials on subsequent candles
        new_trials = []
        for t_ in trials:
            ep = t_["entry_price"]; step = t_["outcome_step"]; upper = t_["upper"]
            target = ep - REWARD_RISK*step if upper else ep + REWARD_RISK*step
            win = (l[i] <= target) if upper else (h[i] >= target)
            loss = (h[i] >= ep + step) if upper else (l[i] <= ep - step)
            if win or loss or (i - t_["entry_bar"]) >= TIMEOUT_BARS:
                if win and loss:
                    result_txt = "Both barriers; failure"
                elif win:
                    result_txt = "Target first"
                elif loss:
                    result_txt = "Adverse barrier first"
                else:
                    result_txt = "Timeout"
                b = t_["outcome_cell"]
                observations[b] += 1
                win_flag = win and not loss
                pnl = (REWARD_RISK*step if win_flag else -step)
                # exit price: if target hit -> target; if stop hit -> stop; else close (timeout)
                if win_flag:
                    ex_px = target
                elif loss:
                    ex_px = ep + step if upper else ep - step
                else:
                    ex_px = ci
                cum_pnl += pnl
                trades.append({
                    "entry_bar": t_["entry_bar"], "exit_bar": i,
                    "entry_price": ep, "exit_price": ex_px,
                    "side": "short" if upper else "long",
                    "pnl": pnl, "result": result_txt,
                    "regime": reg_name(f["regime"]),
                })
                if win_flag and b is not None:
                    good[b] += 1
            else:
                new_trials.append(t_)
        trials = new_trials

        # Calibrate at session close (approx: end of day, use last bar of day)
        due = (i == nbar-1) or (dates[i].date() != dates[i+1].date())
        if due:
            hi_s = h[max(0,i-5):i+1].max()  # session hi proxy
            lo_s = l[max(0,i-5):i+1].min()
            calibrate(f, i, hi_s, lo_s, poc[i], vah[i], val[i])

        # Update & check entries on active levels
        # Options alignment for current spot (gamma clusters + delta flip)
        cur_iv = iv[i] if not np.isnan(iv[i]) else 0.20
        cur_levels = options_levels(ci, cur_iv)

        for z in levels:
            if z["dead"] or z["entry_bar"] is not None:
                continue
            cand = strength(z["price"], z["upper"], z["structure"], f)
            z["score"] = cand
            z["weak"] = z["weak"] + 1 if cand < EXPIRE_AT else 0
            side = 1.0 if z["upper"] else -1.0
            broken = side*(ci - z["price"]) > max(2*z["width"], INVALIDATE_FRAC*day_scale[i])
            if broken or z["weak"] >= PATIENCE:
                stop_at(z, "Close beyond invalidation" if broken else "Sustained loss of strength", i)
                continue
            approach = side*(c[i-1]-z["price"]) <= 0
            touched = l[i] <= z["price"] <= h[i]
            rejected = side*(ci - z["price"]) < 0
            regime_ok = f["regime"] == 0  # mean-reverting only
            ext_ok = extension_ratio(z["price"], z["upper"], f) >= ENTRY_EXTENSION_MIN
            options_ok = price_on_options_level(z["price"], cur_levels, OPTIONS_TOLERANCE)
            today_entry = any(t_["entry_bar"] == i for t_ in trials)
            if (approach and touched and rejected and z["score"] >= QUALIFY and
                regime_ok and ext_ok and options_ok and not today_entry):
                z["entry_bar"] = i
                z["entry_price"] = ci
                step = max(0.01, 1.5*atr[i]) if not np.isnan(atr[i]) else max(0.01, OUTCOME_STEP_FRAC*day_scale[i])
                z["outcome_step"] = step
                z["outcome_cell"] = cell(z["upper"], f["regime"])
                trials.append({
                    "entry_bar": i, "entry_price": ci, "upper": z["upper"],
                    "outcome_step": step, "outcome_cell": z["outcome_cell"],
                })
                # mark level dead after entry (single entry per level)
                z["dead"] = True

        equity[i] = INITIAL_CAPITAL + cum_pnl

    # ---- Metrics ----
    trades = [td for td in trades if td is not None]
    n_trades = len(trades)
    wins = [td for td in trades if td["pnl"] > 0]
    losses = [td for td in trades if td["pnl"] <= 0]
    total_pnl = sum(td["pnl"] for td in trades)
    win_rate = len(wins)/n_trades if n_trades else 0.0
    gross_win = sum(td["pnl"] for td in wins)
    gross_loss = abs(sum(td["pnl"] for td in losses))
    profit_factor = gross_win/gross_loss if gross_loss > 0 else float("inf")
    dd = np.maximum.accumulate(equity) - equity
    max_dd = float(dd.max()) if len(dd) else 0.0
    rets = np.diff(equity)/equity[:-1]
    sharpe = (rets.mean()/rets.std()*math.sqrt(252)) if rets.std() > 0 else 0.0
    metrics = {
        "symbol": "QQQ", "bars": int(nbar),
        "initial_capital": INITIAL_CAPITAL, "final_equity": float(equity[-1]),
        "total_pnl": float(total_pnl), "total_return_pct": float((equity[-1]-INITIAL_CAPITAL)/INITIAL_CAPITAL*100),
        "sharpe": float(sharpe), "max_drawdown": float(max_dd),
        "max_drawdown_pct": float(max_dd/equity.max()*100) if equity.max()>0 else 0.0,
        "win_rate": float(win_rate), "profit_factor": float(profit_factor) if profit_factor != float("inf") else None,
        "total_trades": n_trades, "winning_trades": len(wins), "losing_trades": len(losses),
        "avg_win": float(np.mean([td["pnl"] for td in wins])) if wins else 0.0,
        "avg_loss": float(np.mean([td["pnl"] for td in losses])) if losses else 0.0,
    }

    # ---- Plots ----
    # Buy & hold reference (QQQ only, no costs)
    bh = c / c[0] * INITIAL_CAPITAL

    fig, axes = plt.subplots(4, 1, figsize=(14, 15),
                             gridspec_kw={"height_ratios":[3,1.4,1,1]}, sharex=True)
    ax_px, ax_eq, ax_dd, ax_reg = axes
    fig.suptitle("QQQ · Session-Level Mean-Reversion (Pine 'Adaptive Heat' logic port)\n"
                 "Entry: approach + touch + reject of clustered level · MR regime only · 2:1 R:R",
                 fontsize=13, fontweight="bold", y=0.985)

    # Price + entries
    ax_px.plot(dates, c, label="QQQ close", color="#2a2a2a", lw=1.1)
    for td in trades:
        x = dates[td["entry_bar"]]; y = td["entry_price"]
        won = td["pnl"] > 0
        ax_px.scatter([x], [y], marker="x", s=70, zorder=5,
                      color=("#2ca02c" if won else "#d62728"),
                      edgecolor="k", linewidth=0.4,
                      label=("Win" if won else "Loss"))
    # dedupe legend labels
    handles, labels = ax_px.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax_px.legend(uniq.values(), uniq.keys(), loc="upper left", fontsize=8)
    ax_px.set_ylabel("Price")
    ax_px.set_title("Price with reversal entries (green=win, red=loss)", fontsize=11)
    ax_px.grid(alpha=0.25)

    # Equity vs buy & hold
    ax_eq.plot(dates, equity, color="#1f77b4", lw=1.6, label="Strategy")
    ax_eq.plot(dates, bh, color="#7f7f7f", lw=1.2, ls="--", alpha=0.8, label="Buy & Hold QQQ")
    ax_eq.set_ylabel("Equity ($)")
    ax_eq.set_title(f"Equity curve (start ${INITIAL_CAPITAL:,.0f})", fontsize=11)
    ax_eq.legend(loc="upper left", fontsize=8); ax_eq.grid(alpha=0.25)
    # metrics textbox
    mbox = (f"Trades: {metrics['total_trades']}  "
            f"Win rate: {metrics['win_rate']*100:.1f}%  "
            f"Profit factor: {metrics['profit_factor']:.2f}  "
            f"Sharpe: {metrics['sharpe']:.2f}\n"
            f"Net P&L: ${metrics['total_pnl']:,.0f} ({metrics['total_return_pct']:.2f}%)  "
            f"Max DD: {metrics['max_drawdown_pct']:.2f}%  "
            f"Avg win/loss: ${metrics['avg_win']:.1f}/${metrics['avg_loss']:.1f}")
    ax_eq.text(0.985, 0.05, mbox, transform=ax_eq.transAxes, fontsize=8,
               va="bottom", ha="right",
               bbox=dict(boxstyle="round,pad=0.4", fc="#f0f0f0", ec="#888888", alpha=0.9))

    # Drawdown
    peak = np.maximum.accumulate(equity)
    dd_pct = (equity - peak)/peak*100
    ax_dd.fill_between(dates, dd_pct, 0, color="#d62728", alpha=0.4)
    ax_dd.set_ylabel("DD %")
    ax_dd.set_title(f"Drawdown (max {dd_pct.min():.1f}%)", fontsize=11)
    ax_dd.grid(alpha=0.25)

    # Regime
    ax_reg.scatter(dates, regime, c=regime, cmap="tab10", s=10, alpha=0.7)
    ax_reg.set_yticks([0,1,2,3])
    ax_reg.set_yticklabels(["MeanRev","Trend","Expand","Compress"])
    ax_reg.set_ylabel("Regime")
    ax_reg.set_title("Regime classifier (0=mean-reverting)", fontsize=11)
    ax_reg.grid(alpha=0.25)

    ax_reg.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax_reg.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.setp(ax_reg.xaxis.get_majorticklabels(), rotation=45, ha="right")

    plt.tight_layout(rect=[0,0,1,0.96])
    png = os.path.join(OUTDIR, "qqq_backtest.png")
    plt.savefig(png, dpi=160)
    plt.close()

    # Trades CSV
    csv_path = os.path.join(OUTDIR, "qqq_trades.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["entry_bar","exit_bar","entry_price","exit_price","side","pnl","result","regime"])
        for td in trades:
            w.writerow([td["entry_bar"], td["exit_bar"], td["entry_price"], td["exit_price"],
                        td["side"], td["pnl"], td["result"], td["regime"]])

    # Metrics JSON
    json_path = os.path.join(OUTDIR, "qqq_metrics.json")
    with open(json_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))
    print(f"\nSaved: {png}")
    print(f"Saved: {csv_path}")
    print(f"Saved: {json_path}")

if __name__ == "__main__":
    main()
