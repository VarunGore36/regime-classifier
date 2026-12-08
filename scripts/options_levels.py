#!/usr/bin/env python3
"""
Synthetic options chain + gamma/delta alignment filter for QQQ.
No API key, no scipy: builds an at-the-money chain from realized vol using
Black-Scholes with a pure-math normal CDF (math.erf).

Exposes `options_levels(px, iv)` -> list of (strike, label)
and `price_on_options_level(price, levels, tolerance_pct)` used by the
backtest to require entry levels to sit on options aggression.
"""
import math


def norm_pdf(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_greeks(S, K, T, r, sigma, option_type="call"):
    if T <= 0 or sigma <= 0:
        return {"delta": 0.0, "gamma": 0.0}
    d1 = (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if option_type == "call":
        delta = norm_cdf(d1)
    else:
        delta = norm_cdf(d1) - 1.0
    gamma = norm_pdf(d1) / (S * sigma * math.sqrt(T))
    return {"delta": delta, "gamma": gamma}


def build_chain(spot, iv, r=0.045, T=30 / 365, strike_step=0.5, n_strikes=21):
    """Build a synthetic chain around spot. weight = OI proxy (Gaussian near ATM)."""
    chain = []
    center = round(spot / strike_step) * strike_step
    for j in range(-n_strikes // 2, n_strikes // 2 + 1):
        K = round(center + j * strike_step, 2)
        for opt_type in ("call", "put"):
            g = bs_greeks(spot, K, T, r, iv, opt_type)
            dist = abs(K - spot) / spot
            weight = math.exp(-12 * dist) * (1 + 3 * g["gamma"])
            chain.append(
                {
                    "strike": K,
                    "type": opt_type,
                    "delta": g["delta"],
                    "gamma": g["gamma"],
                    "weight": weight,
                }
            )
    return chain


def gamma_clusters(chain, spot, top_n=3, min_weight=0.05):
    """Top-N strikes by gamma*weight (dealer gamma aggression zones)."""
    scored = [(c, c["gamma"] * c["weight"]) for c in chain if c["weight"] >= min_weight]
    scored.sort(key=lambda x: -x[1])
    return [c for c, _ in scored[:top_n]]


def delta_flip_zone(chain, spot):
    """Strike where weighted net dealer delta crosses zero (approx delta flip)."""
    candidates = sorted(set(c["strike"] for c in chain))
    best = None
    best_abs = float("inf")
    for K in candidates:
        calls = [c for c in chain if c["strike"] == K and c["type"] == "call"]
        puts = [c for c in chain if c["strike"] == K and c["type"] == "put"]
        if not calls or not puts:
            continue
        net = calls[0]["delta"] * calls[0]["weight"] + puts[0]["delta"] * puts[0]["weight"]
        if abs(net) < best_abs:
            best_abs = abs(net)
            best = K
    return best


def options_levels(spot, iv):
    """Combined options levels: gamma clusters + delta flip strike.
    Returns list of (price, label)."""
    chain = build_chain(spot, iv)
    levels = []
    for c in gamma_clusters(chain, spot):
        levels.append((c["strike"], f"{c['type'].upper()} {c['strike']} g={c['gamma']:.3f}"))
    flip = delta_flip_zone(chain, spot)
    if flip is not None:
        levels.append((flip, "DELTA FLIP"))
    return levels


def price_on_options_level(price, levels, tolerance_pct=0.003):
    """True if `price` sits within tolerance_pct of any options level."""
    for lvl, _ in levels:
        if abs(price - lvl) / lvl <= tolerance_pct:
            return True
    return False
