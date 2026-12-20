"""Value-betting toolkit — turn a model/analyst probability + a bookmaker price into a
decision: fair odds, edge, expected value, fractional-Kelly stake, combo EV, CLV,
and a bankroll ledger summary.

Pure computation, standard library only, no network — so any analyst session can run
it without installing the package:

    python -m worldcupagents.value price 2.10 3.40 3.60            # de-vig a 1X2 book
    python -m worldcupagents.value pick 2.10 --prob 0.52           # is this pick value?
    python -m worldcupagents.value pick 5/2 --prob 0.33 --book 5/2,12/5,11/10 --bank 200
    python -m worldcupagents.value combo 1.80:0.60 2.10:0.52 --odds 3.90
    python -m worldcupagents.value clv 2.10 --close 1.95,3.60,4.10 --leg 0
    python -m worldcupagents.value ledger /mnt/project-files/apuestas/data.json

(also exposed as ``footballagents value ...``)

Ideas distilled from public betting-agent projects reviewed 2026-12 (re-implemented
here, no code copied): machina-sports/sports-skills `betting` skill (de-vig methods,
edge/Kelly/parlay/CLV maths), Dominic789654/football-prediction-skill (market anchor →
hard evidence → margin gate ≥5% → size → keep cash), NikolayAngelov90/betting-agent
(paper-trade, grade every pick, the de-vigged market is the incumbent to beat).

Odds accepted everywhere: decimal ``2.10``, fractional ``11/10`` (bet365 UK / KickOff),
American ``+110`` / ``-150``.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

# A pick needs at least this expected value (EV = p·odds − 1) to be called value.
# 5% mirrors the "margin < 5% → skip" rule; bet365 margins are ~5–8% so thinner
# edges are mostly noise in the probability estimate.
DEFAULT_MIN_EV = 0.05
DEFAULT_KELLY_FRACTION = 0.25   # quarter-Kelly: robust to over-confident probabilities
DEFAULT_MAX_STAKE = 0.03        # never more than 3% of the bankroll on one bet


# ── odds formats ──────────────────────────────────────────────────────────────

def parse_odds(value: str | float) -> float:
    """Decimal odds from decimal / fractional (``5/2``) / American (``+150``) input."""
    if isinstance(value, (int, float)):
        dec = float(value)
    else:
        s = str(value).strip().replace(",", ".")
        if "/" in s:
            num, den = s.split("/", 1)
            dec = 1.0 + float(num) / float(den)
        elif s.lower() in {"evs", "evens", "ev"}:
            dec = 2.0
        elif s.startswith(("+", "-")):
            a = float(s)
            if abs(a) < 100:
                raise ValueError(f"American odds must be ≤ -100 or ≥ +100: {value!r}")
            dec = 1.0 + (a / 100.0 if a > 0 else 100.0 / -a)
        else:
            dec = float(s)
    if not dec > 1.0:
        raise ValueError(f"odds must be > 1.0 in decimal: {value!r}")
    return dec


def implied(dec: float) -> float:
    return 1.0 / dec


def fair_odds(p: float) -> float:
    return math.inf if p <= 0 else 1.0 / p


# ── de-vig ────────────────────────────────────────────────────────────────────

def overround(decimals: list[float]) -> float:
    """Bookmaker margin: sum of implied probabilities − 1 (0.06 = 6%)."""
    return sum(implied(d) for d in decimals) - 1.0


def devig(decimals: list[float], method: str = "power") -> list[float]:
    """Strip the margin from a complete book → fair probabilities summing to 1.

    * ``multiplicative`` — divide by the total (simple, standard).
    * ``power`` (default) — find k with Σ pᵢᵏ = 1. Removes more margin from long
      shots, matching the favourite–longshot bias; better calibrated on 1X2.
    * ``shin`` — Shin (1993) insider-trading model; similar to power.
    """
    if len(decimals) < 2:
        raise ValueError("need every outcome of the market (≥2 prices) to de-vig")
    raw = [implied(d) for d in decimals]
    total = sum(raw)
    if method == "multiplicative" or total <= 1.0:
        return [p / total for p in raw]
    if method == "power":
        lo, hi = 1.0, 10.0
        for _ in range(200):
            k = (lo + hi) / 2
            s = sum(p ** k for p in raw)
            if s > 1.0:
                lo = k
            else:
                hi = k
        k = (lo + hi) / 2
        out = [p ** k for p in raw]
        t = sum(out)
        return [p / t for p in out]
    if method == "shin":
        def probs(z: float) -> list[float]:
            return [
                (math.sqrt(z * z + 4 * (1 - z) * q * q / total) - z) / (2 * (1 - z))
                for q in raw
            ]

        lo, hi = 0.0, 0.4
        for _ in range(200):
            z = (lo + hi) / 2
            if sum(probs(z)) > 1.0:
                lo = z
            else:
                hi = z
        out = probs((lo + hi) / 2)
        t = sum(out)
        return [p / t for p in out]
    raise ValueError(f"unknown de-vig method {method!r}")


# ── single pick ───────────────────────────────────────────────────────────────

def expected_value(p: float, dec: float) -> float:
    """EV per unit staked: p·odds − 1 (0.08 = +8% long-run return)."""
    return p * dec - 1.0


def kelly_stake(p: float, dec: float, fraction: float = DEFAULT_KELLY_FRACTION,
                cap: float = DEFAULT_MAX_STAKE) -> float:
    """Fraction of bankroll to stake: fractional Kelly, capped; 0 when no edge."""
    b = dec - 1.0
    full = (p * b - (1.0 - p)) / b
    return max(0.0, min(cap, full * fraction))


@dataclass
class PickEval:
    odds: float
    prob: float
    implied: float
    market_fair: float | None   # de-vigged market prob of this outcome (if book given)
    fair_odds: float
    edge_pp: float              # prob − implied, percentage points
    ev: float
    stake_frac: float
    is_value: bool
    note: str

    def lines(self, bank: float | None = None) -> list[str]:
        out = [
            f"Cuota {self.odds:.2f} → prob. implícita {self.implied:.1%}"
            + (f" · mercado sin margen {self.market_fair:.1%}" if self.market_fair is not None else ""),
            f"Tu prob. {self.prob:.1%} → cuota justa {self.fair_odds:.2f}",
            f"Edge {self.edge_pp * 100:+.1f} pp · EV {self.ev:+.1%}",
        ]
        if self.is_value:
            stake = f"{self.stake_frac:.1%} del bank"
            if bank:
                stake += f" ({self.stake_frac * bank:.2f} €)"
            out.append(f"✅ VALOR — stake ¼-Kelly: {stake}")
        else:
            out.append("❌ Sin valor — no apostar")
        if self.note:
            out.append(f"⚠️ {self.note}")
        return out


def evaluate_pick(odds: str | float, prob: float, book: list[str | float] | None = None,
                  leg: int | None = None, min_ev: float = DEFAULT_MIN_EV,
                  fraction: float = DEFAULT_KELLY_FRACTION,
                  cap: float = DEFAULT_MAX_STAKE) -> PickEval:
    """Is backing ``odds`` with an estimated win probability ``prob`` a value bet?

    ``book`` (optional) = every price of the same market, to show the de-vigged market
    probability — the anchor an estimate should beat. ``leg`` picks which entry of
    ``book`` is this pick (default: the one equal to ``odds``).
    """
    if not 0.0 < prob < 1.0:
        raise ValueError("prob must be between 0 and 1 (e.g. 0.52)")
    dec = parse_odds(odds)
    market_fair = None
    note = ""
    if book:
        decs = [parse_odds(x) for x in book]
        fair = devig(decs)
        if leg is None:
            leg = min(range(len(decs)), key=lambda i: abs(decs[i] - dec))
        market_fair = fair[leg]
        gap = prob - market_fair
        if gap > 0.10:
            note = (f"tu prob. supera al mercado en {gap * 100:.0f} pp: "
                    "hace falta evidencia dura (bajas, XI, xG) para sostenerlo")
    ev = expected_value(prob, dec)
    value = ev >= min_ev
    return PickEval(
        odds=dec, prob=prob, implied=implied(dec), market_fair=market_fair,
        fair_odds=fair_odds(prob), edge_pp=prob - implied(dec), ev=ev,
        stake_frac=kelly_stake(prob, dec, fraction, cap) if value else 0.0,
        is_value=value, note=note,
    )


# ── combos ────────────────────────────────────────────────────────────────────

def evaluate_combo(legs: list[tuple[float, float]], combo_odds: float | None = None) -> dict:
    """Legs = [(decimal odds, your prob)]. Assumes independent legs (same-game
    legs are correlated — don't trust the product there)."""
    product = math.prod(d for d, _ in legs)
    offered = combo_odds or product
    p = math.prod(q for _, q in legs)
    return {
        "legs": len(legs),
        "odds": offered,
        "prob": p,
        "fair_odds": fair_odds(p),
        "ev": expected_value(p, offered),
        "leg_evs": [expected_value(q, d) for d, q in legs],
    }


# ── closing-line value ────────────────────────────────────────────────────────

def clv(taken: str | float, close: list[str | float], leg: int = 0) -> dict:
    """Closing-line value: did you beat the final price? The best long-run sign of
    skill — positive CLV over many bets beats a lucky win/loss record."""
    t = parse_odds(taken)
    decs = [parse_odds(x) for x in close]
    p_close = devig(decs)[leg] if len(decs) > 1 else implied(decs[0])
    return {
        "taken": t,
        "close": decs[leg],
        "close_fair_prob": p_close,
        "clv": t * p_close - 1.0,          # EV of your price vs the fair closing prob
        "price_move": t / decs[leg] - 1.0,  # +: you got a bigger price than the close
    }


# ── ledger (apuestas/data.json) ───────────────────────────────────────────────

def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def ledger_summary(data: dict) -> dict:
    """Bankroll stats from the bet-tracking JSON (``apuestas`` list with stake,
    cuota, estado, retorno, liga, tipo). Pending bets are counted apart."""
    bets = data.get("apuestas", [])
    settled = [b for b in bets if b.get("estado") in {"ganada", "perdida", "nula", "cerrada"}]
    pending = [b for b in bets if b.get("estado") == "pendiente"]

    def agg(rows: list[dict]) -> dict:
        staked = sum(_num(b.get("stake")) for b in rows)
        ret = sum(_num(b.get("retorno")) for b in rows)
        won = sum(1 for b in rows if b.get("estado") == "ganada")
        lost = sum(1 for b in rows if b.get("estado") == "perdida")
        return {
            "n": len(rows), "won": won, "lost": lost, "staked": staked,
            "returned": ret, "profit": ret - staked,
            "roi": (ret - staked) / staked if staked else 0.0,
            "avg_odds": (sum(_num(b.get("cuota")) for b in rows) / len(rows)) if rows else 0.0,
            # break-even hit rate at these prices vs actual hit rate
            "breakeven_hit": (sum(1 / _num(b["cuota"]) for b in rows if _num(b.get("cuota")) > 1) / len(rows)) if rows else 0.0,
            "hit": won / (won + lost) if (won + lost) else 0.0,
        }

    def group(key: str) -> dict:
        out: dict[str, list] = {}
        for b in settled:
            out.setdefault(str(b.get(key, "?")), []).append(b)
        return {k: agg(v) for k, v in sorted(out.items())}

    singles = [b for b in settled if len(b.get("selecciones", [])) <= 1]
    combos = [b for b in settled if len(b.get("selecciones", [])) > 1]
    return {
        "total": agg(settled),
        "pending": {"n": len(pending), "staked": sum(_num(b.get("stake")) for b in pending),
                    "potential": sum(_num(b.get("retorno_potencial")) for b in pending)},
        "singles": agg(singles),
        "combos": agg(combos),
        "by_league": group("liga"),
        "by_type": group("tipo"),
    }


def _ledger_lines(s: dict) -> list[str]:
    t = s["total"]
    out = [
        f"Resueltas: {t['n']} ({t['won']} ganadas / {t['lost']} perdidas) · "
        f"apostado {t['staked']:.2f} € · retorno {t['returned']:.2f} € · "
        f"beneficio {t['profit']:+.2f} € · ROI {t['roi']:+.1%}",
        f"Acierto {t['hit']:.0%} vs {t['breakeven_hit']:.0%} necesario para no perder "
        f"(cuota media {t['avg_odds']:.2f})",
        f"Pendientes: {s['pending']['n']} · en juego {s['pending']['staked']:.2f} € · "
        f"retorno posible {s['pending']['potential']:.2f} €",
        f"Simples: ROI {s['singles']['roi']:+.1%} en {s['singles']['n']} · "
        f"Combinadas: ROI {s['combos']['roi']:+.1%} en {s['combos']['n']}",
    ]
    for k, v in s["by_league"].items():
        out.append(f"  {k}: {v['n']} apuestas · {v['profit']:+.2f} € · ROI {v['roi']:+.1%}")
    if t["n"] < 50:
        out.append("⚠️ Menos de 50 apuestas resueltas: el ROI aún es sobre todo suerte.")
    return out


# ── CLI ───────────────────────────────────────────────────────────────────────

def _csv(s: str | None) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()] if s else []


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="value", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("price", help="de-vig a full market: margin + fair odds per outcome")
    p.add_argument("odds", nargs="+")
    p.add_argument("--method", default="power", choices=["power", "multiplicative", "shin"])

    p = sub.add_parser("pick", help="value check + stake for one pick")
    p.add_argument("odds")
    p.add_argument("--prob", type=float, required=True, help="your win prob, 0-1 (or 1-100)")
    p.add_argument("--book", help="all prices of the market, comma-separated (shows the de-vigged anchor)")
    p.add_argument("--leg", type=int, help="index of this pick inside --book")
    p.add_argument("--bank", type=float, help="bankroll in € to size the stake")
    p.add_argument("--min-ev", type=float, default=DEFAULT_MIN_EV)

    p = sub.add_parser("combo", help="combo EV from legs ODDS:PROB")
    p.add_argument("legs", nargs="+", help="e.g. 1.80:0.60 2.10:0.52")
    p.add_argument("--odds", help="combo price offered (default: product of legs)")

    p = sub.add_parser("clv", help="closing-line value of a price you took")
    p.add_argument("taken")
    p.add_argument("--close", required=True, help="closing prices of the whole market, comma-separated")
    p.add_argument("--leg", type=int, default=0)

    p = sub.add_parser("ledger", help="bankroll summary from apuestas/data.json")
    p.add_argument("path", nargs="?", default="/mnt/project-files/apuestas/data.json")
    p.add_argument("--json", action="store_true")

    a = ap.parse_args(argv)
    if a.cmd == "price":
        decs = [parse_odds(x) for x in a.odds]
        fair = devig(decs, a.method)
        print(f"Margen de la casa: {overround(decs):.1%}")
        for d, q in zip(decs, fair):
            print(f"  {d:6.2f} → prob. justa {q:6.1%} · cuota justa {fair_odds(q):.2f}")
    elif a.cmd == "pick":
        prob = a.prob / 100 if a.prob > 1 else a.prob
        ev = evaluate_pick(a.odds, prob, _csv(a.book) or None, a.leg, a.min_ev)
        print("\n".join(ev.lines(a.bank)))
    elif a.cmd == "combo":
        legs = []
        for raw in a.legs:
            o, q = raw.rsplit(":", 1)
            q = float(q)
            legs.append((parse_odds(o), q / 100 if q > 1 else q))
        r = evaluate_combo(legs, parse_odds(a.odds) if a.odds else None)
        print(f"{r['legs']} selecciones · cuota {r['odds']:.2f} · prob. {r['prob']:.1%} · "
              f"cuota justa {r['fair_odds']:.2f} · EV {r['ev']:+.1%}")
        bad = [i + 1 for i, e in enumerate(r["leg_evs"]) if e < 0]
        if bad:
            print(f"⚠️ Selecciones sin valor por sí solas: {bad} — restan EV a la combinada")
    elif a.cmd == "clv":
        r = clv(a.taken, _csv(a.close), a.leg)
        print(f"Cogiste {r['taken']:.2f}, cerró {r['close']:.2f} (prob. justa {r['close_fair_prob']:.1%}) "
              f"→ CLV {r['clv']:+.1%}")
    elif a.cmd == "ledger":
        s = ledger_summary(json.loads(Path(a.path).read_text(encoding="utf-8")))
        print(json.dumps(s, indent=2, ensure_ascii=False) if a.json else "\n".join(_ledger_lines(s)))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
