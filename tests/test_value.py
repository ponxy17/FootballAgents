"""Value-betting toolkit — pure maths, hermetic."""

from __future__ import annotations


import pytest

from worldcupagents.value import (
    clv, devig, evaluate_combo, evaluate_pick, kelly_stake, ledger_summary, main,
    overround, parse_odds,
)


def test_parse_odds_formats():
    assert parse_odds("2.10") == pytest.approx(2.10)
    assert parse_odds("11/10") == pytest.approx(2.10)
    assert parse_odds("evs") == 2.0
    assert parse_odds("+150") == pytest.approx(2.5)
    assert parse_odds("-200") == pytest.approx(1.5)
    assert parse_odds("1,85") == pytest.approx(1.85)
    with pytest.raises(ValueError):
        parse_odds("1.0")


@pytest.mark.parametrize("method", ["multiplicative", "power", "shin"])
def test_devig_sums_to_one_and_keeps_order(method):
    book = [2.10, 3.40, 3.60]
    fair = devig(book, method)
    assert sum(fair) == pytest.approx(1.0)
    assert fair[0] > fair[1] > fair[2]
    assert overround(book) > 0


def test_power_takes_more_margin_from_longshot():
    book = [1.30, 5.00, 9.00]
    mult, power = devig(book, "multiplicative"), devig(book, "power")
    assert power[2] < mult[2] and power[0] > mult[0]


def test_pick_value_and_stake():
    ev = evaluate_pick("2.10", 0.55)
    assert ev.ev == pytest.approx(0.155)
    assert ev.is_value and 0 < ev.stake_frac <= 0.03
    no = evaluate_pick("2.10", 0.48)
    assert not no.is_value and no.stake_frac == 0.0


def test_pick_flags_big_gap_vs_market():
    ev = evaluate_pick("3.60", 0.45, book=["2.10", "3.40", "3.60"])
    assert ev.market_fair is not None and ev.market_fair < 0.3
    assert "evidencia" in ev.note


def test_kelly_zero_without_edge():
    assert kelly_stake(0.40, 2.0) == 0.0
    assert kelly_stake(0.60, 2.0, fraction=1.0, cap=1.0) == pytest.approx(0.20)


def test_combo_ev():
    r = evaluate_combo([(1.80, 0.60), (2.10, 0.52)])
    assert r["odds"] == pytest.approx(3.78)
    assert r["prob"] == pytest.approx(0.312)
    assert r["ev"] == pytest.approx(0.312 * 3.78 - 1)


def test_clv_positive_when_price_shortens():
    r = clv("2.10", ["1.90", "3.60", "4.20"], leg=0)
    assert r["clv"] > 0 and r["price_move"] > 0


def test_ledger_summary():
    data = {"apuestas": [
        {"stake": 10, "cuota": 2.0, "estado": "ganada", "retorno": 20, "liga": "LaLiga",
         "tipo": "Simple", "selecciones": [{}]},
        {"stake": 5, "cuota": 7.0, "estado": "perdida", "retorno": 0, "liga": "Premier",
         "tipo": "Doble", "selecciones": [{}, {}]},
        {"stake": 3, "cuota": 4.0, "estado": "pendiente", "retorno": 0, "retorno_potencial": 12,
         "liga": "LaLiga", "tipo": "Simple", "selecciones": [{}]},
    ]}
    s = ledger_summary(data)
    assert s["total"]["n"] == 2 and s["total"]["profit"] == pytest.approx(5)
    assert s["total"]["roi"] == pytest.approx(5 / 15)
    assert s["pending"]["n"] == 1 and s["pending"]["potential"] == 12
    assert s["combos"]["roi"] == -1.0 and s["singles"]["roi"] == 1.0
    assert set(s["by_league"]) == {"LaLiga", "Premier"}


def test_cli_smoke(capsys):
    assert main(["pick", "11/10", "--prob", "55", "--bank", "100"]) == 0
    out = capsys.readouterr().out
    assert "VALOR" in out and "€" in out
    assert main(["price", "2.10", "3.40", "3.60"]) == 0
    assert main(["combo", "1.80:0.6", "2.10:0.52"]) == 0
