#!/usr/bin/env python3
"""Daily runner for Jed vs. The Market: fetch, strategy bake-off, decide & log, render scoreboard, and alert selectively."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
from pathlib import Path

import importlib.util
import sys

import pandas as pd

import torch

from src.autoresearch import generate_tear_sheet_and_predictions
from src.autoresearch_loop import load_recent_research_notes, run_autoresearch_cycle, run_pytorch_autoresearch_cycle
from src.data_fetch import fetch_ticker_bundle
from src.eval_harness import evaluate_strategy
from src.jed import BENCHMARKS, fetch_benchmark_prices, update_jed_portfolio
from src.ledger import append_predictions, evaluate_accuracy_matrix
from src.publish import render_all

ROOT = Path(__file__).resolve().parent
WEEKLY_RECAP_WEEKDAY = 6  # Sunday (0=Mon .. 6=Sun)


def _load_train_module(strategy_path: Path):
    spec = importlib.util.spec_from_file_location("jed_active_train", str(strategy_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["jed_active_train"] = mod
    spec.loader.exec_module(mod)
    return mod


def should_publish_release(
    jed: dict,
    run_date: str,
    force_release: bool = False,
    weekly_recap_weekday: int = WEEKLY_RECAP_WEEKDAY,
) -> tuple[bool, list[str]]:
    """Alert via GitHub Release only on trades, SPY lead changes, or the weekly recap day."""
    reasons: list[str] = []
    if jed.get("today_trades"):
        reasons.append("trade")
    if jed.get("lead_changed"):
        reasons.append("lead_change")
    if dt.date.fromisoformat(run_date).weekday() == weekly_recap_weekday:
        reasons.append("weekly_recap")
    if force_release and not reasons:
        reasons.append("forced")
    return bool(reasons), reasons


def _release_title_for_reasons(run_date: str, reasons: list[str]) -> str:
    if reasons == ["weekly_recap"]:
        return f"Jed Weekly Recap — {run_date}"
    labels = []
    if "trade" in reasons:
        labels.append("Trade")
    if "lead_change" in reasons:
        labels.append("Lead Change")
    if "weekly_recap" in reasons:
        labels.append("Weekly Recap")
    tag_str = " + ".join(labels) if labels else "Update"
    return f"Jed Alert ({tag_str}) — {run_date}"


def publish_to_github(
    run_date: str,
    digest_md: Path,
    digest_pdf: Path,
    extra_assets: list[Path],
    jed: dict | None = None,
    force_release: bool = False,
) -> bool:
    """Commit and push daily live scoreboard & research log; cut a Release alert only for trades, lead changes, or weekly recap."""
    subprocess.run(["git", "add", "."], cwd=str(ROOT), check=True)
    diff = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=str(ROOT))
    if diff.returncode != 0:
        subprocess.run(["git", "commit", "-m", f"Jed daily log ({run_date})"], cwd=str(ROOT), check=True)
    subprocess.run(["git", "push", "-u", "origin", "main"], cwd=str(ROOT), check=True)

    alert, reasons = should_publish_release(jed or {}, run_date, force_release=force_release)
    if not alert:
        print(f"Quiet day ({run_date}): dashboard and research log updated, no release alert sent.")
        return False

    recap_md = ROOT / "out" / "weekly_recap.md"
    notes_file = recap_md if (reasons == ["weekly_recap"] and recap_md.exists()) else digest_md
    title = _release_title_for_reasons(run_date, reasons)

    tag = f"Jed-Market-{run_date}"
    assets = [str(p) for p in [digest_pdf, digest_md, recap_md, *extra_assets] if p.exists()]
    exists = subprocess.run(["gh", "release", "view", tag], cwd=str(ROOT), capture_output=True)
    if exists.returncode == 0:
        subprocess.run(["gh", "release", "upload", tag, "--clobber", *assets], cwd=str(ROOT), check=True)
    else:
        subprocess.run(
            [
                "gh", "release", "create", tag,
                "--title", title,
                "--notes-file", str(notes_file),
                *assets,
            ],
            cwd=str(ROOT),
            check=True,
        )
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Jed vs. The Market daily update.")
    parser.add_argument("--publish", action="store_true", help="Commit, push to main, and alert on trades/lead changes/weekly recap.")
    parser.add_argument("--force-release", action="store_true", help="Force a GitHub Release alert even on a quiet day.")
    parser.add_argument("--skip-autoresearch", action="store_true", help="Skip the Karpathy autoresearch hypothesis step.")
    parser.add_argument("--skip-prepare", action="store_true", help="Reuse existing data/cache/dataset.pt without re-downloading.")
    parser.add_argument("--require-trained", action="store_true", help="Fail if data/model.pt is not yet trained.")
    args = parser.parse_args()

    cfg_path = ROOT / "config.json"
    if not cfg_path.exists():
        cfg_path = ROOT / "watchlist.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    data_dir = ROOT / "data"
    ar_date = dt.date.today().isoformat()
    llm_cfg = cfg["llm"]
    autoresearch_cfg = cfg.get("autoresearch", {})
    model_label = f"{llm_cfg.get('provider', 'ollama')}:{llm_cfg.get('model', 'qwen3:8b')}"
    sec_ua = cfg.get("sec_user_agent", "JedVsTheMarket/1.0 (research@example.com)")

    strategy_path = ROOT / "train.py"
    program_path = ROOT / "program.md"
    dataset_path = data_dir / "cache" / "dataset.pt"
    model_path = data_dir / "model.pt"
    train_mod = _load_train_module(strategy_path) if strategy_path.exists() else None

    held_tickers: list[str] = []
    port_path = data_dir / "jed_portfolio.json"
    if port_path.exists():
        try:
            held_tickers = list((json.loads(port_path.read_text(encoding="utf-8")).get("holdings") or {}).keys())
        except Exception:
            held_tickers = []

    is_pytorch_mode = bool(train_mod and hasattr(train_mod, "train_and_eval") and hasattr(train_mod, "predict_weights_from_checkpoint"))
    strategy_weights: dict[str, float] = {}
    eval_res: dict | None = None

    if is_pytorch_mode:
        if args.require_trained and not model_path.exists():
            raise RuntimeError(f"Pre-Day-1 gate: {model_path} not found. Run `uv run prepare.py && uv run train.py` first.")

        needs_prepare = (
            not dataset_path.exists()
            or (dt.datetime.now().timestamp() - dataset_path.stat().st_mtime) > 12 * 3600
        )
        if not args.skip_prepare and needs_prepare:
            import prepare
            prepare.prepare_all()

        if dataset_path.exists():
            ds = torch.load(dataset_path, map_location="cpu", weights_only=False)
            if not args.skip_autoresearch:
                ar_res = run_pytorch_autoresearch_cycle(
                    strategy_path=strategy_path,
                    data_dir=data_dir,
                    dataset=ds,
                    llm_cfg=llm_cfg,
                    **autoresearch_cfg,
                    run_date=ar_date,
                    model_path=model_path,
                    program_path=program_path,
                )
                print(f"Autoresearch ({ar_res['status']}): {ar_res['research_note']}")
                eval_res = ar_res.get("incumbent")
                train_mod = _load_train_module(strategy_path)
            elif not model_path.exists():
                eval_res = train_mod.train_and_eval(dataset=ds, save_path=model_path)

            if model_path.exists():
                strategy_weights = train_mod.predict_weights_from_checkpoint(
                    model_path, ds["latest_x"], ds["latest_tickers"]
                )
        universe = list(dict.fromkeys([*strategy_weights.keys(), *held_tickers, "SPY"]))
        bundles = [fetch_ticker_bundle(t, sec_ua, data_dir) for t in universe]
    else:
        universe = list(dict.fromkeys([*(cfg.get("tickers") or ["NVDA", "GOOGL", "AMZN", "SPY"]), *held_tickers]))
        bundles = [fetch_ticker_bundle(t, sec_ua, data_dir) for t in universe]
        spy_bundle = next((b for b in bundles if b.get("ticker") == "SPY"), None) or fetch_ticker_bundle("SPY", sec_ua, data_dir)
        spy_hist = spy_bundle.get("history")
        if not args.skip_autoresearch and strategy_path.exists() and spy_hist is not None and not spy_hist.empty:
            ar_res = run_autoresearch_cycle(
                strategy_path=strategy_path,
                data_dir=data_dir,
                bundles=bundles,
                spy_history=spy_hist,
                llm_cfg=llm_cfg,
                run_date=ar_date,
                program_path=program_path,
            )
            eval_res = ar_res.get("incumbent")

    run_date = dt.date.today().isoformat()

    winner = {
        "strategy_id": "train_py",
        "strategy_name": (eval_res or {}).get("strategy_name") or getattr(train_mod, "STRATEGY_NAME", "train.py"),
        "walk_forward_mae_pct": (eval_res or {}).get("max_drawdown_pct", 0.0),
        "range_hit_rate_pct": (eval_res or {}).get("beat_spy_rate_pct", 0.0),
        "score": (eval_res or {}).get("score", 0.0),
        "mean_excess_return_pct": (eval_res or {}).get("mean_excess_return_pct", 0.0),
        "strategy": {
            "id": "train_py",
            "name": (eval_res or {}).get("strategy_name") or "train.py",
            "annual_growth_bias": 0.06,
            "mean_reversion_weight": 0.25,
            "band_width_pct": 0.12,
            "prompt_focus": getattr(train_mod, "STRATEGY_HYPOTHESIS", "Maximize out-of-sample excess return vs SPY."),
        },
    }

    items = []
    current_prices = {}
    for b in bundles:
        analysis = generate_tear_sheet_and_predictions(b, winner, cfg["horizons_days"], llm_cfg, as_of_date=run_date)
        if b["price"] is not None:
            current_prices[b["ticker"]] = b["price"]
            append_predictions(
                data_dir=data_dir,
                run_date=run_date,
                ticker=b["ticker"],
                current_price=b["price"],
                predictions=analysis["predictions"],
                horizons_days=cfg["horizons_days"],
                model_label=model_label,
                strategy_id=winner["strategy_id"],
            )
        items.append({"bundle": b, "analysis": analysis})

    bench_prices = fetch_benchmark_prices(cfg.get("benchmarks", BENCHMARKS))
    ar_notes = load_recent_research_notes(data_dir, limit=5)
    jed = update_jed_portfolio(
        data_dir,
        run_date,
        items,
        bench_prices,
        llm_cfg=llm_cfg,
        model_label=model_label,
        winner=winner,
        autoresearch_notes=ar_notes,
        strategy_weights=strategy_weights,
    )
    matrix = evaluate_accuracy_matrix(data_dir, current_prices, run_date)
    digest_md, html_path, pdf_path = render_all(ROOT, run_date, model_label, winner, items, matrix, jed)
    print(f"Generated {digest_md}, {html_path}, {pdf_path}")

    if args.publish:
        publish_to_github(
            run_date,
            digest_md,
            pdf_path,
            [
                data_dir / "predictions.jsonl",
                data_dir / "jed_portfolio.json",
                data_dir / "jed_log.jsonl",
                data_dir / "research_notes.jsonl",
                data_dir / "results.tsv",
            ],
            jed=jed,
            force_release=args.force_release,
        )


if __name__ == "__main__":
    main()
