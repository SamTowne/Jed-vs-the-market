"""Karpathy-style autoresearch loop: hypothesize -> edit active_strategy.py -> eval -> keep/discard -> log."""

from __future__ import annotations

import ast
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

from src.eval_harness import evaluate_strategy
from src.llm import call_llm, extract_json

_FORBIDDEN_MODULES = {
    "os", "sys", "subprocess", "socket", "urllib", "requests", "pathlib",
    "shutil", "importlib", "ctypes", "pickle", "http", "ftplib",
}
_FORBIDDEN_CALLS = {"eval", "exec", "compile", "open", "__import__"}


def validate_strategy_code(code: str) -> tuple[bool, str]:
    """Static AST sandbox check for challenger strategy Python code."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"

    has_target_fn = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _FORBIDDEN_MODULES:
                    return False, f"Forbidden import: {root}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in _FORBIDDEN_MODULES:
                return False, f"Forbidden import: {root}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _FORBIDDEN_CALLS:
                return False, f"Forbidden builtin call: {node.func.id}"
        elif isinstance(node, ast.FunctionDef) and node.name == "target_weights":
            has_target_fn = True

    if not has_target_fn:
        return False, "Missing def target_weights(history_by_ticker, fundamentals_by_ticker, as_of_date)"
    return True, ""


def _load_module_from_path(path: Path, mod_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load strategy module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _append_results_tsv(data_dir: Path, row: dict[str, Any]) -> None:
    tsv_path = data_dir / "results.tsv"
    data_dir.mkdir(parents=True, exist_ok=True)
    header = "date\tstatus\tscore\texcess_pct\tbeat_spy_pct\tstrategy_name\thypothesis\n"
    if not tsv_path.exists():
        tsv_path.write_text(header, encoding="utf-8")
    hyp = str(row.get("hypothesis", "")).replace("\t", " ").replace("\n", " ")[:180]
    name = str(row.get("strategy_name", "")).replace("\t", " ").replace("\n", " ")[:80]
    line = (
        f"{row['date']}\t{row['status']}\t{row['score']}\t"
        f"{row['excess_pct']}\t{row['beat_spy_pct']}\t{name}\t{hyp}\n"
    )
    with tsv_path.open("a", encoding="utf-8") as f:
        f.write(line)


def _append_research_note(data_dir: Path, entry: dict[str, Any]) -> list[dict[str, Any]]:
    notes_path = data_dir / "research_notes.jsonl"
    data_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    if notes_path.exists():
        rows = [
            json.loads(line)
            for line in notes_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    rows.append(entry)
    notes_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return rows


def load_recent_research_notes(data_dir: Path, limit: int = 5) -> list[dict[str, Any]]:
    notes_path = data_dir / "research_notes.jsonl"
    if not notes_path.exists():
        return []
    rows = [
        json.loads(line)
        for line in notes_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return rows[-limit:]


def run_autoresearch_cycle(
    strategy_path: Path,
    data_dir: Path,
    bundles: list[dict],
    spy_history: pd.DataFrame,
    llm_cfg: dict | None,
    run_date: str,
    program_path: Path | None = None,
    horizon_days: int = 90,
    step_days: int = 30,
    min_prior_days: int = 120,
    min_samples: int = 3,
) -> dict[str, Any]:
    """Run one Karpathy autoresearch experiment: hypothesize -> eval -> keep/discard -> log."""
    incumbent_code = strategy_path.read_text(encoding="utf-8")
    incumbent_mod = _load_module_from_path(strategy_path, "jed_incumbent_strategy")
    incumbent_eval = evaluate_strategy(
        incumbent_mod,
        bundles=bundles,
        spy_history=spy_history,
        horizon_days=horizon_days,
        step_days=step_days,
        min_prior_days=min_prior_days,
        min_samples=min_samples,
    )

    data_dir.mkdir(parents=True, exist_ok=True)
    best_path = data_dir / "best_strategy.json"

    if not llm_cfg:
        best_path.write_text(json.dumps(incumbent_eval, indent=2), encoding="utf-8")
        return {
            "kept": False,
            "status": "baseline",
            "hypothesis": "Evaluated incumbent strategy without LLM challenger.",
            "strategy_name": incumbent_eval.get("strategy_name", ""),
            "research_note": f"Evaluated {incumbent_eval.get('strategy_name')} (score {incumbent_eval.get('score')}).",
            "incumbent": incumbent_eval,
            "challenger": None,
        }

    program_text = program_path.read_text(encoding="utf-8") if program_path and program_path.exists() else ""
    recent_notes = load_recent_research_notes(data_dir, limit=5)

    prompt = f"""{program_text}

Current Date: {run_date}
Incumbent Strategy Evaluation: {json.dumps(incumbent_eval)}
Recent Experiment Notes: {json.dumps(recent_notes)}
Available Tickers in Bundles: {[b.get('ticker') for b in bundles] + ['SPY']}

Current `strategies/active_strategy.py`:
```python
{incumbent_code}
```

Propose ONE concrete hypothesis and return the complete updated Python module for `strategies/active_strategy.py`.
Return ONLY valid JSON:
{{
  "hypothesis": "<1-2 sentences describing what you are testing and why>",
  "strategy_name": "<short descriptive name>",
  "code": "<complete valid python module defining STRATEGY_NAME, STRATEGY_HYPOTHESIS, target_weights(history_by_ticker, fundamentals_by_ticker, as_of_date)>",
  "research_note": "<1-2 crisp factual sentences summarizing the hypothesis>"
}}"""

    hypothesis = "No valid challenger generated."
    challenger_name = incumbent_eval.get("strategy_name", "")
    research_note = "LLM challenger skipped or failed to parse."
    challenger_eval: dict[str, Any] = {"valid": False, "score": -999.0, "error": "not run"}
    kept = False
    status = "discard"

    try:
        parsed = extract_json(call_llm(prompt, llm_cfg))
        hypothesis = str(parsed.get("hypothesis", hypothesis)).strip()
        challenger_name = str(parsed.get("strategy_name", challenger_name)).strip() or challenger_name
        research_note = str(parsed.get("research_note", hypothesis)).strip()
        code = str(parsed.get("code", "")).strip()

        safe, safe_err = validate_strategy_code(code)
        if not safe:
            challenger_eval = {"valid": False, "score": -999.0, "error": safe_err}
            research_note = f"Discarded ({safe_err}). {research_note}"
        else:
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
                tf.write(code)
                tmp_path = Path(tf.name)
            try:
                challenger_mod = _load_module_from_path(tmp_path, f"jed_challenger_{run_date.replace('-', '_')}")
                challenger_eval = evaluate_strategy(
                    challenger_mod,
                    bundles=bundles,
                    spy_history=spy_history,
                    horizon_days=horizon_days,
                    step_days=step_days,
                    min_prior_days=min_prior_days,
                    min_samples=min_samples,
                )
            finally:
                tmp_path.unlink(missing_ok=True)

            if challenger_eval.get("valid") and float(challenger_eval.get("score", -999.0)) > float(incumbent_eval.get("score", -999.0)):
                strategy_path.write_text(code, encoding="utf-8")
                kept = True
                status = "keep"
                research_note = (
                    f"KEPT {challenger_name} (score {challenger_eval['score']} > {incumbent_eval['score']}, "
                    f"excess {challenger_eval['mean_excess_return_pct']:+.2f}% vs SPY). {research_note}"
                )
            else:
                reason = challenger_eval.get("error") or (
                    f"score {challenger_eval.get('score')} <= {incumbent_eval.get('score')}"
                )
                research_note = f"DISCARDED {challenger_name} ({reason}). {research_note}"
    except Exception as exc:
        challenger_eval = {"valid": False, "score": -999.0, "error": f"{type(exc).__name__}: {exc}"}
        research_note = f"Autoresearch error ({type(exc).__name__}: {exc}); kept incumbent."

    active_eval = challenger_eval if kept else incumbent_eval
    best_path.write_text(json.dumps(active_eval, indent=2), encoding="utf-8")

    _append_results_tsv(data_dir, {
        "date": run_date,
        "status": status,
        "score": challenger_eval.get("score", -999.0),
        "excess_pct": challenger_eval.get("mean_excess_return_pct", 0.0),
        "beat_spy_pct": challenger_eval.get("beat_spy_rate_pct", 0.0),
        "strategy_name": challenger_name,
        "hypothesis": hypothesis,
    })
    _append_research_note(data_dir, {
        "date": run_date,
        "status": status,
        "kept": kept,
        "strategy_name": challenger_name,
        "hypothesis": hypothesis,
        "research_note": research_note,
        "incumbent_score": incumbent_eval.get("score"),
        "challenger_score": challenger_eval.get("score"),
    })

    return {
        "kept": kept,
        "status": status,
        "hypothesis": hypothesis,
        "strategy_name": challenger_name,
        "research_note": research_note,
        "incumbent": incumbent_eval,
        "challenger": challenger_eval,
    }
