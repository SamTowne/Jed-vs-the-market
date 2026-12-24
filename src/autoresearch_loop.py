"""Karpathy-style autoresearch loop: hypothesize -> patch/edit active_strategy.py -> eval -> keep/discard -> log."""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import subprocess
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


def _git_short_commit(cwd: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()[:7]
    except Exception:
        pass
    return "local"


def _should_keep(
    challenger_eval: dict[str, Any],
    incumbent_eval: dict[str, Any],
    challenger_loc: int,
    incumbent_loc: int,
) -> tuple[bool, str]:
    """Karpathy keep/discard rule with simplicity criterion."""
    if not challenger_eval.get("valid"):
        return False, str(challenger_eval.get("error") or "invalid")
    c_score = float(challenger_eval.get("score", -999.0))
    i_score = float(incumbent_eval.get("score", -999.0))
    loc_delta = challenger_loc - incumbent_loc
    if loc_delta > 20 and c_score < i_score + 0.05:
        return False, f"simplicity gate: +{loc_delta} LOC for only {c_score - i_score:+.3f} score"
    if challenger_loc <= incumbent_loc and c_score >= i_score:
        return True, "simplification win"
    if c_score > i_score:
        return True, "score improved"
    return False, f"score {c_score} <= {i_score}"


def validate_strategy_code(code: str) -> tuple[bool, str]:
    """Static AST sandbox check for challenger train.py code."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"

    has_entry = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _FORBIDDEN_MODULES and root != "pathlib":
                    return False, f"Forbidden import: {root}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root in _FORBIDDEN_MODULES and root != "pathlib":
                return False, f"Forbidden import: {root}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _FORBIDDEN_CALLS:
                return False, f"Forbidden builtin call: {node.func.id}"
        elif isinstance(node, ast.FunctionDef) and node.name in {"target_weights", "train_and_eval"}:
            has_entry = True

    if not has_entry:
        return False, "Missing def train_and_eval(...) or def target_weights(...)"
    return True, ""


def apply_strategy_mutation(incumbent_code: str, parsed: dict[str, Any]) -> tuple[str | None, str]:
    """
    Apply one of three mutation modes from an LLM proposal:
      1. config_patch: dict of StrategyConfig field overrides
      2. search_replace: {"old": "...", "new": "..."} targeted code edit
      3. code: full replacement Python module
    """
    if isinstance(parsed.get("code"), str) and parsed["code"].strip():
        return parsed["code"].strip(), ""

    if isinstance(parsed.get("search_replace"), dict):
        sr = parsed["search_replace"]
        old = str(sr.get("old", ""))
        new = str(sr.get("new", ""))
        if not old or old not in incumbent_code:
            return None, "search_replace 'old' snippet not found in train.py"
        return incumbent_code.replace(old, new, 1), ""

    if isinstance(parsed.get("config_patch"), dict) and parsed["config_patch"]:
        updated = incumbent_code
        applied = 0
        for field, val in parsed["config_patch"].items():
            if not re.match(r"^[a-zA-Z_][a-zA-Z0-9_]*$", str(field)):
                continue
            pattern = re.compile(rf"^(\s*{re.escape(str(field))}\s*:\s*[^=\n]+=\s*)([^\n]+)$", re.MULTILINE)
            if pattern.search(updated):
                updated = pattern.sub(rf"\g<1>{repr(val)}", updated, count=1)
                applied += 1
        if applied == 0:
            return None, "config_patch matched no StrategyConfig fields"
        return updated, ""

    return None, "Proposal missing 'config_patch', 'search_replace', or 'code'"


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
    header = "date\tcommit\tstatus\tscore\texcess_pct\tbeat_spy_pct\tloc\tstrategy_name\thypothesis\n"
    if not tsv_path.exists():
        tsv_path.write_text(header, encoding="utf-8")
    hyp = str(row.get("hypothesis", "")).replace("\t", " ").replace("\n", " ")[:180]
    name = str(row.get("strategy_name", "")).replace("\t", " ").replace("\n", " ")[:80]
    line = (
        f"{row['date']}\t{row.get('commit', 'local')}\t{row['status']}\t{row['score']}\t"
        f"{row['excess_pct']}\t{row['beat_spy_pct']}\t{row.get('loc', 0)}\t{name}\t{hyp}\n"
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
    max_experiments: int = 5,
) -> dict[str, Any]:
    """Run a multi-experiment Karpathy autoresearch cycle: hypothesize -> patch -> eval -> keep/discard -> log."""
    incumbent_code = strategy_path.read_text(encoding="utf-8")
    incumbent_mod = _load_module_from_path(strategy_path, f"jed_incumbent_{run_date.replace('-', '_')}")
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
            "experiments_run": 0,
            "kept_count": 0,
            "hypothesis": "Evaluated incumbent strategy without LLM challenger.",
            "strategy_name": incumbent_eval.get("strategy_name", ""),
            "research_note": f"Evaluated {incumbent_eval.get('strategy_name')} (score {incumbent_eval.get('score')}).",
            "incumbent": incumbent_eval,
            "challenger": None,
        }

    program_text = program_path.read_text(encoding="utf-8") if program_path and program_path.exists() else ""
    kept_count = 0
    last_summary: dict[str, Any] = {}
    last_challenger_eval: dict[str, Any] = {"valid": False, "score": -999.0}

    for exp_idx in range(1, max(1, max_experiments) + 1):
        recent_notes = load_recent_research_notes(data_dir, limit=8)
        prompt = f"""{program_text}

Current Date: {run_date} (Experiment {exp_idx}/{max_experiments})
Incumbent Strategy Evaluation: {json.dumps(incumbent_eval)}
Recent Experiment Notes: {json.dumps(recent_notes)}
Available Tickers in Bundles: {[b.get('ticker') for b in bundles] + ['SPY']}

Current `train.py`:
```python
{incumbent_code}
```

Propose ONE concrete, non-redundant hypothesis to beat the incumbent score ({incumbent_eval.get('score')}).
Choose ONE mutation format in your JSON response:
1. `"config_patch"`: `{{"field_name": new_value, ...}}` to tune `StrategyConfig` hyperparameters/weights/regime thresholds.
2. `"search_replace"`: `{{"old": "<exact existing snippet>", "new": "<replacement snippet>"}}` to modify signal, regime, or portfolio logic.
3. `"code"`: full Python module replacement (only if doing a structural rewrite).

Return ONLY valid JSON:
{{
  "hypothesis": "<1-2 sentences describing what you are testing and why>",
  "strategy_name": "<short descriptive name>",
  "config_patch": {{}},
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

            code, mut_err = apply_strategy_mutation(incumbent_code, parsed)
            if code is None:
                challenger_eval = {"valid": False, "score": -999.0, "error": mut_err}
                research_note = f"Discarded ({mut_err}). {research_note}"
            else:
                safe, safe_err = validate_strategy_code(code)
                if not safe:
                    challenger_eval = {"valid": False, "score": -999.0, "error": safe_err}
                    research_note = f"Discarded ({safe_err}). {research_note}"
                else:
                    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
                        tf.write(code)
                        tmp_path = Path(tf.name)
                    try:
                        challenger_mod = _load_module_from_path(
                            tmp_path, f"jed_challenger_{run_date.replace('-', '_')}_{exp_idx}"
                        )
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

                    challenger_loc = len(code.splitlines())
                    incumbent_loc = len(incumbent_code.splitlines())
                    keep_ok, keep_reason = _should_keep(challenger_eval, incumbent_eval, challenger_loc, incumbent_loc)
                    if keep_ok:
                        strategy_path.write_text(code, encoding="utf-8")
                        incumbent_code = code
                        incumbent_eval = challenger_eval
                        kept = True
                        kept_count += 1
                        status = "keep"
                        research_note = (
                            f"KEPT {challenger_name} ({keep_reason}: score {challenger_eval['score']}, "
                            f"excess {challenger_eval['mean_excess_return_pct']:+.2f}% vs SPY, {challenger_loc} LOC). {research_note}"
                        )
                    else:
                        research_note = f"DISCARDED {challenger_name} ({keep_reason}). {research_note}"
        except Exception as exc:
            challenger_eval = {"valid": False, "score": -999.0, "error": f"{type(exc).__name__}: {exc}"}
            research_note = f"Autoresearch error ({type(exc).__name__}: {exc}); kept incumbent."

        _append_results_tsv(data_dir, {
            "date": run_date,
            "commit": _git_short_commit(strategy_path.parent),
            "status": status,
            "score": challenger_eval.get("score", -999.0),
            "excess_pct": challenger_eval.get("mean_excess_return_pct", 0.0),
            "beat_spy_pct": challenger_eval.get("beat_spy_rate_pct", 0.0),
            "loc": len((code if kept else incumbent_code).splitlines()) if 'code' in locals() and code else len(incumbent_code.splitlines()),
            "strategy_name": challenger_name,
            "hypothesis": hypothesis,
        })
        _append_research_note(data_dir, {
            "date": run_date,
            "experiment": exp_idx,
            "status": status,
            "kept": kept,
            "strategy_name": challenger_name,
            "hypothesis": hypothesis,
            "research_note": research_note,
            "incumbent_score": incumbent_eval.get("score"),
            "challenger_score": challenger_eval.get("score"),
        })

        last_challenger_eval = challenger_eval
        last_summary = {
            "hypothesis": hypothesis,
            "strategy_name": challenger_name,
            "research_note": research_note,
        }

    best_path.write_text(json.dumps(incumbent_eval, indent=2), encoding="utf-8")

    return {
        "kept": kept_count > 0,
        "status": "keep" if kept_count > 0 else "discard",
        "experiments_run": max(1, max_experiments),
        "kept_count": kept_count,
        "hypothesis": last_summary.get("hypothesis", ""),
        "strategy_name": incumbent_eval.get("strategy_name", last_summary.get("strategy_name", "")),
        "research_note": (
            f"Ran {max(1, max_experiments)} experiments ({kept_count} kept). "
            f"Active score: {incumbent_eval.get('score')}. {last_summary.get('research_note', '')}"
        ),
        "incumbent": incumbent_eval,
        "challenger": last_challenger_eval,
    }


def _eval_pytorch_module(mod: Any, dataset: dict[str, Any], time_budget: float, save_path: Path) -> dict[str, Any]:
    res = mod.train_and_eval(dataset=dataset, time_budget=time_budget, save_path=save_path)
    return {
        "valid": True,
        "strategy_name": res.get("strategy_name", getattr(mod, "STRATEGY_NAME", "train.py")),
        "score": float(res.get("val_score", -999.0)),
        "mean_excess_return_pct": float(res.get("val_excess_pct", 0.0)),
        "beat_spy_rate_pct": float(res.get("beat_spy_rate", 0.0)),
        "max_drawdown_pct": float(res.get("max_drawdown_pct", 0.0)),
        "samples": int(res.get("samples", 0)),
        "num_params": int(res.get("num_params", 0)),
        "num_steps": int(res.get("num_steps", 0)),
    }


def run_pytorch_autoresearch_cycle(
    strategy_path: Path,
    data_dir: Path,
    dataset: dict[str, Any],
    llm_cfg: dict | None,
    run_date: str,
    model_path: Path | None = None,
    program_path: Path | None = None,
    time_budget: float = 30.0,
    max_experiments: int = 3,
) -> dict[str, Any]:
    """Run Karpathy autoresearch loop on PyTorch train.py, promoting data/model.pt only when val_score improves."""
    import shutil

    data_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = model_path or (data_dir / "model.pt")
    best_path = data_dir / "best_strategy.json"

    incumbent_code = strategy_path.read_text(encoding="utf-8")
    incumbent_mod = _load_module_from_path(strategy_path, f"jed_pt_incumbent_{run_date.replace('-', '_')}")
    incumbent_eval = _eval_pytorch_module(incumbent_mod, dataset, time_budget, ckpt_path)

    if not llm_cfg:
        best_path.write_text(json.dumps(incumbent_eval, indent=2), encoding="utf-8")
        return {
            "kept": False,
            "status": "baseline",
            "experiments_run": 0,
            "kept_count": 0,
            "hypothesis": "Trained baseline PyTorch train.py without LLM challenger.",
            "strategy_name": incumbent_eval.get("strategy_name", "train.py"),
            "research_note": f"Trained baseline {incumbent_eval.get('strategy_name')} (val_score {incumbent_eval.get('score')}).",
            "incumbent": incumbent_eval,
            "challenger": None,
        }

    program_text = program_path.read_text(encoding="utf-8") if program_path and program_path.exists() else ""
    kept_count = 0
    last_summary: dict[str, Any] = {}
    last_challenger_eval: dict[str, Any] = {"valid": False, "score": -999.0}

    for exp_idx in range(1, max(1, max_experiments) + 1):
        recent_notes = load_recent_research_notes(data_dir, limit=8)
        prompt = f"""{program_text}

Current Date: {run_date} (Experiment {exp_idx}/{max_experiments})
Incumbent PyTorch Evaluation: {json.dumps(incumbent_eval)}
Recent Experiment Notes: {json.dumps(recent_notes)}

Current `train.py`:
```python
{incumbent_code}
```

Propose ONE concrete PyTorch hypothesis (architecture, ModelConfig hyperparameters, loss, optimizer, LR schedule, or portfolio mapping) to beat incumbent val_score ({incumbent_eval.get('score')}).
Return ONLY valid JSON with one mutation (`config_patch`, `search_replace`, or `code`):
{{
  "hypothesis": "<1-2 sentences>",
  "strategy_name": "<short name>",
  "config_patch": {{}},
  "research_note": "<1-2 sentences>"
}}"""

        hypothesis = "No valid challenger generated."
        challenger_name = incumbent_eval.get("strategy_name", "train.py")
        research_note = "LLM challenger skipped or failed to parse."
        challenger_eval: dict[str, Any] = {"valid": False, "score": -999.0, "error": "not run"}
        kept = False
        status = "discard"
        code: str | None = None

        try:
            parsed = extract_json(call_llm(prompt, llm_cfg))
            hypothesis = str(parsed.get("hypothesis", hypothesis)).strip()
            challenger_name = str(parsed.get("strategy_name", challenger_name)).strip() or challenger_name
            research_note = str(parsed.get("research_note", hypothesis)).strip()

            code, mut_err = apply_strategy_mutation(incumbent_code, parsed)
            if code is None:
                challenger_eval = {"valid": False, "score": -999.0, "error": mut_err}
                research_note = f"Discarded ({mut_err}). {research_note}"
            else:
                safe, safe_err = validate_strategy_code(code)
                if not safe:
                    challenger_eval = {"valid": False, "score": -999.0, "error": safe_err}
                    research_note = f"Discarded ({safe_err}). {research_note}"
                else:
                    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
                        tf.write(code)
                        tmp_py = Path(tf.name)
                    tmp_ckpt = data_dir / f".tmp_model_{exp_idx}.pt"
                    try:
                        challenger_mod = _load_module_from_path(
                            tmp_py, f"jed_pt_challenger_{run_date.replace('-', '_')}_{exp_idx}"
                        )
                        challenger_eval = _eval_pytorch_module(challenger_mod, dataset, time_budget, tmp_ckpt)
                        challenger_loc = len(code.splitlines())
                        incumbent_loc = len(incumbent_code.splitlines())
                        keep_ok, keep_reason = _should_keep(challenger_eval, incumbent_eval, challenger_loc, incumbent_loc)
                        if keep_ok:
                            strategy_path.write_text(code, encoding="utf-8")
                            if tmp_ckpt.exists():
                                shutil.move(str(tmp_ckpt), str(ckpt_path))
                            incumbent_code = code
                            incumbent_eval = challenger_eval
                            kept = True
                            kept_count += 1
                            status = "keep"
                            research_note = (
                                f"KEPT {challenger_name} ({keep_reason}: val_score {challenger_eval['score']}, "
                                f"excess {challenger_eval['mean_excess_return_pct']:+.2f}% vs SPY). {research_note}"
                            )
                        else:
                            research_note = f"DISCARDED {challenger_name} ({keep_reason}). {research_note}"
                    finally:
                        tmp_py.unlink(missing_ok=True)
                        tmp_ckpt.unlink(missing_ok=True)
        except Exception as exc:
            challenger_eval = {"valid": False, "score": -999.0, "error": f"{type(exc).__name__}: {exc}"}
            research_note = f"Autoresearch error ({type(exc).__name__}: {exc}); kept incumbent."

        _append_results_tsv(data_dir, {
            "date": run_date,
            "commit": _git_short_commit(strategy_path.parent),
            "status": status,
            "score": challenger_eval.get("score", -999.0),
            "excess_pct": challenger_eval.get("mean_excess_return_pct", 0.0),
            "beat_spy_pct": challenger_eval.get("beat_spy_rate_pct", 0.0),
            "loc": len((code if kept and code else incumbent_code).splitlines()),
            "strategy_name": challenger_name,
            "hypothesis": hypothesis,
        })
        _append_research_note(data_dir, {
            "date": run_date,
            "experiment": exp_idx,
            "status": status,
            "kept": kept,
            "strategy_name": challenger_name,
            "hypothesis": hypothesis,
            "research_note": research_note,
            "incumbent_score": incumbent_eval.get("score"),
            "challenger_score": challenger_eval.get("score"),
        })
        last_challenger_eval = challenger_eval
        last_summary = {"hypothesis": hypothesis, "strategy_name": challenger_name, "research_note": research_note}

    best_path.write_text(json.dumps(incumbent_eval, indent=2), encoding="utf-8")
    return {
        "kept": kept_count > 0,
        "status": "keep" if kept_count > 0 else "discard",
        "experiments_run": max(1, max_experiments),
        "kept_count": kept_count,
        "hypothesis": last_summary.get("hypothesis", ""),
        "strategy_name": incumbent_eval.get("strategy_name", last_summary.get("strategy_name", "train.py")),
        "research_note": (
            f"Ran {max(1, max_experiments)} PyTorch experiments ({kept_count} kept). "
            f"Active val_score: {incumbent_eval.get('score')}. {last_summary.get('research_note', '')}"
        ),
        "incumbent": incumbent_eval,
        "challenger": last_challenger_eval,
    }
