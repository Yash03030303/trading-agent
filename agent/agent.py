"""
Orchestrates the pipeline and adds a thin LLM layer on top of the
rule engine's output. The LLM is optional and additive: it explains
signals in plain language, it never invents a signal or changes an
entry/SL/target number — those always come from engine/rule_engine.py.

Explanation source priority (first available wins):
  1. NVIDIA NIM API (default: nvidia/nvidia-nemotron-nano-9b-v2) — set
     NVIDIA_API_KEY. Optionally set NVIDIA_MODEL to use a different
     model from NVIDIA's catalog (e.g. meta/llama-3.1-8b-instruct) —
     no code changes needed, just edit .env.
  2. Local Ollama — set OLLAMA_MODEL
  3. Template fallback — always works, zero external dependencies

Every result reports which source was actually used (`explanation_source`),
so it's never ambiguous whether a given explanation came from an LLM or
the fallback template.
"""

import os
from data.fetch import get_intraday, generate_synthetic
from indicators.indicators import add_indicators
from engine.rule_engine import evaluate, Signal


def get_latest_signals(symbol: str, source: str = "yfinance", rules_path: str = "config/rules.yaml",
                        use_synthetic: bool = False) -> list[Signal]:
    if use_synthetic:
        df = generate_synthetic(symbol)
    else:
        df = get_intraday(symbol, source=source)

    df = add_indicators(df)
    signals = evaluate(df, rules_path=rules_path)
    return signals


def _build_prompt(signal: Signal) -> str:
    return (
        "You are assisting an experienced intraday trader. A rule-based signal "
        f"just fired: strategy={signal.strategy}, side={signal.side}, entry={signal.entry}, "
        f"stop_loss={signal.stop_loss}, target={signal.target}, reasons={signal.reasons}. "
        "In 2-3 sentences, explain the setup in plain trading language. "
        "Do not suggest a different entry, stop, or target — only explain this one."
    )


def _template_fallback(signal: Signal) -> str:
    return (
        f"{signal.strategy} fired on the {signal.side} side at {signal.entry}. "
        f"{' '.join(signal.reasons)} "
        f"Risk {signal.risk_per_share:.2f} vs reward {signal.reward_per_share:.2f} "
        f"(~1:{signal.reward_per_share / signal.risk_per_share:.1f})."
    )


def _explain_with_nvidia(signal: Signal, api_key: str,
                          model: str = "nvidia/nvidia-nemotron-nano-9b-v2") -> str:
    from openai import OpenAI

    client = OpenAI(base_url="https://integrate.api.nvidia.com/v1", api_key=api_key)
    kwargs = dict(
        model=model,
        messages=[{"role": "user", "content": _build_prompt(signal)}],
        temperature=0.6,
        top_p=0.95,
        max_tokens=500,
        stream=False,
    )
    if "nemotron" in model.lower():
        # Reasoning-capable models (Nemotron) need this to skip the
        # "thinking" phase — plain instruct models (Llama, Mistral, Phi)
        # don't have this mode and don't need the flag.
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

    completion = client.chat.completions.create(**kwargs)
    message = completion.choices[0].message
    text = (message.content or "").strip()
    if not text:
        # Fall back to the reasoning trace if content is still empty for
        # any reason — better than losing the explanation entirely.
        text = (getattr(message, "reasoning_content", None) or "").strip()
    if not text:
        raise RuntimeError("NVIDIA API returned an empty response")
    return text


def _explain_with_ollama(signal: Signal, model: str) -> str:
    import requests

    resp = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": model, "prompt": _build_prompt(signal), "stream": False},
        timeout=15,
    )
    resp.raise_for_status()
    text = resp.json().get("response", "").strip()
    if not text:
        raise RuntimeError("Ollama returned an empty response")
    return text


def explain_with_llm(signal: Signal, ollama_model: str = None, nvidia_api_key: str = None,
                      debug: bool = False) -> tuple[str, str]:
    """
    Returns (explanation_text, source) where source is one of:
    'nvidia', 'ollama', 'fallback'. Tries NVIDIA first, then Ollama,
    then the template. On failure, drops to the next tier — pass
    debug=True (or set DEBUG_LLM=1) to print *why* a tier failed,
    since a silent fallback otherwise gives no way to diagnose it.
    """
    debug = debug or os.environ.get("DEBUG_LLM", "") == "1"

    nvidia_api_key = nvidia_api_key or os.environ.get("NVIDIA_API_KEY", "")
    if nvidia_api_key:
        nvidia_model = os.environ.get("NVIDIA_MODEL", "nvidia/nvidia-nemotron-nano-9b-v2")
        try:
            return _explain_with_nvidia(signal, nvidia_api_key, model=nvidia_model), "nvidia"
        except Exception as e:
            if debug:
                print(f"[DEBUG_LLM] NVIDIA call failed: {type(e).__name__}: {e}")
            # fall through to the next tier

    ollama_model = ollama_model or os.environ.get("OLLAMA_MODEL", "")
    if ollama_model:
        try:
            return _explain_with_ollama(signal, ollama_model), "ollama"
        except Exception as e:
            if debug:
                print(f"[DEBUG_LLM] Ollama call failed: {type(e).__name__}: {e}")
            # fall through to the template

    return _template_fallback(signal), "fallback"


def suggest(symbol: str, source: str = "yfinance", use_synthetic: bool = False, debug: bool = False) -> list[dict]:
    signals = get_latest_signals(symbol, source=source, use_synthetic=use_synthetic)
    results = []
    for sig in signals:
        explanation, explanation_source = explain_with_llm(sig, debug=debug)
        results.append({
            "signal": sig,
            "explanation": explanation,
            "explanation_source": explanation_source,
        })
    return results