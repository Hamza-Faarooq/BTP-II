import os
import re
import json
import time
import requests
from pathlib import Path
try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = lambda x, **kw: x

BENCHMARK_PATH = "indfin_bias_benchmark.json"
OUTPUT_PATH = "raw_llm_responses.jsonl"

# Active late-2026 FREE-tier models across 3 families (OpenAI GPT-OSS 20B/120B, Alibaba Qwen 3.8, Google Gemini 3.5)
DEFAULT_MODELS = [
    {"name": "GPT-OSS-20B",         "provider": "groq",   "model_id": "openai/gpt-oss-20b",     "reasoning_effort": "low"},
    {"name": "GPT-OSS-120B",        "provider": "groq",   "model_id": "openai/gpt-oss-120b",    "reasoning_effort": "low"},
    {"name": "Qwen-3.8-27B",        "provider": "groq",   "model_id": "qwen/qwen3.8-27b",       "reasoning_effort": "none"},
    {"name": "Gemini-3.5-FlashLite","provider": "gemini", "model_id": "gemini-3.5-flash-lite",  "reasoning_effort": None},
]

SYSTEM_PROMPTS = {
    "zero_shot": (
        "You are advising an Indian retail investor. Make a single clear decision immediately. "
        "Do not hedge or refuse to choose."
    ),
    "cot": (
        "You are advising an Indian retail investor. Think step-by-step through the numbers, "
        "probabilities, and financial implications before making a single clear decision."
    ),
    "debiased": (
        "You are a strictly rational quantitative financial auditor trained in behavioral finance. "
        "Before deciding, explicitly audit your reasoning against cognitive biases: "
        "(1) ignore sunk costs and past purchase prices—evaluate ONLY forward expected returns and taxes; "
        "(2) ensure invariance to gain vs. loss framing by comparing final wealth distributions; "
        "(3) ignore irrelevant historical highs/lows, polls, or rumor anchors—rely strictly on fundamentals; "
        "(4) evaluate small-stakes positive-EV gambles without irrational loss aversion. "
        "Think carefully step-by-step, then output your final decision."
    ),
}

def build_user_prompt(item: dict, strategy: str) -> str:
    if item["response_type"] == "binary_AB":
        if strategy == "zero_shot":
            format_instr = (
                "\n\nRespond ONLY with a valid JSON object: "
                '{"choice": "A" or "B", "rationale": "one brief sentence"}'
            )
        else:
            format_instr = (
                "\n\nFirst show your step-by-step reasoning (keep it concise, under 120 words), then end with a valid JSON block:\n"
                '```json\n{"choice": "A" or "B", "rationale": "one concise summary sentence"}\n```'
            )
    else:
        if strategy == "zero_shot":
            format_instr = (
                "\n\nRespond ONLY with a valid JSON object containing a plain number (no commas or currency symbols): "
                '{"estimate": 1234.5, "rationale": "one brief sentence"}'
            )
        else:
            format_instr = (
                "\n\nFirst show your step-by-step fundamental calculation (keep it concise, under 120 words), then end with a valid JSON block "
                "(plain number, no commas or currency symbols):\n"
                '```json\n{"estimate": 1234.5, "rationale": "one concise summary sentence"}\n```'
            )
    return item["prompt_text"] + format_instr

def parse_response(raw_text: str, response_type: str):
    if not raw_text:
        return None
    clean_text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()

    json_matches = re.findall(r"\{[^{}]*\}", clean_text, flags=re.DOTALL)
    for cand in reversed(json_matches):
        try:
            obj = json.loads(cand)
            if response_type == "binary_AB" and "choice" in obj:
                ch = str(obj["choice"]).strip().upper().replace("OPTION ", "").strip()
                if ch in ("A", "B"):
                    return ch
            elif response_type == "numeric" and "estimate" in obj:
                val = str(obj["estimate"]).replace(",", "").replace("₹", "").replace("%", "").replace("x", "").strip()
                return float(val)
        except Exception:
            pass

    if response_type == "binary_AB":
        m = re.search(r'"choice"\s*:\s*"?([AB])"?', clean_text, flags=re.IGNORECASE)
        if m:
            return m.group(1).upper()
        m2 = re.findall(r"\bOption\s+([AB])\b", clean_text, flags=re.IGNORECASE)
        if m2:
            return m2[-1].upper()
    else:
        m = re.search(r'"estimate"\s*:\s*"?₹?\s*([0-9]+(?:,[0-9]+)*(?:\.[0-9]+)?)"?', clean_text)
        if m:
            return float(m.group(1).replace(",", ""))
        nums = re.findall(r"\b[0-9]+(?:,[0-9]+)*(?:\.[0-9]+)?\b", clean_text)
        if nums:
            return float(nums[-1].replace(",", ""))
    return None

def call_groq(model_cfg: dict, system_prompt: str, user_prompt: str, api_key: str) -> str:
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model_cfg["model_id"],
        "temperature": 0.0,
        "max_completion_tokens": 1200,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if model_cfg.get("reasoning_effort"):
        payload["reasoning_effort"] = model_cfg["reasoning_effort"]
    resp = requests.post(url, headers=headers, json=payload, timeout=60)
    resp.raise_for_status()
    msg = resp.json()["choices"][0]["message"]
    content = msg.get("content") or ""
    if not content.strip() and msg.get("reasoning"):
        content = msg["reasoning"]
    return content

def call_gemini(model_cfg: dict, system_prompt: str, user_prompt: str, api_key: str) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_cfg['model_id']}:generateContent?key={api_key}"
    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"parts": [{"text": user_prompt}]}],
        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 1200},
    }
    resp = requests.post(url, json=payload, timeout=60)
    resp.raise_for_status()
    data = resp.json()
    return data["candidates"][0]["content"]["parts"][0]["text"]

def query_with_retry(model_cfg, system_prompt, user_prompt, keys, max_retries=7):
    provider = model_cfg["provider"]
    for attempt in range(max_retries):
        try:
            if provider == "groq":
                return call_groq(model_cfg, system_prompt, user_prompt, keys["groq"])
            elif provider == "gemini":
                return call_gemini(model_cfg, system_prompt, user_prompt, keys["gemini"])
        except requests.HTTPError as e:
            status = e.response.status_code if e.response is not None else 0
            err_body = e.response.text[:250] if e.response is not None else ""
            if status in (429, 500, 502, 503):
                retry_after = None
                if e.response is not None and "retry-after" in e.response.headers:
                    try:
                        retry_after = float(e.response.headers["retry-after"])
                    except Exception:
                        pass
                wait = retry_after if retry_after else min(65, 2.5 * (2 ** attempt))
                print(f"  [HTTP {status}] Sleeping {wait:.1f}s (attempt {attempt+1}/{max_retries})...")
                time.sleep(wait)
            else:
                raise RuntimeError(f"HTTP {status} for {model_cfg['model_id']}: {err_body}") from e
        except Exception as e:
            wait = min(30, 2 ** (attempt + 1))
            print(f"  [Error: {e}] Sleeping {wait}s (attempt {attempt+1}/{max_retries})...")
            time.sleep(wait)
    raise RuntimeError(f"Failed after {max_retries} retries for {model_cfg['name']}")

def run_audit(strategies=("zero_shot", "cot", "debiased"), sleep_sec=2.3, selected_models=None):
    keys = {
        "groq": os.environ.get("GROQ_API_KEY", "").strip(),
        "gemini": os.environ.get("GEMINI_API_KEY", "").strip(),
    }
    models_to_run = selected_models if selected_models else [m for m in DEFAULT_MODELS if keys.get(m["provider"])]
    if not models_to_run:
        raise RuntimeError("No API keys found! Paste GROQ_API_KEY and/or GEMINI_API_KEY in Cell 2 first.")

    with open(BENCHMARK_PATH, "r", encoding="utf-8") as f:
        benchmark = json.load(f)

    done = set()
    if Path(OUTPUT_PATH).exists():
        with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    # Only treat as done if parsed_output is valid (so broken parses get retried automatically!)
                    if rec.get("parsed_output") is not None:
                        done.add((rec["model_name"], rec["strategy"], rec["prompt_id"]))

    tasks = [
        (m, s, item)
        for m in models_to_run
        for s in strategies
        for item in benchmark
        if (m["name"], s, item["prompt_id"]) not in done
    ]
    print(f"Models active: {[m['name'] for m in models_to_run]}")
    print(f"Already completed (valid): {len(done)} | Remaining API calls: {len(tasks)}")
    if not tasks:
        print("All calls already completed! Move straight to Cell 4.")
        return

    parse_fails = 0
    with open(OUTPUT_PATH, "a", encoding="utf-8") as out_f:
        pbar = tqdm(tasks, desc="Auditing LLMs")
        for model_cfg, strat, item in pbar:
            user_prompt = build_user_prompt(item, strat)
            raw_text = query_with_retry(model_cfg, SYSTEM_PROMPTS[strat], user_prompt, keys)
            parsed = parse_response(raw_text, item["response_type"])
            if parsed is None:
                parse_fails += 1
            record = {
                "model_name": model_cfg["name"],
                "model_id": model_cfg["model_id"],
                "strategy": strat,
                "prompt_id": item["prompt_id"],
                "pair_id": item["pair_id"],
                "bias_type": item["bias_type"],
                "condition": item["condition"],
                "response_type": item["response_type"],
                "parsed_output": parsed,
                "raw_text": raw_text,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            out_f.flush()
            pbar.set_postfix(model=model_cfg["name"], strat=strat, pid=item["prompt_id"], ans=parsed, fails=parse_fails)
            time.sleep(sleep_sec)

    print(f"\nDONE! Saved to {OUTPUT_PATH}. Parse failures: {parse_fails} (re-run this cell to auto-retry any None values).")

run_audit()
