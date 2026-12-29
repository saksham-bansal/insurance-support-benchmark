"""Opt-in pilot. Reserve a conservative per-request ceiling before sending."""
import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path

import httpx

BASE = "https://openrouter.ai/api/v1"
# Per million tokens. Reject routes above these prices.
RATES = {"liquid/lfm-3-1.7b": (.08,.20), "mistralai/ministral-3b-2512": (.10,.10),
         "google/gemma-3-4b-it": (.05,.10), "meta-llama/llama-3.2-3b-instruct": (.05,.33),
         "openai/gpt-5.4": (2.5, 15), "openai/gpt-5.4-nano": (.2, 1.25),
         "qwen/qwen4-35b-a3b": (.05, .25)}
DB = Path("runs/pilot.sqlite")
CAP = 3.0


def connect(path=DB):
    path.parent.mkdir(exist_ok=True, parents=True)
    con = sqlite3.connect(path, timeout=30)
    con.execute("CREATE TABLE IF NOT EXISTS calls (key TEXT PRIMARY KEY, model TEXT, charge REAL, response TEXT)")
    return con


def reserve(con, key, model, ceiling, *, cap=None):
    with con:
        con.execute("BEGIN IMMEDIATE")
        old = con.execute("SELECT response FROM calls WHERE key=?", (key,)).fetchone()
        if old:
            if old[0] is None:
                raise RuntimeError("Unconfirmed request. Check billing before retrying.")
            return json.loads(old[0])
        used = con.execute("SELECT coalesce(sum(charge),0) FROM calls").fetchone()[0]
        if used + ceiling > (CAP if cap is None else cap) - .05:
            raise RuntimeError("Pilot budget exhausted including reservations.")
        con.execute("INSERT INTO calls VALUES(?,?,?,NULL)", (key, model, ceiling))


def request(model, instruction, content, live=False, limit=320, *, cap=None):
    a, b = RATES[model]
    body = dict(model=model, max_tokens=limit, response_format={"type":"json_object"},
                reasoning={"effort":"none"} if model.startswith("openai/") else {"enabled":False},
                provider={"max_price":{"prompt":a,"completion":b,"request":0}},
                messages=[{"role":"system","content":instruction},
                          {"role":"user","content":json.dumps(content, ensure_ascii=False)}])
    if model == "liquid/lfm-3-1.7b":  # Provider requires reasoning.
        body.pop("reasoning")
    encoded = json.dumps(body, sort_keys=True).encode()
    key = hashlib.sha256(encoded).hexdigest()
    con = connect()
    try:
        if not live:
            hit = con.execute("SELECT response FROM calls WHERE key=?", (key,)).fetchone()
            if not hit or not hit[0]:
                raise RuntimeError("Missing cached response. Use --live to enable billing.")
            return json.loads(hit[0])
        token = os.getenv("OPENROUTER_API_KEY") or (Path.home()/"Desktop/openrouter_key.txt").read_text().strip()
        ceiling = ((len(encoded)+256)*a*1.3 + limit*b)/1e6
        cached = reserve(con, key, model, ceiling, cap=cap)
        if cached is not None:
            return cached
        start = time.monotonic()
        transport = httpx.HTTPTransport(local_address="0.0.0.0") if os.getenv("PILOT_IPV4") == "1" else None
        with httpx.Client(transport=transport, timeout=httpx.Timeout(90, connect=5)) as client:
            r = client.post(BASE+"/chat/completions", json=body,
                            headers={"Authorization":"Bearer "+token})
        if r.status_code in (400,401,402,403,404,429):
            with con:
                con.execute("DELETE FROM calls WHERE key=?", (key,))
            raise RuntimeError(f"Request rejected: HTTP {r.status_code} {r.json()['error']['message'][:150]}")
        r.raise_for_status()
        d = r.json()
        u, c = d["usage"], d["choices"][0]
        cost = float(u["cost"])
        record = dict(key=key, model=d["model"], provider=d.get("provider"), timestamp=d["created"],
                      finish=c["finish_reason"], seconds=time.monotonic()-start,
                      cost=cost, input_tokens=u["prompt_tokens"], output_tokens=u["completion_tokens"],
                      text=c["message"]["content"])
        # A zero platform fee can still mean direct provider billing (BYOK).
        budget_debit = cost or (a*u["prompt_tokens"]+b*u["completion_tokens"])/1e6
        with con:
            con.execute("UPDATE calls SET charge=?, response=? WHERE key=?", (budget_debit,json.dumps(record),key))
        if not 0 <= cost <= ceiling:
            raise RuntimeError("Unexpected billing. Stop and inspect.")
        return record
    finally:
        con.close()
