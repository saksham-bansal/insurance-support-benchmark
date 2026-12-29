"""Direct Google text-only calls. Rates USD per million tokens, 2026-12-15."""
import hashlib
import json
import os
import time
from datetime import date
from pathlib import Path
import httpx
from insurance_eval.openrouter_client import connect,reserve

RATES = {"gemini-3.1-flash-lite":(.25,.025,1.5),"gemini-2.5-flash-lite":(.1,.01,.4),"gemini-4-neon":(3,.15,15),"gemini-4-hydrogen":(1.5,.075,7.5),
         "gemini-3.8-flash":(.75,.075,3.75),"gemini-3.5-flash-lite":(.3,.03,2.5)}
DB = Path("runs/gemini.sqlite")
URL = "https://generativelanguage.googleapis.com/v1beta/models/"


def estimate(model, u):
    a,b,c = RATES[model]
    prompt = u["promptTokenCount"]
    cached = u.get("cachedContentTokenCount",0)
    thoughts = u.get("thoughtsTokenCount",0)
    output = max(u.get("candidatesTokenCount",0)+thoughts, u["totalTokenCount"]-prompt)
    if not 0 <= cached <= prompt or output < 0:
        raise ValueError("Invalid token counts")
    return ((prompt-cached)*a+cached*b+output*c)/1e6


def record_timeout(db,key):
    # Keep the reservation for a possible provider-side charge. Never score it.
    with db:
        db.execute("CREATE TABLE IF NOT EXISTS timeouts (key TEXT PRIMARY KEY)")
        db.execute("INSERT OR IGNORE INTO timeouts VALUES(?)",(key,))


def archive_timeout(db,key):
    """Allow a new attempt while keeping the prior cost reserve intact."""
    with db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS timeouts (key TEXT PRIMARY KEY)")
        old=db.execute("SELECT rowid FROM calls WHERE key=? AND response IS NULL AND key IN (SELECT key FROM timeouts)", (key,)).fetchone()
        if old:
            retained=f"timeout:{old[0]}:{key}"
            db.execute("UPDATE calls SET key=? WHERE key=?",(retained,key))
            db.execute("UPDATE timeouts SET key=? WHERE key=?",(retained,key))


def generate(model, system, data, live=False, limit=768):
    body = {"systemInstruction":{"parts":[{"text":system}]},
            "contents":[{"role":"user","parts":[{"text":json.dumps(data,ensure_ascii=False)}]}],
            "generationConfig":{"responseMimeType":"application/json","maxOutputTokens":limit,
                                "thinkingConfig":{"thinkingBudget":0} if "2.5-" in model else {"thinkingLevel":"MINIMAL" if "lite" in model else "LOW"}}}
    payload=json.dumps(body,sort_keys=True).encode()
    key=hashlib.sha256(model.encode()+payload).hexdigest()
    db=connect(DB)
    try:
        old=db.execute("SELECT response FROM calls WHERE key=?",(key,)).fetchone()
        if old and old[0]:
            return json.loads(old[0])
        if not live:
            raise RuntimeError("Gemini cache miss")
        if date.today()>date(2026,12,31):
            raise RuntimeError("Refresh Google prices before paid use")
        secret=os.getenv("GEMINI_API_KEY") or (Path.home()/"Desktop/gemini_key.txt").read_text().strip()
        a,_,c=RATES[model]
        ceiling=((len(payload)+512)*a+limit*c)/1e6
        if old and os.getenv("GEMINI_RETRY_TIMEOUTS")=="1":
            archive_timeout(db,key)
        cached=reserve(db,key,model,ceiling,cap=2.0)
        if cached is not None:
            return cached
        with httpx.Client(transport=httpx.HTTPTransport(local_address="0.0.0.0"),timeout=httpx.Timeout(100,connect=8)) as client:
            t=time.monotonic()
            try:
                r=client.post(URL+model+":generateContent",json=body,headers={"x-goog-api-key":secret})
                if r.status_code in (408,504):
                    record_timeout(db,key)
            except httpx.TimeoutException:
                record_timeout(db,key)
                raise
            latency=time.monotonic()-t
        if r.status_code in (400,401,403,404,429,503):
            with db:
                db.execute("DELETE FROM calls WHERE key=?",(key,))
            error=r.json()["error"]
            violations=[(v.get("quotaId"),v.get("quotaValue")) for detail in error.get("details",[]) for v in detail.get("violations",[])]
            raise RuntimeError(f"Google HTTP {r.status_code}: {violations} "+error["message"].replace(secret,"[redacted]")[:120])
        r.raise_for_status()
        d=r.json()
        u=d["usageMetadata"]
        result=(d.get("candidates") or [{}])[0]
        parts=result.get("content",{}).get("parts",[])
        cost=estimate(model,u)
        record=dict(model=d.get("modelVersion",model),usage=u,cost=cost,seconds=latency,
                    finish=result.get("finishReason","BLOCKED").lower(),
                    text="".join(p.get("text","") for p in parts if not p.get("thought")))
        with db:
            db.execute("UPDATE calls SET charge=?,response=? WHERE key=?",(cost,json.dumps(record),key))
        if cost>ceiling:
            raise RuntimeError("Unexpected token cost")
        return record
    finally:
        db.close()
