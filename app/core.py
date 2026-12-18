"""LocalMind Node core: hardware detection -> model recommendation -> config.

Stdlib only. No data leaves the machine; detection is read-only.
"""
from __future__ import annotations
import os, platform, shutil, subprocess, json, re, datetime, hashlib

# Model catalog: params_b, layers, kv_heads, head_dim for KV-cache estimate,
# q4 size GB (approx GGUF Q4_K_M), ollama tag, use case.
CATALOG = [
    {"id":"qwen2.5-1.5b","name":"Qwen2.5 1.5B Instruct","params_b":1.5,"layers":28,"kv_heads":2,"head_dim":128,"q4_gb":1.0,"q8_gb":1.9,"ollama":"qwen2.5:1.5b","quality":52,"speed":95,"langs":"EN/ZH/ES/FR/DE/AR","note":"Fastest private assistant for low-RAM nodes"},
    {"id":"llama3.2-3b","name":"Llama 3.2 3B Instruct","params_b":3.0,"layers":28,"kv_heads":8,"head_dim":128,"q4_gb":2.0,"q8_gb":3.4,"ollama":"llama3.2:3b","quality":60,"speed":88,"langs":"EN/ES/FR/DE/PT","note":"Balanced multilingual chat on 8GB RAM"},
    {"id":"qwen2.5-7b","name":"Qwen2.5 7B Instruct","params_b":7.0,"layers":28,"kv_heads":4,"head_dim":128,"q4_gb":4.7,"q8_gb":8.1,"ollama":"qwen2.5:7b","quality":74,"speed":72,"langs":"EN/ZH/ES/FR/DE/AR","note":"Best all-round: docs, summary, translation"},
    {"id":"llama3.1-8b","name":"Llama 3.1 8B Instruct","params_b":8.0,"layers":32,"kv_heads":8,"head_dim":128,"q4_gb":4.9,"q8_gb":8.5,"ollama":"llama3.1:8b","quality":76,"speed":68,"langs":"EN/ES/FR/DE/PT","note":"Strong reasoning, 128K context capable"},
    {"id":"qwen2.5-14b","name":"Qwen2.5 14B Instruct","params_b":14.0,"layers":48,"kv_heads":8,"head_dim":128,"q4_gb":9.0,"q8_gb":15.7,"ollama":"qwen2.5:14b","quality":84,"speed":52,"langs":"EN/ZH/ES/FR/DE/AR","note":"Near-GPT-4-class coding & analysis on 16GB VRAM"},
    {"id":"qwen2.5-32b","name":"Qwen2.5 32B Instruct","params_b":32.0,"layers":64,"kv_heads":8,"head_dim":128,"q4_gb":20.0,"q8_gb":34.8,"ollama":"qwen2.5:32b","quality":90,"speed":36,"langs":"EN/ZH/ES/FR/DE/AR","note":"Max quality for 24GB+ GPU / 64GB RAM nodes"},
    {"id":"llama3.3-70b","name":"Llama 3.3 70B Instruct","params_b":70.0,"layers":80,"kv_heads":8,"head_dim":128,"q4_gb":43.0,"q8_gb":74.9,"ollama":"llama3.3:70b","quality":94,"speed":22,"langs":"EN/ES/FR/DE/PT","note":"Flagship quality, workstation-class nodes only"},
]

def kv_cache_gb(model, ctx):
    # 2 (K+V) * layers * kv_heads * head_dim * ctx * 2 bytes (fp16)
    return 2 * model["layers"] * model["kv_heads"] * model["head_dim"] * ctx * 2 / 1e9

def _run(cmd, timeout=4):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception:
        return ""

def detect_hardware():
    hw = {"os": platform.system(), "os_release": platform.release(),
          "arch": platform.machine(), "cpu": platform.processor() or "unknown",
          "cpu_cores": os.cpu_count() or 0, "ram_gb": None, "gpu": None,
          "vram_gb": None, "disk_free_gb": None, "apple_silicon": False}
    # RAM
    try:
        if hw["os"] == "Linux":
            for line in open("/proc/meminfo"):
                if line.startswith("MemTotal:"):
                    hw["ram_gb"] = round(int(line.split()[1]) / 1024 / 1024, 1); break
        elif hw["os"] == "Darwin":
            out = _run(["sysctl", "-n", "hw.memsize"])
            if out.isdigit(): hw["ram_gb"] = round(int(out)/1e9, 1)
            hw["apple_silicon"] = hw["arch"] == "arm64"
            brand = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
            if brand: hw["cpu"] = brand
        elif hw["os"] == "Windows":
            out = _run(["powershell","-NoProfile","-Command",
                        "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"])
            if out.isdigit(): hw["ram_gb"] = round(int(out)/1e9, 1)
    except Exception:
        pass
    # GPU: NVIDIA first
    if shutil.which("nvidia-smi"):
        out = _run(["nvidia-smi","--query-gpu=name,memory.total","--format=csv,noheader,nounits"])
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            if len(parts) == 2:
                hw["gpu"] = parts[0]
                try: hw["vram_gb"] = round(float(parts[1])/1024, 1)
                except ValueError: pass
    if not hw["gpu"] and hw["os"] == "Darwin":
        out = _run(["system_profiler","SPDisplaysDataType"])
        m = re.search(r"Chipset Model:\s*(.+)", out)
        if m: hw["gpu"] = m.group(1).strip()
        if hw["apple_silicon"] and hw["ram_gb"]:
            hw["vram_gb"] = round(hw["ram_gb"] * 0.75, 1)  # unified memory budget
    if not hw["gpu"] and hw["os"] == "Windows":
        out = _run(["powershell","-NoProfile","-Command",
                    "(Get-CimInstance Win32_VideoController | Select-Object -First 1).Name"])
        if out: hw["gpu"] = out
    try:
        hw["disk_free_gb"] = round(shutil.disk_usage(os.path.expanduser("~")).free/1e9, 1)
    except Exception:
        pass
    return hw

def recommend(hw, ctx=8192):
    """Return 3 tiers. Budget = 80% of VRAM if GPU, else 60% of RAM (CPU offload)."""
    vram = hw.get("vram_gb") or 0
    ram = hw.get("ram_gb") or 8
    gpu_budget = vram * 0.8 if vram else 0
    ram_budget = ram * 0.6
    fits = []
    for m in CATALOG:
        kv = kv_cache_gb(m, ctx)
        need_q4 = m["q4_gb"] + kv + 0.5  # runtime overhead
        need_q8 = m["q8_gb"] + kv + 0.5
        mode = None
        if gpu_budget and need_q4 <= gpu_budget:
            mode = "GPU (full offload)"
            quant = "Q8_0" if need_q8 <= gpu_budget else "Q4_K_M"
            need = need_q8 if quant == "Q8_0" else need_q4
        elif need_q4 <= ram_budget:
            mode = "CPU / partial offload"; quant = "Q4_K_M"; need = need_q4
        if mode:
            fits.append({**m, "kv_gb": round(kv,2), "need_gb": round(need,2),
                         "quant": quant, "mode": mode, "ctx": ctx,
                         "headroom_gb": round((gpu_budget or ram_budget) - need, 2)})
    if not fits:  # smallest model always offered with warning
        m = CATALOG[0]; kv = kv_cache_gb(m, 4096)
        fits = [{**m, "kv_gb": round(kv,2), "need_gb": round(m["q4_gb"]+kv+0.5,2),
                 "quant":"Q4_K_M","mode":"CPU (tight — close other apps)","ctx":4096,"headroom_gb":0}]
    fits.sort(key=lambda x: x["quality"])
    smooth = fits[0]
    maxq = fits[-1]
    balanced = fits[len(fits)//2] if len(fits) > 2 else maxq
    # Balanced should not equal smooth when alternatives exist
    if balanced["id"] == smooth["id"] and len(fits) > 1: balanced = fits[1]
    # AI Readiness Score 0-100: shareable, drives community comparison (organic)
    b=balanced
    score=int(min(100, max(5, b["quality"]*0.55 + b["speed"]*0.20
              + (15 if "GPU" in b["mode"] else 5)
              + min(10, max(0,b["headroom_gb"])*1.5))))
    grade=("S" if score>=85 else "A" if score>=70 else "B" if score>=55 else "C" if score>=40 else "D")
    return {"readiness":{"score":score,"grade":grade,
             "share_text":share_variants(score,grade,b["name"])[0],"share_variants":share_variants(score,grade,b["name"])},
            "budget_gb": round(gpu_budget or ram_budget,1),
            "budget_basis": "80% VRAM" if gpu_budget else "60% RAM (no GPU detected)",
            "tiers": {"smooth": smooth, "balanced": balanced, "max_quality": maxq},
            "all_fits": fits}

def generate_config(model, ctx=8192):
    tag = model["ollama"]
    return {
        "ollama_pull": f"ollama pull {tag}",
        "ollama_run": f"ollama run {tag}",
        "modelfile": f"FROM {tag}\nPARAMETER num_ctx {ctx}\nPARAMETER temperature 0.7\nSYSTEM \"You are LocalMind, a private on-device assistant. Answer concisely. Never claim to access the internet.\"",
        "llama_cpp": f"llama-server -hf bartowski/{model['name'].replace(' ','-')}-GGUF:{model['quant']} -c {ctx} --port 8080",
        "api_endpoint": "http://localhost:11434/api/chat",
        "env": {"LOCALMIND_MODEL": tag, "LOCALMIND_CTX": str(ctx),
                "OLLAMA_HOST": "127.0.0.1:11434"},
    }

if __name__ == "__main__":
    hw = detect_hardware(); rec = recommend(hw)
    print(json.dumps({"hardware": hw, "recommendation": rec,
                      "config_balanced": generate_config(rec["tiers"]["balanced"])},
                     indent=2))


# --- v0.4 engagement: daily reason to return (organizer buys retention) ---
DAILY_TASKS=[
 {"id":"translate","title":"Translate one message","prompt":"Translate to Spanish: ","why":"Pioneers are global; translation is a daily need."},
 {"id":"summarize","title":"Summarize one document","prompt":"Summarize in 3 bullets: ","why":"Turn long posts/contracts into decisions."},
 {"id":"reply","title":"Draft one reply","prompt":"Draft a polite reply: ","why":"A useful reply in 30 seconds, privately."},
 {"id":"explain","title":"Explain one thing simply","prompt":"Explain simply: ","why":"Learn anything without cloud tracking."},
 {"id":"doc-qa","title":"Ask your documents","prompt":"What does the document say about ","why":"Your files answer you, with citations."},
 {"id":"plan","title":"Plan tomorrow in 5 lines","prompt":"Make a 5-line plan for: ","why":"A private daily planner on your node."},
 {"id":"score","title":"Share your AI Readiness score","prompt":"","why":"Compare nodes, invite another Pioneer to check theirs."},
]
def daily_task(day=None):
    day=day or datetime.date.today()
    idx=int(hashlib.sha256(day.isoformat().encode()).hexdigest(),16)%len(DAILY_TASKS)
    return {"date":day.isoformat(),**DAILY_TASKS[idx]}
def streak_from_dates(dates, today=None):
    """dates: iterable of ISO date strings (local activity only)."""
    today=today or datetime.date.today()
    s=set(dates); cur=today if today.isoformat() in s else today-datetime.timedelta(days=1)
    n=0
    while cur.isoformat() in s:
        n+=1; cur-=datetime.timedelta(days=1)
    badge=("Node AI Regular" if n>=7 else "Getting Warm" if n>=3 else "First Spark" if n>=1 else "Not started")
    return {"streak_days":n,"badge":badge,"active_days":len(s)}
def share_variants(score,grade,model_name):
    return [
     f"My Pi Node AI Readiness: {score}/100 (Grade {grade}) — it can run {model_name} privately, fully offline. Checked with LocalMind Node. What's your node's score?",
     f"Node check: {score}/100. Idle Pi Node hardware -> private AI, no cloud, no uploads. Beat my score? #PiNetwork #PiNext",
     f"Mi nodo Pi: {score}/100 para IA privada sin conexion ({model_name}). Tus documentos nunca salen de casa. Cual es tu puntaje? #PiNetwork #PiNext",
    ]
