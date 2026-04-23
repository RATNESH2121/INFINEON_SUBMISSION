"""
Agentic Bug Hunter - Black Box Solution
Infineon Hackathon

Flow:
1. Connects to existing MCP server via HTTP/SSE fastmcp Client
2. Read samples.csv (ID, Explanation, Context, Code, Correct Code)
3. For each row, use MCP server to get relevant doc context
4. Ask HuggingFace LLM to detect the exact bug line and explain it
5. Write results to output.csv (ID, Bug Line, Explanation)
"""

# ---------------------------------------------------------------------------
# Auto-relaunch with Python 3.12 if running on an older Python (e.g. 3.9)
# This lets the user simply type  `python main.py`  regardless of PATH order.
# ---------------------------------------------------------------------------
import sys as _sys, subprocess as _sub, os as _os

_PY312 = r"C:\Users\asus\AppData\Local\Programs\Python\Python312\python.exe"

if _sys.version_info < (3, 10) and _os.path.exists(_PY312):
    print(f"[INFO] Detected Python {_sys.version_info.major}.{_sys.version_info.minor}. "
          f"Re-launching with Python 3.12 ...")
    raise SystemExit(_sub.call([_PY312] + _sys.argv))
# ---------------------------------------------------------------------------

import csv
import json
import re
import time
import sys
import asyncio
import socket
import subprocess
from pathlib import Path

from huggingface_hub import InferenceClient
from fastmcp import Client

from config import settings

# =============================================================
# CONFIGURATION
# =============================================================

HF_API_KEY     = settings.HF_API_KEY
HF_MODEL       = settings.HF_MODEL
MCP_SERVER_URL = settings.MCP_SERVER_URL
ROOT_DIR       = settings.ROOT_DIR
MCP_PORT       = settings.MCP_SERVER_PORT

# =============================================================
# SETUP: HUGGINGFACE CLIENT
# =============================================================

hf_client = InferenceClient(token=HF_API_KEY)


# =============================================================
# RETRIEVER: get relevant docs from MCP Server
# =============================================================

async def retrieve_docs(mcp_client, query: str, top_k: int = 3) -> str:
    """Calls search_documents via MCP Server to get vector similarity context."""
    try:
        res = await mcp_client.call_tool('search_documents', {'query': query})
        
        # FastMCP formats the response into a list of contents. The dicts are stringified as JSON.
        result_str = res.content[0].text
        docs = json.loads(result_str)
        
        chunks = []
        for i, doc in enumerate(docs[:top_k], 1):
            score = doc.get("score", 0.0)
            text  = doc.get("text", "")[:500]
            chunks.append(f"--- Doc {i} (score: {score:.3f}) ---\n{text}")
            
        return "\n\n".join(chunks) if chunks else "(no docs found)"
    except Exception as e:
        return f"(retrieval error: {e})"


# =============================================================
# HELPER: add line numbers to code
# =============================================================

def number_lines(code: str) -> str:
    lines = code.strip().splitlines()
    return "\n".join(f"{i+1}: {line}" for i, line in enumerate(lines))


# =============================================================
# HUGGINGFACE LLM CALL
# =============================================================

SYSTEM_PROMPT = (
    "You are an expert Infineon SmartRDI C++ API bug detector.\n"
    "You will receive:\n"
    "  1. A buggy code snippet with LINE NUMBERS starting from 1.\n"
    "  2. A description of the bug / what the code should do.\n"
    "  3. Relevant documentation from the SmartRDI manual.\n\n"
    "Your task:\n"
    "  - Find ALL EXACT line numbers where the bugs occur.\n"
    "  - Write a SHORT, precise explanation covering all identified bugs (1-3 sentences).\n\n"
    "Reply ONLY in this exact JSON format (no markdown, no extra text):\n"
    '{"bug_lines": [<integer>, <integer>, ...], "explanation": "<string>"}'
)


def call_llm(user_prompt: str, max_retries: int = 3) -> str:
    """
    Calls HuggingFace Inference API using chat completions.
    Auto-retries on rate-limit (429) errors.
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_prompt},
    ]
    for attempt in range(max_retries):
        try:
            response = hf_client.chat.completions.create(
                model=HF_MODEL,
                messages=messages,
                max_tokens=300,
                temperature=0.1,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            err = str(e)
            if "429" in err or "rate" in err.lower():
                wait = 30
                match = re.search(r"(\d+)\s*s", err)
                if match:
                    wait = int(match.group(1)) + 3
                print(f"  [RATE LIMIT] Attempt {attempt+1}/{max_retries}. Waiting {wait}s ...")
                time.sleep(wait)
            elif "503" in err or "loading" in err.lower():
                print(f"  [MODEL LOADING] Waiting 20s for model to warm up ...")
                time.sleep(20)
            else:
                print(f"  [LLM ERROR] {err[:200]}")
                return ""
    print(f"  [ERROR] All {max_retries} retries exhausted.")
    return ""


# =============================================================
# PARSE LLM JSON RESPONSE
# =============================================================

def parse_response(raw: str) -> tuple:
    """Parse JSON from LLM response; returns (bug_lines_str, explanation)."""
    try:
        clean = re.sub(r"```json|```", "", raw).strip()
        # Extract first JSON object in case model adds extra text
        match = re.search(r'\{.*?\}', clean, re.DOTALL)
        if match:
            clean = match.group(0)
        parsed = json.loads(clean)
        
        # Handle both list and single integer cases from the model
        bug_lines = parsed.get("bug_lines", parsed.get("bug_line", []))
        if isinstance(bug_lines, list):
            bug_lines_str = ", ".join(str(v) for v in bug_lines)
        else:
            bug_lines_str = str(bug_lines)
            
        return bug_lines_str if bug_lines_str else "0", str(parsed.get("explanation", ""))
    except Exception as e:
        print(f"  [PARSE ERROR] {e}")
        nums = re.findall(r'\b(\d+)\b', raw)
        return ", ".join(nums) if nums else "0", raw[:200] if raw else "Could not detect bug"


# =============================================================
# DETECT BUG FOR ONE ROW
# =============================================================

async def detect_bug(mcp_client, row_id: str, description: str, context: str, code: str) -> tuple:
    print(f"\n{'='*60}")
    print(f"  ID            : {row_id}")
    print(f"  Description   : {description[:80]}...")

    # Step 1 -- Get relevant docs from MCP Server (remote Vector DB)
    query    = f"{description}. {context}"
    doc_text = await retrieve_docs(mcp_client, query, top_k=3)

    # Step 2 -- Build prompt
    numbered = number_lines(code)
    user_prompt = (
        f"## Buggy Code (with line numbers):\n{numbered}\n\n"
        f"## Bug Description:\n{description}\n\n"
        f"## API Context:\n{context}\n\n"
        f"## SmartRDI Documentation:\n{doc_text}\n\n"
        "Find ALL exact bug line numbers and explain them. JSON only."
    )

    # Step 3 -- Call HF LLM (synchronous inside async)
    print(f"  Calling LLM   : {HF_MODEL} ...")
    raw = call_llm(user_prompt)
    print(f"  Response      : {raw[:200]}")

    # Step 4 -- Parse
    bug_lines_str, explanation = parse_response(raw)
    print(f"  >> Bug Lines  : {bug_lines_str}")
    print(f"  >> Explain    : {explanation[:80]}")
    return bug_lines_str, explanation


# =============================================================
# MAIN ORCHESTRATOR
# =============================================================

async def run_pipeline(input_csv: str, output_csv: str):
    print("=" * 60)
    print("  AGENTIC BUG HUNTER -- Infineon Hackathon")
    print("  Connecting to MCP Server over HTTP SSE...")
    print(f"  LLM    : HuggingFace | {HF_MODEL}")
    print(f"  Input  : {input_csv}")
    print(f"  Output : {output_csv}")
    print("=" * 60)

    # Read all samples
    rows = []
    try:
        with open(input_csv, newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                rows.append(row)
    except FileNotFoundError:
        print(f"\n[ERROR] Input file not found: {input_csv}")
        return
        
    print(f"\n[INFO] {len(rows)} samples loaded.\n")

    results = []
    try:
        async with Client(MCP_SERVER_URL) as mcp_client:
            print("[INFO] Successfully connected to MCP Server!")
            for idx, row in enumerate(rows, 1):
                row_id      = row.get("ID", str(idx))
                description = row.get("Explanation", "")
                context     = row.get("Context", "")
                code        = row.get("Code", "")
        
                print(f"\n[{idx}/{len(rows)}]", end="")
                bug_lines_str, explanation = await detect_bug(mcp_client, row_id, description, context, code)
                results.append({
                    "ID":          row_id,
                    "Bug Line":    bug_lines_str,
                    "Explanation": explanation
                })
        
                time.sleep(2)  # small gap between API calls
    except Exception as e:
        print(f"\n[ERROR] Could not connect to MCP server or operation failed: {e}")
        return

    # Write output.csv next to main.py (project root)
    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=["ID", "Bug Line", "Explanation"])
        writer.writeheader()
        writer.writerows(results)

    # Print final summary table
    print(f"\n{'='*60}")
    print(f"[DONE] {len(results)} results saved to: {output_csv}")
    print("=" * 60)
    print(f"\n{'ID':<6} {'Bug Lines':<15} Explanation")
    print("-" * 75)
    for r in results:
        print(f"{r['ID']:<6} {str(r['Bug Line']):<15} {str(r['Explanation'])[:55]}")

# =============================================================
# AUTO-START MCP SERVER IF NOT RUNNING
# =============================================================

def is_port_open(host: str, port: int) -> bool:
    """Check if a TCP port is open (MCP server is ready)."""
    try:
        with socket.create_connection((host, port), timeout=1):
            return True
    except OSError:
        return False


def start_mcp_server():
    """
    Auto-starts mcp_server.py as a background subprocess if
    port 8003 is not already listening. Waits until it is ready.
    """
    if is_port_open("localhost", MCP_PORT):
        print(f"[INFO] MCP Server already running on port {MCP_PORT}.")
        return None

    # mcp_server.py lives in the same folder as main.py (project root)
    mcp_script = ROOT_DIR / "mcp_server.py"

    if not mcp_script.exists():
        print("[WARNING] Could not find mcp_server.py. Please start it manually on port 8003.")
        return None

    print(f"[INFO] Starting MCP Server from: {mcp_script}")
    proc = subprocess.Popen(
        [sys.executable, str(mcp_script)],
        cwd=str(ROOT_DIR),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # Wait up to 120 seconds for server to be ready (embedding model takes ~60s to load)
    print("[INFO] Waiting for MCP Server to be ready (loading model, ~60s) ", end="", flush=True)
    for _ in range(120):
        time.sleep(1)
        print(".", end="", flush=True)
        if is_port_open("localhost", 8003):
            print(" Ready!")
            return proc

    print("\n[ERROR] MCP Server did not start in time. Check mcp_server.py.")
    return proc


def main():
    # STEP 0: Auto-start MCP server if needed
    server_proc = start_mcp_server()

    # Default paths from settings
    input_csv  = str(settings.SAMPLES_CSV)
    output_csv = str(settings.OUTPUT_CSV)

    # Allow overrides via command-line arguments
    if len(sys.argv) >= 2:
        input_csv = sys.argv[1]
    if len(sys.argv) >= 3:
        output_csv = sys.argv[2]

    try:
        asyncio.run(run_pipeline(input_csv, output_csv))
    finally:
        # Shut down the server we started (if we started it)
        if server_proc is not None:
            print("\n[INFO] Shutting down MCP Server...")
            server_proc.terminate()

if __name__ == "__main__":
    main()
