"""
Agentic Bug Hunter - Black Box Solution
Infineon Hackathon

Flow:
1. Read samples.csv (ID, Explanation, Context, Code, Correct Code)
2. For each row, use LlamaIndex retriever directly to get relevant doc context
3. Ask HuggingFace LLM to detect the exact bug line and explain it
4. Write results to output.csv (ID, Bug Line, Explanation)
"""

import csv
import json
import re
import time
from pathlib import Path

from huggingface_hub import InferenceClient

# LlamaIndex (same setup as mcp_server.py)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import StorageContext, load_index_from_storage, Settings
from llama_index.core.retrievers import VectorIndexRetriever

from config import settings

# =============================================================
# CONFIGURATION
# =============================================================

HF_API_KEY    = settings.HF_API_KEY
HF_MODEL      = settings.HF_MODEL
INPUT_CSV     = str(settings.SAMPLES_CSV)
OUTPUT_CSV    = str(settings.ROOT_DIR / "output_final.csv")
EMBEDDING_DIR = str(settings.EMBEDDING_MODEL_DIR)
STORAGE_DIR   = str(settings.STORAGE_DIR)

# =============================================================
# SETUP: EMBEDDING MODEL + VECTOR RETRIEVER  (mirrors mcp_server.py)
# =============================================================

print("Loading embedding model ...")
embed_model = HuggingFaceEmbedding(model_name=str(EMBEDDING_DIR))
Settings.embed_model = embed_model

print("Loading vector index from storage ...")
storage_context = StorageContext.from_defaults(persist_dir=str(STORAGE_DIR))
index           = load_index_from_storage(storage_context=storage_context)
retriever       = VectorIndexRetriever(index=index, similarity_top_k=5)
print("Retriever ready.\n")

# =============================================================
# SETUP: HUGGINGFACE CLIENT
# =============================================================

hf_client = InferenceClient(token=HF_API_KEY)

# =============================================================
# RETRIEVER: get relevant docs from local vector index
# =============================================================

def retrieve_docs(query: str, top_k: int = 3) -> str:
    """Returns top-k relevant doc snippets from the local vector index."""
    try:
        nodes = retriever.retrieve(query)
        chunks = []
        for i, node in enumerate(nodes[:top_k], 1):
            score = node.score if node.score is not None else 0.0
            text  = node.get_text()[:500]
            chunks.append(f"--- Doc {i} (relevance: {score:.3f}) ---\n{text}")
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

def detect_bug(row_id: str, description: str, context: str, code: str) -> tuple:
    print(f"\n{'='*60}")
    print(f"  ID            : {row_id}")
    print(f"  Description   : {description[:80]}...")

    # Step 1 -- Get relevant docs from local vector index
    query    = f"{description}. {context}"
    doc_text = retrieve_docs(query, top_k=3)

    # Step 2 -- Build prompt
    numbered = number_lines(code)
    user_prompt = (
        f"## Buggy Code (with line numbers):\n{numbered}\n\n"
        f"## Bug Description:\n{description}\n\n"
        f"## API Context:\n{context}\n\n"
        f"## SmartRDI Documentation:\n{doc_text}\n\n"
        "Find ALL exact bug line numbers and explain them. JSON only."
    )

    # Step 3 -- Call HF LLM
    print(f"  Calling LLM   : {HF_MODEL} ...")
    raw = call_llm(user_prompt)
    print(f"  Response      : {raw[:200]}")

    # Step 4 -- Parse
    bug_lines_str, explanation = parse_response(raw)
    print(f"  >> Bug Lines  : {bug_lines_str}")
    print(f"  >> Explain    : {explanation[:80]}")
    return bug_lines_str, explanation


# =============================================================
# MAIN
# =============================================================

def main():
    print("=" * 60)
    print("  AGENTIC BUG HUNTER -- Infineon Hackathon")
    print(f"  LLM    : HuggingFace | {HF_MODEL}")
    print(f"  Input  : {INPUT_CSV}")
    print(f"  Output : {OUTPUT_CSV}")
    print("=" * 60)

    # Read all samples
    rows = []
    with open(INPUT_CSV, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            rows.append(row)
    print(f"\n[INFO] {len(rows)} samples loaded.\n")

    results = []
    for idx, row in enumerate(rows, 1):
        row_id      = row.get("ID", str(idx))
        description = row.get("Explanation", "")
        context     = row.get("Context", "")
        code        = row.get("Code", "")

        print(f"\n[{idx}/{len(rows)}]", end="")
        bug_lines_str, explanation = detect_bug(row_id, description, context, code)
        results.append({
            "ID":          row_id,
            "Bug Line":    bug_lines_str,
            "Explanation": explanation
        })

        time.sleep(2)  # small gap between API calls

    # Write output.csv
    with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=["ID", "Bug Line", "Explanation"])
        writer.writeheader()
        writer.writerows(results)

    # Print final summary table
    print(f"\n{'='*60}")
    print(f"[DONE] {len(results)} results saved to: {OUTPUT_CSV}")
    print("=" * 60)
    print(f"\n{'ID':<6} {'Bug Lines':<15} Explanation")
    print("-" * 75)
    for r in results:
        print(f"{r['ID']:<6} {str(r['Bug Line']):<15} {str(r['Explanation'])[:55]}")

if __name__ == "__main__":
    main()




