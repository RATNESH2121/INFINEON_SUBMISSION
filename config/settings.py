import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Project Root
ROOT_DIR = Path(__file__).parent.parent.resolve()

# HuggingFace Configuration
HF_API_KEY = os.getenv("HF_API_KEY", "")
HF_MODEL   = os.getenv("HF_MODEL", "Qwen/Qwen2.5-Coder-32B-Instruct")

# MCP Server Configuration
MCP_SERVER_PORT = 8003
MCP_SERVER_URL  = f"http://localhost:{MCP_SERVER_PORT}/sse"

# File Paths
SAMPLES_CSV     = ROOT_DIR / "samples.csv"
OUTPUT_CSV      = ROOT_DIR / "output.csv"
EMBEDDING_MODEL_DIR = ROOT_DIR / "embedding_model"
STORAGE_DIR     = ROOT_DIR / "storage"
