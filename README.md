# 🚀 Agentic Bug Hunter - Black Box Solution

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![LlamaIndex](https://img.shields.io/badge/Framework-LlamaIndex-orange.svg)](https://www.llamaindex.ai/)
[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97-HuggingFace-yellow.svg)](https://huggingface.co/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

An advanced AI-powered bug detection system developed for the **Infineon Hackathon**. This solution leverages an Agentic workflow to identify, locate, and explain bugs in Infineon SmartRDI C++ code using a combination of Model Context Protocol (MCP) and Large Language Models.

---

## 🌟 Overview

The **Agentic Bug Hunter** operates on a sophisticated pipeline that integrates documentation retrieval with deep code analysis:

1.  **Contextual Retrieval**: Connects to a dedicated MCP server to perform vector similarity searches across the SmartRDI manual.
2.  **Intelligent Analysis**: Utilizes HuggingFace's state-of-the-art LLMs (e.g., Qwen2.5-Coder) to analyze buggy code snippets against retrieved documentation.
3.  **Automated Reporting**: Generates a structured CSV report containing exact bug line numbers and precise explanations.

---

## 🛠️ Project Structure

```text
.
├── agent.py            # Core Agent logic and tools
├── main.py             # Main entry point and orchestration
├── mcp_server.py       # FastMCP server for documentation retrieval
├── config/             # Configuration management
├── requirements.txt    # Python dependencies
├── samples.csv         # Input data (buggy snippets)
└── output.csv          # Generated bug reports
```

---

## ⚙️ Setup Instructions

### 1. Prerequisites
- Python 3.12+ (The script will attempt to auto-relaunch with Python 3.12 if available on Windows).
- A HuggingFace API Token.

### 2. Installation
Clone the repository and install the required dependencies:

```bash
pip install -r requirements.txt
```

### 3. Configuration
1.  Copy `.env.example` to `.env`:
    ```bash
    cp .env.example .env
    ```
2.  Edit `.env` and add your `HF_API_KEY`.

---

## 🚀 Usage

Simply run the main script. It will automatically start the MCP server in the background (loading the embedding model may take ~60 seconds).

```bash
python main.py
```

### Custom Input/Output
You can specify custom files as command-line arguments:
```bash
python main.py custom_samples.csv custom_output.csv
```

---

## 🧠 How It Works

- **MCP Server**: The `mcp_server.py` hosts a vector database (using LlamaIndex) of Infineon SmartRDI documentation. It exposes a `search_documents` tool.
- **Agentic Flow**: 
    - The agent reads a bug description from `samples.csv`.
    - It queries the MCP server for relevant technical documentation.
    - It constructs a high-fidelity prompt for the LLM, including code, description, and documentation context.
    - The LLM identifies the bug and returns a JSON response.
- **Auto-Recovery**: The system includes built-in retries for rate-limiting and model loading issues from the HuggingFace Inference API.

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

Developed with ❤️ for the Infineon Hackathon.
