#!/usr/bin/env python3
"""Send a text prompt + document to the Nemotron model.

Plain text files are read directly. PDFs require 'pdftotext' (poppler):
  macOS:  brew install poppler
  Linux:  apt install poppler-utils  /  dnf install poppler-utils
"""
import argparse
import json
import os
import platform
import ssl
import subprocess
import sys
import urllib.error
import urllib.request


def _default_url():
    env = {}
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env")
    try:
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, _, v = line.partition("=")
                    env[k.strip()] = v.strip()
    except OSError:
        pass
    port = env.get("HOST_PORT") or "5000"
    proto = "https" if env.get("USE_HTTPS", "").lower() == "true" else "http"
    return f"{proto}://localhost:{port}"
MAX_CHARS = 60_000  # stay well inside the 131072-token context window

TEXT_EXTENSIONS = {
    ".txt", ".md", ".rst", ".csv", ".json", ".jsonl",
    ".py", ".js", ".ts", ".html", ".xml", ".yaml", ".yml",
    ".sh", ".log", ".toml", ".ini", ".cfg",
}


def parse_args():
    default_url = os.environ.get("NEMOTRON_API") or _default_url()
    p = argparse.ArgumentParser(
        description="Send a text prompt + document to the Nemotron model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  python test3-document.py "Summarize this." report.txt
  python test3-document.py "List action items." notes.md --max-tokens 1024
  python test3-document.py "Extract key facts." paper.pdf
  python test3-document.py "Summarize this." report.txt -v
  NEMOTRON_API=http://<your-server-ip>:5000 python test3-document.py "Summarize." doc.txt

pdf support requires pdftotext (poppler):
  macOS:  brew install poppler
  linux:  apt install poppler-utils
        """.strip(),
    )
    p.add_argument("prompt", help="Instruction to apply to the document")
    p.add_argument("file", help="Document file path (.txt .md .pdf etc.)")
    p.add_argument(
        "--url",
        default=default_url,
        help=f"API base URL (env: NEMOTRON_API, default: {default_url})",
    )
    p.add_argument("--max-tokens", type=int, default=1024, metavar="N",
                   help="Max tokens to generate (default: 1024)")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="Show platform, API URL, character counts, and token counts")
    return p.parse_args()


def read_document(path):
    if not os.path.isfile(path):
        sys.exit(f"File not found: {path}")

    _, ext = os.path.splitext(path.lower())

    if ext == ".pdf":
        try:
            result = subprocess.run(
                ["pdftotext", "-layout", path, "-"],
                capture_output=True, text=True, check=True,
            )
            return result.stdout
        except FileNotFoundError:
            sys.exit(
                "pdftotext not found. Install poppler to read PDFs:\n"
                "  macOS:  brew install poppler\n"
                "  Linux:  apt install poppler-utils"
            )
        except subprocess.CalledProcessError as e:
            sys.exit(f"pdftotext failed: {e.stderr}")

    if ext in TEXT_EXTENSIONS or ext == "":
        with open(path, "r", errors="replace") as f:
            return f.read()

    # Unknown extension — try reading as text anyway
    try:
        with open(path, "r", errors="replace") as f:
            return f.read()
    except Exception as e:
        sys.exit(f"Cannot read file as text: {e}")


def chat(url, payload):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    ctx = None
    if url.startswith("https://"):
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    try:
        with urllib.request.urlopen(req, context=ctx) as resp:
            return json.loads(resp.read())
    except urllib.error.HTTPError as e:
        sys.exit(f"HTTP {e.code}: {e.read().decode()}")
    except urllib.error.URLError as e:
        sys.exit(f"Connection error — is the server running at {url}?\n{e.reason}")


def print_response(result, verbose):
    choice = result["choices"][0]
    msg = choice["message"]
    finish_reason = choice.get("finish_reason")
    if verbose:
        if msg.get("reasoning_content"):
            print("=== Reasoning ===")
            print(msg["reasoning_content"])
            print()
        print("=== Response ===")
    print(msg["content"])
    if verbose:
        u = result.get("usage", {})
        print(f"\ntokens — prompt: {u.get('prompt_tokens','?')}  "
              f"completion: {u.get('completion_tokens','?')}")
    if finish_reason != "stop":
        u = result.get("usage", {})
        print(
            f"finish_reason={finish_reason}  "
            f"prompt={u.get('prompt_tokens','?')}tok  "
            f"completion={u.get('completion_tokens','?')}tok",
            file=sys.stderr,
        )


def main():
    args = parse_args()
    if args.verbose:
        print(f"platform: {platform.system()} | api: {args.url}")
        print(f"reading: {args.file}")

    text = read_document(args.file)
    char_count = len(text)

    if char_count > MAX_CHARS:
        if args.verbose:
            print(f"document: {char_count:,} chars — truncating to {MAX_CHARS:,}")
        text = text[:MAX_CHARS] + "\n\n[... document truncated ...]"
    elif args.verbose:
        print(f"document: {char_count:,} chars")

    user_content = (
        f"Here is the document ({os.path.basename(args.file)}):\n\n"
        f"<document>\n{text}\n</document>\n\n"
        f"{args.prompt}"
    )

    result = chat(args.url, {
        "model": "nemo3-nano-omni",
        "messages": [{"role": "user", "content": user_content}],
        "max_tokens": args.max_tokens,
    })
    print_response(result, args.verbose)


if __name__ == "__main__":
    main()
