#!/usr/bin/env python3
"""Send a text prompt to the Nemotron model."""
import argparse
import json
import os
import platform
import ssl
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


def parse_args():
    default_url = os.environ.get("NEMOTRON_API") or _default_url()
    p = argparse.ArgumentParser(
        description="Send a text prompt to the Nemotron model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  python test1-text.py "What is a transformer model?"
  python test1-text.py "Write a haiku about GPUs." --max-tokens 100
  python test1-text.py "Explain RLHF." -v
  NEMOTRON_API=http://<your-server-ip>:5000 python test1-text.py "Hello"
        """.strip(),
    )
    p.add_argument("prompt", help="Text prompt to send to the model")
    p.add_argument(
        "--url",
        default=default_url,
        help=f"API base URL (env: NEMOTRON_API, default: {default_url})",
    )
    p.add_argument("--max-tokens", type=int, default=512, metavar="N",
                   help="Max tokens to generate (default: 512)")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="Show platform, API URL, and token counts")
    return p.parse_args()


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

    result = chat(args.url, {
        "model": "nemo3-nano-omni",
        "messages": [{"role": "user", "content": args.prompt}],
        "max_tokens": args.max_tokens,
    })
    print_response(result, args.verbose)


if __name__ == "__main__":
    main()
