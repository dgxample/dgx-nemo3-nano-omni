#!/usr/bin/env python3
"""Send a text prompt + image to the Nemotron model."""
import argparse
import base64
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

MIME_TYPES = {
    "jpg": "image/jpeg", "jpeg": "image/jpeg",
    "png": "image/png", "gif": "image/gif", "webp": "image/webp",
    "bmp": "image/bmp", "tiff": "image/tiff", "tif": "image/tiff",
}


def parse_args():
    default_url = os.environ.get("NEMOTRON_API") or _default_url()
    p = argparse.ArgumentParser(
        description="Send a text prompt + image to the Nemotron model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  python test2-image.py "Describe this image." photo.jpg
  python test2-image.py "What is in this picture?" screenshot.png --max-tokens 300
  python test2-image.py "What is this?" https://example.com/photo.jpg
  python test2-image.py "Describe this image." photo.jpg -v
  NEMOTRON_API=http://<your-server-ip>:5000 python test2-image.py "Describe." photo.jpg
        """.strip(),
    )
    p.add_argument("prompt", help="Text prompt to send alongside the image")
    p.add_argument("image", help="Image file path (.jpg .png .webp etc.) or https:// URL")
    p.add_argument(
        "--url",
        default=default_url,
        help=f"API base URL (env: NEMOTRON_API, default: {default_url})",
    )
    p.add_argument("--max-tokens", type=int, default=512, metavar="N",
                   help="Max tokens to generate (default: 512)")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="Show platform, API URL, encoding size, and token counts")
    return p.parse_args()


def encode_file(path):
    ext = path.rsplit(".", 1)[-1].lower()
    mime = MIME_TYPES.get(ext)
    if not mime:
        sys.exit(f"Unsupported image format '.{ext}'. Supported: {', '.join(MIME_TYPES)}")
    if not os.path.isfile(path):
        sys.exit(f"File not found: {path}")
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    return f"data:{mime};base64,{b64}"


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

    if args.image.startswith("http://") or args.image.startswith("https://"):
        image_url = args.image
        if args.verbose:
            print(f"image: {image_url}")
    else:
        if args.verbose:
            print(f"encoding: {args.image}")
        image_url = encode_file(args.image)
        if args.verbose:
            size_kb = len(image_url) * 3 // 4 // 1024
            print(f"encoded size: ~{size_kb} KB")

    result = chat(args.url, {
        "model": "nemo3-nano-omni",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_url}},
                {"type": "text", "text": args.prompt},
            ],
        }],
        "max_tokens": args.max_tokens,
    })
    print_response(result, args.verbose)


if __name__ == "__main__":
    main()
