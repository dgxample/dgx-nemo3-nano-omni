#!/usr/bin/env python3
"""Send a text prompt + video to the Nemotron model.

The server is configured with:
  --media-io-kwargs '{"video":{"num_frames":512,"fps":1}}'
  --video-pruning-rate 0.5

Large video files will be base64-encoded in memory — prefer a URL for big files.
"""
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
    "mp4": "video/mp4",
    "webm": "video/webm",
    "mov": "video/quicktime",
    "avi": "video/x-msvideo",
    "mkv": "video/x-matroska",
    "m4v": "video/mp4",
}

WARN_SIZE_MB = 100


def parse_args():
    default_url = os.environ.get("NEMOTRON_API") or _default_url()
    p = argparse.ArgumentParser(
        description="Send a text prompt + video to the Nemotron model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  python test5-video.py "Describe what happens." clip.mp4
  python test5-video.py "What sport is this?" game.mov --max-tokens 512
  python test5-video.py "Summarize this video." https://example.com/clip.mp4
  python test5-video.py "Describe what happens." clip.mp4 -v
  NEMOTRON_API=http://<your-server-ip>:5000 python test5-video.py "Describe." clip.mp4

note:
  Local files are base64-encoded and sent in the request body.
  For files over ~100 MB, hosting the video and passing a URL is faster.
        """.strip(),
    )
    p.add_argument("prompt", help="Instruction about the video")
    p.add_argument("video", help="Video file path (.mp4 .mov .webm etc.) or https:// URL")
    p.add_argument(
        "--url",
        default=default_url,
        help=f"API base URL (env: NEMOTRON_API, default: {default_url})",
    )
    p.add_argument("--max-tokens", type=int, default=1024, metavar="N",
                   help="Max tokens to generate (default: 1024)")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="Show platform, API URL, encoding size, and token counts")
    return p.parse_args()


def encode_file(path, verbose):
    ext = path.rsplit(".", 1)[-1].lower()
    mime = MIME_TYPES.get(ext)
    if not mime:
        sys.exit(f"Unsupported video format '.{ext}'. Supported: {', '.join(MIME_TYPES)}")
    if not os.path.isfile(path):
        sys.exit(f"File not found: {path}")

    file_size_mb = os.path.getsize(path) / (1024 * 1024)
    if file_size_mb > WARN_SIZE_MB:
        print(f"warning: {path} is {file_size_mb:.0f} MB — encoding may be slow. "
              f"Consider passing a URL instead.", file=sys.stderr)

    if verbose:
        print(f"encoding: {path} ({file_size_mb:.1f} MB)")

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
        with urllib.request.urlopen(req, context=ctx, timeout=300) as resp:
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

    if args.video.startswith("http://") or args.video.startswith("https://"):
        video_url = args.video
        if args.verbose:
            print(f"video: {video_url}")
    else:
        video_url = encode_file(args.video, args.verbose)
        if args.verbose:
            encoded_mb = len(video_url) * 3 // 4 // (1024 * 1024)
            print(f"encoded size: ~{encoded_mb} MB — sending to server...")

    result = chat(args.url, {
        "model": "nemo3-nano-omni",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "video_url", "video_url": {"url": video_url}},
                {"type": "text", "text": args.prompt},
            ],
        }],
        "max_tokens": args.max_tokens,
        "mm_processor_kwargs": {"use_audio_in_video": True},
    })
    print_response(result, args.verbose)


if __name__ == "__main__":
    main()
