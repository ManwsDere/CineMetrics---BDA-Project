"""
run.py
──────
Convenience entry-point.

Usage:
    python run.py              # start Flask on port 5000
    python run.py --port 8080  # custom port
"""

import argparse
import sys
import os

# Make project root importable
sys.path.insert(0, os.path.dirname(__file__))

def main():
    parser = argparse.ArgumentParser(description="CineMetrics AI – Movie Analytics Platform")
    parser.add_argument("--port", type=int, default=5000, help="Port to run on (default: 5000)")
    parser.add_argument("--host", default="127.0.0.1", help="Host (default: 127.0.0.1)")
    parser.add_argument("--debug", action="store_true", help="Enable debug mode")
    args = parser.parse_args()

    from app import app
    print(f"\n🎬  CineMetrics AI starting on http://{args.host}:{args.port}\n")
    app.run(host=args.host, port=args.port, debug=args.debug)


if __name__ == "__main__":
    main()
