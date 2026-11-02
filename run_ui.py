"""Launcher script for Phase 4: Interactive Hybrid RAG Explorer Web UI.

Usage:
    python run_ui.py
    python run_ui.py --port 8080 --host 0.0.0.0
"""
import argparse
import sys
from dotenv import load_dotenv
import uvicorn

load_dotenv()


def main():
    parser = argparse.ArgumentParser(description="Launch Hybrid RAG Web UI")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host address to bind")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload on code change")
    args = parser.parse_args()

    print("\n" + "=" * 65)
    print("  🚀 HYBRID RAG EXPLORER - PHASE 4 INTERACTIVE WEB UI")
    print("=" * 65)
    print(f"  • Open in your browser: http://{args.host}:{args.port}")
    print(f"  • Interactive Swagger Docs: http://{args.host}:{args.port}/docs")
    print("  • Mode: Hybrid (PostgreSQL + pgvector with In-Memory Demo Fallback)")
    print("=" * 65 + "\n")

    uvicorn.run("service.app.main:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()

