from __future__ import annotations

import logging
import os
import sys

from dotenv import load_dotenv

load_dotenv()

# Suppress noisy logs so only the final response goes to stdout
logging.basicConfig(level=logging.WARNING, stream=sys.stderr)


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python3 run_agent.py <query>", file=sys.stderr)
        print("       python3 run_agent.py --hype <query>", file=sys.stderr)
        sys.exit(1)

    # Check for --hype flag to force hype intent (simulates /hype command)
    force_intent = None
    query = sys.argv[1]

    if query.startswith("--hype"):
        force_intent = "hype"
        if query == "--hype" and len(sys.argv) > 2:
            query = sys.argv[2]
        else:
            query = query[6:].strip()

    if not query:
        print("Error: No query provided", file=sys.stderr)
        sys.exit(1)

    from bootstrap import init_graph, make_initial_state

    graph = init_graph(use_http_chroma=False)
    result = graph.invoke(make_initial_state(query, force_intent))

    response = result.get("hype_post") or result.get("final_response") or ""
    print(response)


if __name__ == "__main__":
    main()
