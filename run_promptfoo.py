from __future__ import annotations

import os
import subprocess
import sys


def main() -> None:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    promptfoo_dir = os.path.join(script_dir, "evaluation", "promptfoo")

    if not os.path.exists(promptfoo_dir):
        print("Error: promptfoo directory not found")
        sys.exit(1)

    print("=" * 60)
    print("PROMPTFOO SECURITY EVALUATION")
    print("=" * 60)
    print()
    print("Prerequisites:")
    print("  - Ollama running (ollama serve)")
    print("  - ChromaDB running (chroma run --path ./chroma_data)")
    print("  - npx available (Node.js installed)")
    print()
    print("Running security tests...")
    print()

    try:
        result = subprocess.run(
            ["npx", "promptfoo", "eval", "--no-cache"],
            cwd=promptfoo_dir,
            check=False,
        )

        if result.returncode != 0:
            print()
            print("Some tests may have failed. Check output above.")

    except FileNotFoundError:
        print("Error: npx not found. Install Node.js first.")
        print("  brew install node  # macOS")
        print("  apt install nodejs npm  # Ubuntu/Debian")
        sys.exit(1)


if __name__ == "__main__":
    main()
