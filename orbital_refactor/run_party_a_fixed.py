"""Run the Party-A algorithm using fixed input and output directories."""

from __future__ import annotations

import json
import sys
import traceback

from interfaces.party_a_fixed_runtime import (
    default_workspace_root,
    run_fixed_workspace,
)


def main() -> int:
    try:
        summary = run_fixed_workspace(default_workspace_root())
    except Exception:
        traceback.print_exc(file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
