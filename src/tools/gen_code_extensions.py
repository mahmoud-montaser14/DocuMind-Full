"""Generate the CHAT_CODE_EXTS constant in web/js/render.js from the
server's CODE_EXTENSIONS (src/problem1_rag/pdf_loader.py).

The client copy must never be hand-maintained again (Phase 1):
the server set is the single source of truth, and this script
rewrites the GENERATED block in web/js/render.js with the same
extensions, sorted, so the client enforces exactly the set the
server accepts. Run after any CODE_EXTENSIONS change:

    python src/tools/gen_code_extensions.py

(Phase 3: the block moved out of web/index.html into web/js/render.js
with the rest of the chat-render code; the markers and the block shape
are unchanged.) The branch harness (tests/test-libraries-ui.js, check
118a) pins CHAT_CODE_EXTS at parse time, so the block stays a plain
const array — no async /config fetch (it could not populate
the set before the harness reads it). The generated block is
delimited by the BEGIN/END markers; the script replaces only
between them.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
INDEX = ROOT / "web" / "js" / "render.js"  # Phase 3: the block lives in render.js, not index.html

START = "// BEGIN GENERATED CODE_EXTENSIONS (src/tools/gen_code_extensions.py)"
END = "// END GENERATED CODE_EXTENSIONS"


def main() -> int:
    sys.path.insert(0, str(ROOT / "src"))
    from problem1_rag.pdf_loader import CODE_EXTENSIONS

    exts = sorted(CODE_EXTENSIONS)
    lines = [START, "const CHAT_CODE_EXTS = ["]
    for ext in exts:
        lines.append(f'  "{ext}",')
    lines.append("];")
    lines.append(END)
    block = "\n".join(lines)

    text = INDEX.read_text(encoding="utf-8")
    pattern = re.compile(re.escape(START) + r".*?" + re.escape(END),
                         re.DOTALL)
    if not pattern.search(text):
        print(f"ERROR: markers not found in {INDEX}")
        return 1
    INDEX.write_text(pattern.sub(lambda _: block, text, count=1),
                     encoding="utf-8")
    print(f"wrote {len(exts)} extensions to {INDEX}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
