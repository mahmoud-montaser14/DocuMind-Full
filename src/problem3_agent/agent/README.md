# agent/ submodules (Phase 6)

The agent's implementation lives here, split out of the old
`agent.py` (10,330 lines). There is deliberately NO
`__init__.py` in this directory: if one existed, the
`agent/` package would SHADOW the thin re-export module
`problem3_agent/agent.py` (verified), and `agent.py` would
become dead code. Instead `agent.py` sets `__path__` to
this directory before importing the submodules, so
`problem3_agent.agent.<submodule>` resolves here.

Do NOT add `__init__.py` here. Do NOT import these modules
directly from outside `problem3_agent` -- import from
`problem3_agent.agent`, which re-exports the whole
namespace.
