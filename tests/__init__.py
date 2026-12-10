# Makes tests/ a package so pytest collects suites as
# tests.<problem>.test_* (package mode). This matters because several
# test basenames repeat across problem dirs (e.g. test_fix98_platform.py
# in p1 and p3) and because four of the five per-problem test dirs
# carry their own __init__.py: without this file, pytest would put
# tests/ on sys.path and `import problem1_rag` would resolve to the
# tests/problem1_rag package instead of src/problem1_rag.
