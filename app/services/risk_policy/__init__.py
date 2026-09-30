"""Adaptive risk policy: pure, deterministic, Decimal-only building blocks.

Nothing in this package performs I/O, reads the clock implicitly or talks to an
exchange. Every function takes its inputs explicitly and returns an explained
result, so each decision can be unit-tested with known values and persisted
verbatim for audit.
"""
