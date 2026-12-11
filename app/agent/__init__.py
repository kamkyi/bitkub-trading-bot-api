"""Ops Agent: an LLM operations analyst for the trading bot.

Permission model (enforced by tests, not by convention):

* READ    - every tool in ``tools.py`` is a SELECT. No tool writes trading state.
* PROPOSE - the agent may *propose* actions; proposals are stored, never applied.
* NEVER   - this package must not import the order manager, executors or any
            exchange trading client. ``tests/test_ops_agent.py`` checks the
            import graph so a future edit cannot quietly add that path.

Detection is deterministic (``detectors.py``); the model triages, explains and
writes the report. Its output is validated against the tool data it saw
(``validator.py``); anything ungrounded is rejected and a deterministic report
is returned instead. The agent fails closed into *reporting*, never into acting.
"""
