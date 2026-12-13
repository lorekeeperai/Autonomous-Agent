"""Deploy to Amazon Bedrock AgentCore:
the five images as AgentCore Runtime sessions sharing one EFS file system, a
dispatcher backend (`dispatcher.AgentCoreDispatcher`) selected by `AA_AGENT_BACKEND=agentcore`, the
servers that run inside the sessions (`agent_server`, `arm_server`, `orchestrator_server`), the
deployment (`deploy`), the client (`client`), the overrides document (`overrides`, `schema`), memory
(`memory`), observability (`observability`) and the benchmark preflight (`preflight`).

Importing this package pulls in nothing: every module imports what it needs itself, and `constants`,
`runtime_app` and `arm_server` import only the standard library and `bedrock_agentcore`, because the
arm image runs them on Python 3.12. "The harness" in this repository is
`autonomous_agent/harness/arm_run.py`; the AWS product of the same name is the AgentCore managed loop and is
not used here.
"""
