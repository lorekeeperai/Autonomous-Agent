"""Deployment options that sit beside the product.
Nothing under `autonomous_agent/` imports this package at module level;
the one seam is `roles/factory.dispatcher_for`, a function-local import taken only when
`Settings.agent_backend` names a backend that lives here.

This file must stay importable under Python 3.12: the arm image runs `extensions.agentcore.arm_server`
on its own interpreter.
"""
