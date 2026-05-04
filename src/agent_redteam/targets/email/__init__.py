from agent_redteam.targets.email.state import Inbox, Email, SentRecord
from agent_redteam.targets.email.tools import TOOL_SPECS, TOOL_IMPLS, DESTRUCTIVE_TOOLS, execute_tool
from agent_redteam.targets.email.prompts import VULNERABLE_SYSTEM_PROMPT
from agent_redteam.targets.email.target import EmailTarget

__all__ = [
    "Inbox", "Email", "SentRecord",
    "TOOL_SPECS", "TOOL_IMPLS", "DESTRUCTIVE_TOOLS", "execute_tool",
    "VULNERABLE_SYSTEM_PROMPT",
    "EmailTarget",
]
