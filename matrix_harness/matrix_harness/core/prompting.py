from __future__ import annotations


EXECUTION_WORKSPACE_PATH_REQUIREMENTS = (
    "Path handling requirements:\n"
    "- All input attachments are already available in the current working directory / execution workspace root.\n"
    "- Use relative paths only for reading inputs, writing outputs, and calling tools.\n"
    "- Do not cd to, read from, or write to absolute host paths such as /tmp/..., /home/..., ~/..., $HOME/..., or ${HOME}/...\n"
    "- When calling finish, pass only relative file paths for final deliverables, for example \"output.xlsx\"."
)

WEB_ACCESS_REQUIREMENTS = (
    "Web access requirements:\n"
    "- If a page is unavailable, blocks automated access, or requires payment/login/subscription, try it at most once.\n"
    "- Do not spend repeated attempts on paid, blocked, or unavailable pages; switch to a free and accessible source instead.\n"
    "- If you use an alternative source, briefly note that the original source was unavailable or not freely accessible."
)
