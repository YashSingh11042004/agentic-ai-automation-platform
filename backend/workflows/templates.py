"""Pre-built workflow template definitions."""

BUILT_IN_TEMPLATES = [
    {
        "name": "Research & Report",
        "description": "Search the web, analyze findings, and produce a structured report",
        "default_goal": "Research the topic and produce a comprehensive summary with key insights",
        "require_approval_for": [],
        "tags": ["research", "analysis"],
    },
    {
        "name": "Data Analysis",
        "description": "Read data, compute statistics, and summarize findings",
        "default_goal": "Read the dataset, calculate key metrics, and summarize the results",
        "require_approval_for": [],
        "tags": ["data", "analysis"],
    },
    {
        "name": "Email Campaign",
        "description": "Draft and send targeted emails with human approval gate",
        "default_goal": "Draft a professional email and send it after human review",
        "require_approval_for": ["send_email"],
        "tags": ["email", "communication"],
    },
    {
        "name": "File Operations",
        "description": "Process data and write results to files with human approval",
        "default_goal": "Process the input data and write the output to a structured file",
        "require_approval_for": ["write_file"],
        "tags": ["files", "automation"],
    },
    {
        "name": "Full Automation",
        "description": "End-to-end automation with approval for all sensitive operations",
        "default_goal": "Complete the requested task using all available tools with human oversight",
        "require_approval_for": ["send_email", "write_file", "schedule_task"],
        "tags": ["automation", "enterprise"],
    },
]
