"""Outbound integrations: signed webhooks, cron scheduling and notification templates.

Everything here runs offline. HTTP goes through :mod:`httpx`, so tests can swap in
an :class:`httpx.MockTransport` without touching the network.
"""

from integrations.notifications import (
    SLACK_HEADER_LIMIT,
    SLACK_SECTION_LIMIT,
    MessageTemplate,
    NotificationTemplate,
    TemplateError,
    TemplateRegistry,
    escape_slack,
)
from integrations.scheduler import (
    CronError,
    CronExpression,
    DueJob,
    JobScheduler,
    SchedulerError,
)
from integrations.webhooks import (
    DELIVERY_HEADER,
    EVENT_HEADER,
    SIGNATURE_HEADER,
    DeliveryResult,
    WebhookError,
    WebhookSender,
    build_payload,
    sign_body,
    verify_signature,
)

__all__ = [
    "DELIVERY_HEADER",
    "EVENT_HEADER",
    "SIGNATURE_HEADER",
    "SLACK_HEADER_LIMIT",
    "SLACK_SECTION_LIMIT",
    "CronError",
    "CronExpression",
    "DeliveryResult",
    "DueJob",
    "JobScheduler",
    "MessageTemplate",
    "NotificationTemplate",
    "SchedulerError",
    "TemplateError",
    "TemplateRegistry",
    "WebhookError",
    "WebhookSender",
    "build_payload",
    "escape_slack",
    "sign_body",
    "verify_signature",
]
