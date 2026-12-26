from typing import Any


def step(
    step_id: str,
    title: str,
    detail: str,
    duration_ms: float | None = None,
    status: str = "done",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "id": step_id,
        "title": title,
        "detail": detail,
        "status": status,
    }
    if duration_ms is not None:
        payload["duration_ms"] = round(duration_ms, 1)
    return payload
