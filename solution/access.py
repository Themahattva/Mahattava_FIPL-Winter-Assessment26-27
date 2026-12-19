"""Allowlist projection for role-based ticket viewing."""

ROLES = {"client", "support", "functional", "developer"}


class AccessError(ValueError):
    pass


def render(pred: dict, role: str, user: str | None = None,
           assigned_to: str | None = None) -> dict:
    role = (role or "").strip().lower()
    if role not in ROLES:
        raise AccessError("unknown role")
    assigned = (role == "developer" and bool(user and user.strip())
                and bool(assigned_to and assigned_to.strip())
                and user.strip() == assigned_to.strip())
    visibility = pred["visibility"]
    restricted = visibility == "technical_restricted"
    out = {
        "ticket_id": pred["ticket_id"],
        "viewer": {"role": role, "user": user if role == "developer" else None,
                   "assigned": bool(assigned)},
        "module": pred["classification"]["module"],
        "visibility": visibility,
        "clarity": pred["clarity"],
        "confidence": pred["confidence"],
        "citations": [
            {"id": c["id"], "source_type": c.get("source_type"),
             "relevance": c.get("relevance"),
             **({"quote": c.get("quote")} if assigned or not restricted else {})}
            for c in pred.get("citations", [])
        ],
        "similar_ticket_ids": pred.get("similar_ticket_ids", []),
    }
    if visibility == "manual":
        out["status"] = "Routed to a person. Not handled by the assistant."
        return out
    out["solution"] = pred["solution"]
    if restricted:
        if assigned:
            out["technical_solution"] = pred["technical_solution"]
        elif role == "client":
            out["status"] = "Escalated to the technical team."
        else:
            out["status"] = "Technical ticket. Short non-technical summary below."
    return out

