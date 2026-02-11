"""Cal.com webhook handler — receives booking events and manages bot lifecycle.

Run with:
    uvicorn src.scheduling.webhooks:app --host 0.0.0.0 --port 8000
"""

import logging
from datetime import datetime, timezone

from fastapi import BackgroundTasks, FastAPI, Request

from src.config import load_config

logger = logging.getLogger(__name__)

app = FastAPI(title="Onboarding Agent Webhooks")

# In-memory store for active sessions (use a DB in production)
_active_sessions: dict[str, dict] = {}


@app.post("/webhooks/cal")
async def cal_webhook(request: Request, background_tasks: BackgroundTasks):
    """Handle Cal.com webhook events.

    Expected events:
    - BOOKING_CREATED: Store booking metadata
    - MEETING_STARTED: Spin up bot and join the call
    - MEETING_ENDED: Tear down bot and save session log
    """
    payload = await request.json()
    event_type = payload.get("triggerEvent", "")
    booking_data = payload.get("payload", {})

    logger.info(f"Cal.com webhook: {event_type}")

    if event_type == "BOOKING_CREATED":
        return await _handle_booking_created(booking_data)
    elif event_type == "MEETING_STARTED":
        background_tasks.add_task(_handle_meeting_started, booking_data)
        return {"status": "bot_launching"}
    elif event_type == "MEETING_ENDED":
        return await _handle_meeting_ended(booking_data)
    else:
        logger.debug(f"Ignoring event: {event_type}")
        return {"status": "ignored"}


async def _handle_booking_created(data: dict) -> dict:
    """Store booking metadata for when the meeting starts."""
    booking_uid = data.get("uid", "")
    attendee = data.get("attendees", [{}])[0] if data.get("attendees") else {}
    metadata = data.get("metadata", {})

    session = {
        "booking_uid": booking_uid,
        "attendee_email": attendee.get("email", ""),
        "attendee_name": attendee.get("name", ""),
        "company": metadata.get("company", ""),
        "software_to_setup": metadata.get("software", "puzzle").split(","),
        "meeting_url": metadata.get("videoCallUrl", ""),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "booked",
    }

    _active_sessions[booking_uid] = session
    logger.info(
        f"Booking created: {session['attendee_name']} ({session['attendee_email']}) "
        f"— software: {session['software_to_setup']}"
    )
    return {"status": "booked", "booking_uid": booking_uid}


async def _handle_meeting_started(data: dict) -> None:
    """Spin up the Pipecat bot and join the Daily room."""
    booking_uid = data.get("uid", "")
    session = _active_sessions.get(booking_uid, {})
    meeting_url = data.get("metadata", {}).get("videoCallUrl", "") or session.get(
        "meeting_url", ""
    )

    if not meeting_url:
        logger.error(f"No meeting URL for booking {booking_uid}")
        return

    logger.info(f"Meeting started — launching bot for {meeting_url}")

    # Update session status
    if booking_uid in _active_sessions:
        _active_sessions[booking_uid]["status"] = "in_progress"

    # Import here to avoid circular imports at module level
    from src.bot import SessionContext, run_bot

    # Build session context from stored booking metadata
    session_context = SessionContext(
        software_to_setup=session.get("software_to_setup", []),
        attendee_name=session.get("attendee_name", ""),
        attendee_email=session.get("attendee_email", ""),
        company=session.get("company", ""),
    )

    try:
        await run_bot(
            room_url=meeting_url,
            token=None,
            session=session_context,
        )
    except Exception:
        logger.error(f"Bot crashed for booking {booking_uid}", exc_info=True)
    finally:
        if booking_uid in _active_sessions:
            _active_sessions[booking_uid]["status"] = "completed"


async def _handle_meeting_ended(data: dict) -> dict:
    """Clean up after a meeting ends."""
    booking_uid = data.get("uid", "")
    session = _active_sessions.pop(booking_uid, None)

    if session:
        session["status"] = "completed"
        session["ended_at"] = datetime.now(timezone.utc).isoformat()
        logger.info(
            f"Meeting ended: {session['attendee_name']} — "
            f"software: {session['software_to_setup']}"
        )
        # In production: save session log to database
    else:
        logger.warning(f"Meeting ended for unknown booking: {booking_uid}")

    return {"status": "completed"}


@app.get("/health")
async def health():
    return {"status": "ok", "active_sessions": len(_active_sessions)}


@app.get("/sessions")
async def list_sessions():
    """List active/recent sessions (for debugging)."""
    return {"sessions": list(_active_sessions.values())}
