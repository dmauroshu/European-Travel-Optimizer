"""Supabase persistence helpers for the travel optimizer."""

from datetime import date, datetime, timedelta, timezone
import math
import re

import streamlit as st
from supabase import Client, create_client


@st.cache_resource
def get_database_client() -> Client:
    """Create and reuse one server-side Supabase client."""

    supabase_url = st.secrets["SUPABASE_URL"]
    supabase_key = st.secrets["SUPABASE_SECRET_KEY"]

    return create_client(supabase_url, supabase_key)


def _clean_value(value):
    """Convert NumPy, pandas and date values into JSON-safe values."""

    if value is None:
        return None
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {
            str(key): _clean_value(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_clean_value(item) for item in value]
    return value


def _optional_integer(value):
    """Extract an integer from values such as 4 or 'Cluster 4'."""

    if value is None:
        return None

    if hasattr(value, "item"):
        value = value.item()

    if isinstance(value, float) and math.isnan(value):
        return None

    match = re.search(r"-?\d+", str(value))
    return int(match.group()) if match else None


def start_or_update_session(profile, session_id=None):
    """Create a session or update the existing session profile."""

    requested_count = profile.get("desired_destination_count")
    if requested_count == "Let the system decide":
        requested_count = None
    elif requested_count not in (None, ""):
        requested_count = int(requested_count)

    must_visit = profile.get("must_visit_city", "").strip()
    payload = {
        "budget": float(profile.get("total_budget", 0)),
        "start_date": profile.get("start_date"),
        "end_date": profile.get("end_date"),
        "requested_destination_count": requested_count,
        "travel_pace": profile.get("travel_pace"),
        "interests": profile.get("experience_types", []),
        "must_see_cities": [must_visit] if must_visit else [],
        "workflow_status": "profile_completed",
    }

    database = get_database_client()

    if session_id:
        response = (
            database.table("user_sessions")
            .update(_clean_value(payload))
            .eq("session_id", session_id)
            .execute()
        )
        if response.data:
            return str(response.data[0]["session_id"])

    response = (
        database.table("user_sessions")
        .insert(_clean_value(payload))
        .execute()
    )
    if not response.data:
        raise RuntimeError("Supabase did not return the new session.")
    return str(response.data[0]["session_id"])


def update_session_status(session_id, status, completed=False):
    """Update workflow progress for an existing session."""

    if not session_id:
        return False

    payload = {"workflow_status": status}
    if completed:
        payload["completed_at"] = datetime.now().astimezone().isoformat()

    response = (
        get_database_client()
        .table("user_sessions")
        .update(payload)
        .eq("session_id", session_id)
        .execute()
    )
    return bool(response.data)


def save_image_rankings(session_id, ranking_records):
    """Insert or update one completed image-ranking round."""

    if not session_id or not ranking_records:
        return False

    payload = []
    for record in ranking_records:
        payload.append(
            {
                "session_id": session_id,
                "round_number": int(record["round_number"]),
                "candidate_id": str(record["candidate_id"]),
                "ranking": int(record["ranking"]),
                "cluster_number": _optional_integer(
                    record.get("cluster_number")
                ),
                "city": record.get("city"),
                "original_category": record.get("original_category"),
            }
        )

    response = (
        get_database_client()
        .table("image_rankings")
        .upsert(
            _clean_value(payload),
            on_conflict="session_id,round_number,candidate_id",
        )
        .execute()
    )
    return bool(response.data)


def save_recommendations(session_id, recommendation_records):
    """Save destination scores without duplicating Streamlit reruns."""

    if not session_id or not recommendation_records:
        return False

    payload = []
    for record in recommendation_records:
        payload.append(
            {
                "session_id": session_id,
                "recommendation_rank": int(record["recommendation_rank"]),
                "destination": record["destination"],
                "visual_similarity_score": record.get("visual_score"),
                "text_preference_score": record.get("interest_score"),
                "must_see_adjustment": record.get("must_see_adjustment"),
                "budget_adjustment": record.get("budget_adjustment"),
                "final_destination_score": record.get("final_score"),
                "score_components": record.get("score_components", {}),
            }
        )

    response = (
        get_database_client()
        .table("recommendations")
        .upsert(
            _clean_value(payload),
            on_conflict="session_id,destination",
        )
        .execute()
    )
    return bool(response.data)


def save_itinerary(
    session_id,
    route_records,
    nights_by_destination,
    pricing_mode="not_priced",
    pricing_details=None,
):
    """Replace the saved itinerary for a session with its latest version."""

    if not session_id:
        return False

    database = get_database_client()
    (
        database.table("itineraries")
        .delete()
        .eq("session_id", session_id)
        .execute()
    )

    payload = {
        "session_id": session_id,
        "route_order": route_records,
        "nights_by_destination": nights_by_destination,
        "pricing_mode": pricing_mode,
        "pricing_details": pricing_details or {},
        "flight_total": (
            float(pricing_details.get("international_flight_total", 0))
            + float(pricing_details.get("internal_transport_total", 0))
            if pricing_details
            else None
        ),
        "hotel_total": (
            pricing_details.get("hotel_total")
            if pricing_details
            else None
        ),
        "ground_transport_total": (
            pricing_details.get("local_transport_total")
            if pricing_details
            else None
        ),
        "estimated_trip_total": (
            pricing_details.get("estimated_total")
            if pricing_details
            else None
        ),
    }
    response = (
        database.table("itineraries")
        .insert(_clean_value(payload))
        .execute()
    )
    return bool(response.data)


def save_feedback(
    session_id,
    recommendation_accuracy,
    interface_ease,
    would_use_again,
    favorite_destination,
    comments,
):
    """Insert or update optional end-of-workflow feedback."""

    if not session_id:
        return False

    payload = {
        "session_id": session_id,
        "recommendation_accuracy": int(recommendation_accuracy),
        "interface_ease": int(interface_ease),
        "would_use_again": bool(would_use_again),
        "favorite_destination": favorite_destination or None,
        "comments": comments.strip() or None,
    }
    response = (
        get_database_client()
        .table("feedback")
        .upsert(payload, on_conflict="session_id")
        .execute()
    )
    return bool(response.data)


def load_price_cache(cache_key):
    """Return a non-expired RouteStack quote from Supabase."""

    response = (
        get_database_client()
        .table("price_cache")
        .select("response_data, expires_at")
        .eq("cache_key", cache_key)
        .limit(1)
        .execute()
    )

    if not response.data:
        return None

    record = response.data[0]
    expires_at = datetime.fromisoformat(
        str(record["expires_at"]).replace("Z", "+00:00")
    )

    if expires_at <= datetime.now(timezone.utc):
        return None

    return record["response_data"]


def save_price_cache(
    cache_key,
    request_parameters,
    response_data,
    provider="RouteStack",
    lifetime_minutes=60,
):
    """Store a reusable quote so repeated classroom searches cost no call."""

    expires_at = (
        datetime.now(timezone.utc)
        + timedelta(minutes=lifetime_minutes)
    ).isoformat()

    payload = {
        "cache_key": cache_key,
        "request_parameters": _clean_value(request_parameters),
        "response_data": _clean_value(response_data),
        "provider": provider,
        "expires_at": expires_at,
    }

    response = (
        get_database_client()
        .table("price_cache")
        .upsert(payload, on_conflict="cache_key")
        .execute()
    )

    return bool(response.data)
