"""Anonymous server-side history scope for a public Streamlit demo."""
from secrets import token_urlsafe
from collections.abc import MutableMapping

_SCOPE_KEY = "_anonymous_history_scope_v2"

def visitor_scope(state: MutableMapping) -> str:
    """Reuse the current server session scope, never a user-entered or legacy workspace."""
    scope = state.get(_SCOPE_KEY)
    if not isinstance(scope, str) or not scope.startswith("visitor:") or len(scope) < 40:
        # A new anonymous session must not inherit old authenticated/shared UI state.
        for key in ("authenticated","private_workspace","latest","recent_rows","history",
                    "history_events","pending","db_ready","visitor_reports","pending_reports",
                    "last_preview","browser_run","camera_run"):
            state.pop(key,None)
        scope = "visitor:" + token_urlsafe(32)
        state[_SCOPE_KEY] = scope
    return scope
