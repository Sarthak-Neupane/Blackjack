"""
Save and load Agent 3 tabular Q-values (pickle) with small metadata payloads.

Policies are written under ``outputs/models/`` by convention. Metadata records
training context and a :data:`~learning.state_encoder.STATE_ENCODING_VERSION`
so older pickles can be interpreted correctly after encoder changes.

Only load pickles you created yourself — unpickling can execute arbitrary code
if a file is maliciously crafted.
"""

from __future__ import annotations

import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

from learning.q_table import QTable
from learning.state_encoder import STATE_ENCODING_VERSION

# Default directory for trained policies (callers may use any path).
DEFAULT_MODELS_DIR: Final[Path] = Path("outputs/models")


def merge_policy_metadata(user: dict[str, Any] | None = None) -> dict[str, Any]:
    """
    Fill in standard metadata keys without clobbering caller-provided values.

    Adds missing keys only:

    * ``saved_at`` — UTC timestamp, ISO 8601
    * ``state_encoding_version`` — matches :data:`learning.state_encoder.STATE_ENCODING_VERSION`

    Typical training fields (``total_rounds``, ``epsilon_start``, ``epsilon_end``,
    etc.) are supplied by the trainer. Call :func:`merge_policy_metadata` once,
    then pass the same dict to :func:`save_q_table_pickle` and
    :func:`save_metadata_json` so both files share one timestamp.
    """
    out = dict(user or {})
    if "saved_at" not in out:
        out["saved_at"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    if "state_encoding_version" not in out:
        out["state_encoding_version"] = STATE_ENCODING_VERSION
    return out


def save_q_table_pickle(
    path: str | Path,
    q_table: QTable,
    *,
    metadata: dict[str, Any] | None = None,
) -> None:
    """
    Persist Q-values and metadata with :mod:`pickle` (supports tuple state keys).

    Parent directories are created as needed. Metadata is merged via
    :func:`merge_policy_metadata`.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "q": q_table.as_dict(),
        "meta": merge_policy_metadata(metadata),
    }
    with path.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_q_table_pickle(path: str | Path) -> tuple[dict[Any, dict[Any, float]], dict[str, Any]]:
    """Load nested Q dict and metadata written by :func:`save_q_table_pickle`."""
    with Path(path).open("rb") as f:
        payload = pickle.load(f)
    return payload["q"], payload.get("meta", {})


def save_agent3_policy_pickle(
    path: str | Path,
    *,
    action_q_table: QTable,
    betting_q_table: QTable | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    """
    Persist Agent 3 policy with separate action and betting Q-tables.

    Backward compatibility:
    - ``q`` key is still written (action table) so older readers can work.
    - ``q_action`` and ``q_bet`` are the preferred keys for new code.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "q": action_q_table.as_dict(),
        "q_action": action_q_table.as_dict(),
        "q_bet": {} if betting_q_table is None else betting_q_table.as_dict(),
        "meta": merge_policy_metadata(metadata),
    }
    with path.open("wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_agent3_policy_pickle(
    path: str | Path,
) -> tuple[dict[Any, dict[Any, float]], dict[Any, dict[Any, float]], dict[str, Any]]:
    """
    Load Agent 3 action/betting Q payloads with backward compatibility.

    Returns:
        (action_q_data, betting_q_data, metadata)
    """
    with Path(path).open("rb") as f:
        payload = pickle.load(f)
    meta = payload.get("meta", {})
    action_q = payload.get("q_action")
    if action_q is None:
        action_q = payload.get("q", {})
    betting_q = payload.get("q_bet", {})
    return action_q, betting_q, meta


def q_table_from_payload(data: dict[Any, dict[Any, float]], *, default_q: float = 0.0) -> QTable:
    """Construct a :class:`~learning.q_table.QTable` from a nested dict."""
    qt = QTable(default_q=default_q)
    qt.load_from_dict(data, clear=True)
    return qt


def save_metadata_json(path: str | Path, metadata: dict[str, Any] | None = None) -> None:
    """Human-readable copy of policy metadata (same merge rules as pickle)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    merged = merge_policy_metadata(metadata)
    with path.open("w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)


def default_models_path(filename: str) -> Path:
    """``outputs/models/<filename>`` — convenience for trainers."""
    return DEFAULT_MODELS_DIR / filename
