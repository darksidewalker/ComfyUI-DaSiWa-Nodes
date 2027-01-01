"""Upstream anchor resolution for H3 degradation protection.

The anchor is the first clip of the chain: the root of the ClipStore
``parent_id`` chain. ClipStore checkpoints are immutable (one id per stage,
never "latest"), so the anchor is stable across re-runs. An explicit
``anchor_id`` resets it to a later clip, e.g. at a scene change; it must be
an ancestor of the source clip.
"""
from ..h3_continuity.core import safe_id
from ..h3_continuity.inspection import checkpoint_issues
from ..h3_continuity.vendor.continuation_nodes import video_latent_t


def anchor_chain(store, session, source_id):
    """Ids from ``source_id`` up to the chain root, source first."""
    chain, seen = [], set()
    current = safe_id(source_id)
    while current:
        if current in seen:
            raise ValueError("Continuity parent chain is cyclic.")
        seen.add(current)
        chain.append(current)
        current = store.metadata(session, current, ready=False).get("parent_id", "") or ""
    return chain


def resolve_anchor(store, session, source_id, explicit=None):
    """Return the explicit anchor (must be an ancestor) or the chain root."""
    chain = anchor_chain(store, session, source_id)
    if not explicit:
        return chain[-1]
    explicit = safe_id(explicit)
    if explicit not in chain:
        raise ValueError("Degradation anchor must be an ancestor of the source clip.")
    return explicit


def anchor_token(info):
    """Global latent index of the anchor clip's first own single-frame latent.

    Checkpoints are cumulative: index 0 is always the chain root's first frame.
    Only every fifth latent holds a single frame, like the slot it is put into,
    so a later clip's keystone is 12 frames into that clip.
    """
    if not info.get("parent_id"):
        return 0
    start = info.get("segment_start_frame")
    if start is None:
        start = info["frames"] - info["extension_frames"]
    return -(-video_latent_t(start) // 5) * 5


def validate_anchor(store, session, anchor_id, mode, width, height):
    """Anchor must be a ready checkpoint on the guide's canvas and family."""
    info = store.inspect(session, anchor_id)
    issues = checkpoint_issues(info, mode, width, height)
    if issues:
        raise ValueError("Anchor clip: " + " ".join(issues))
    return info
