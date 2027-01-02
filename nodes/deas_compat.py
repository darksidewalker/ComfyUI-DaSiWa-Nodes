"""Keep released DEAS versions working after the Director's id change (0.6.0, issue #115).

DEAS up to 0.5.x builds its H3 graphs with "MiniMaxH3Director" and stops its
environment update when that id is missing. Its "Update everything" runs that
check with the old program, so only the node pack can prevent the failure.
A standalone ComfyUI never gets the old id: another pack registers it too.
"""
import os

OLD_DIRECTOR_ID = "MiniMaxH3Director"


def in_deas_environment(pack_dir):
    """DEAS writes <env>/deas-plan.json before it downloads <env>/ComfyUI/custom_nodes/<pack>."""
    # abspath, not realpath: a linked pack belongs to the ComfyUI that loads it.
    environment = os.path.abspath(os.path.join(pack_dir, "..", "..", ".."))
    return os.path.isfile(os.path.join(environment, "deas-plan.json"))


def legacy_nodes(pack_dir, director):
    """{old id: node} inside a DEAS environment, else {}."""
    if not in_deas_environment(pack_dir):
        return {}
    # DEPRECATED hides the second entry from ComfyUI's node search.
    return {OLD_DIRECTOR_ID: type("MiniMaxH3DirectorOldId", (director,), {"DEPRECATED": True})}
