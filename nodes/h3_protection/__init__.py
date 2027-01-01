"""H3 degradation protection: upstream-anchor hold, keystone and attention.

Algorithms after Geiru Context Suite (roycho87/geiru_context_suite, GPL-3.0):
masked tail hold with drop_last, clip-1 frame-0 keystone graft, context-noise
ramp and lighting-block keystone attention. DaSiWa differences: the anchor is
the root of the ClipStore parent_id chain (no Load Latent, folder or shot
counter), and all state travels in the continuity context.
"""
