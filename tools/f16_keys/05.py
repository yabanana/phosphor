"""F16 ticket 05: the evaluation kinds of the blending-array reference (red stub: every evaluator raises until step 3).

Kinds: `oit-blend` (OIT-1, OIT-2, OIT-4, OIT-5, dispatched on the key's gate) and `oit-count` (OIT-3).  This module owns no key: the OIT
keys of tools/f16_keys/04.py stay pending until 09b, 10 and 11 activate them in their own modules.  Module level is stdlib only
(plan mode runs without numpy).
"""

STEP = "05: step 2"
ABSORBER_MAX_FRAGMENTS = 8


def sibling(folder, own_name, other_name):
    raise NotImplementedError(STEP)


def background_key(spec):
    raise NotImplementedError(STEP)


def oit_exact(context, name, spec, folder):
    raise NotImplementedError(STEP)


def oit_orders(context, name, spec, folder):
    raise NotImplementedError(STEP)


def oit_absorbers(context, name, spec, folder):
    raise NotImplementedError(STEP)


def oit_overflow(context, name, spec, folder):
    raise NotImplementedError(STEP)


def oit_count(context, name, spec, folder):
    raise NotImplementedError(STEP)


def evaluate_oit_blend(context, name, spec, folder):
    raise NotImplementedError(STEP)


def evaluate_oit_count(context, name, spec, folder):
    raise NotImplementedError(STEP)


# f16-keys begin
KEYS = {}
# f16-keys end

ACTIVATES = []

KINDS = {"oit-blend": evaluate_oit_blend, "oit-count": evaluate_oit_count}
