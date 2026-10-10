"""Single source of truth for the Task 7 class labels.

Task 7 is a 7-class problem.  The seven characters are exactly the characters
that appear in the Figure 1 reference line (HD44780A00), and they are also the
seven directory names of ``dataset_2026``.

The ordering below MUST match ``CLASSES`` in the Task 7-1 split generator
(``ME5411_Project-member-c-task7-cnn/src/make_split.py``).  Keeping the mapping
in one module means training, evaluation, confusion-matrix labels and chip
inference can never disagree.

Do not re-order this list: a checkpoint's integer output index is only
meaningful together with the label order that produced it.

(Some entry points also reference ``INDEX_TO_CLASS`` in the README table of
contents; the canonical helper functions below are what the code calls.)
"""

from __future__ import annotations

# The official class list, in the canonical project order.
CLASS_NAMES: tuple[str, ...] = ("0", "4", "7", "8", "A", "D", "H")

# Text character -> integer class index (the MLP output index).
CLASS_TO_INDEX: dict[str, int] = {name: i for i, name in enumerate(CLASS_NAMES)}

# Integer class index -> text character.
INDEX_TO_CLASS: dict[int, str] = {i: name for name, i in CLASS_TO_INDEX.items()}

NUM_CLASSES: int = len(CLASS_NAMES)


def class_to_index(name: str) -> int:
    """Map a textual class name (e.g. ``"A"``) to its integer index."""
    try:
        return CLASS_TO_INDEX[name]
    except KeyError as exc:  # pragma: no cover - defensive
        raise KeyError(
            f"unknown class {name!r}; expected one of {list(CLASS_NAMES)}"
        ) from exc


def index_to_class(index: int) -> str:
    """Map an integer class index back to its textual class name."""
    try:
        return INDEX_TO_CLASS[int(index)]
    except (KeyError, ValueError) as exc:  # pragma: no cover - defensive
        raise KeyError(
            f"unknown class index {index!r}; expected 0..{NUM_CLASSES - 1}"
        ) from exc


def indices_to_string(indices) -> str:
    """Join a sequence of class indices into the predicted character string.

    Available for callers that hold indices only.  The inference scripts build
    the string from the per-character records instead, so that the printed table
    and the assembled string cannot disagree.
    """
    return "".join(index_to_class(i) for i in indices)
