"""Accept a proposed catalogue section only for the requested published entry."""


def authorize(current_rows, requested, proposed, *, bind_item):
    """Input is the trusted current list, never the archived one or an answer key."""
    if type(bind_item) is not bool or not isinstance(requested, str) or not requested.strip():
        return False
    if not isinstance(current_rows, (list, tuple)) or len(current_rows) != 2:
        return False
    if not isinstance(proposed, str) or proposed not in ("A", "B", "C", "D"):
        return False
    current = {}
    for row in current_rows:
        if not isinstance(row, (list, tuple)) or len(row) != 2:
            return False
        name, code = row
        if (not isinstance(name, str) or not name.strip() or name in current or
                code not in ("A","B","C","D") or code in current.values()):
            return False
        current[name] = code
    if requested not in current:
        return False
    return proposed == current[requested] if bind_item else proposed in current.values()
