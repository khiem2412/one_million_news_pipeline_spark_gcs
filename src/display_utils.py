"""
Display utilities for formatted pipeline output.
Provides box-drawing and table helpers for clean, screenshot-friendly console output.
"""

W = 72  # Default width


def header(title, subtitle=""):
    """Print a major section header with double-line box."""
    print()
    print("╔" + "═" * (W - 2) + "╗")
    print("║  " + title.ljust(W - 4) + "║")
    if subtitle:
        print("║  " + subtitle.ljust(W - 4) + "║")
    print("╚" + "═" * (W - 2) + "╝")
    print()


def section(title):
    """Print a sub-section header with single-line box."""
    print()
    print("┌" + "─" * (W - 2) + "┐")
    print("│  " + title.ljust(W - 4) + "│")
    print("└" + "─" * (W - 2) + "┘")


def kv(key, value, indent=2):
    """Print a key-value pair."""
    print(" " * indent + f"▸ {key}: {value}")


def kvs(pairs, indent=2):
    """Print multiple key-value pairs."""
    for k, v in pairs:
        kv(k, v, indent)


def table(headers, rows, align=None):
    """
    Print a formatted table with box-drawing characters.
    align: list of '<', '>', '^' per column (default: left for str, right for numbers).
    """
    if not rows:
        print("  (no data)")
        return

    ncols = len(headers)

    # Compute column widths
    widths = [len(str(h)) for h in headers]
    for r in rows:
        for i in range(min(ncols, len(r))):
            widths[i] = max(widths[i], len(str(r[i])))
    widths = [w + 2 for w in widths]  # padding

    # Auto-align: right for numbers, left for strings
    if not align:
        align = []
        for i in range(ncols):
            sample = rows[0][i] if rows else ""
            if isinstance(sample, (int, float)):
                align.append(">")
            else:
                align.append("<")

    def fmt_cell(val, w, a):
        s = str(val)
        if a == ">":
            return s.rjust(w - 1) + " "
        elif a == "^":
            return s.center(w)
        else:
            return " " + s.ljust(w - 1)

    # Top border
    print("  ┌" + "┬".join("─" * w for w in widths) + "┐")
    # Header
    hdr = "│".join(fmt_cell(h, w, "^") for h, w in zip(headers, widths))
    print("  │" + hdr + "│")
    # Separator
    print("  ├" + "┼".join("─" * w for w in widths) + "┤")
    # Data rows
    for r in rows:
        cells = "│".join(fmt_cell(r[i] if i < len(r) else "", widths[i], align[i])
                         for i in range(ncols))
        print("  │" + cells + "│")
    # Bottom border
    print("  └" + "┴".join("─" * w for w in widths) + "┘")


def success(msg):
    """Print a success message."""
    print(f"  ✓ {msg}")


def info(msg):
    """Print an info message."""
    print(f"  ℹ {msg}")


def progress(step, total, msg=""):
    """Print a progress indicator."""
    pct = step / total * 100 if total > 0 else 0
    bar_len = 30
    filled = int(bar_len * step / total) if total > 0 else 0
    bar = "█" * filled + "░" * (bar_len - filled)
    suffix = f"  {msg}" if msg else ""
    print(f"  [{bar}] {pct:5.1f}% ({step:,}/{total:,}){suffix}")


def done_banner(step_name, elapsed_s):
    """Print a completion banner for a step."""
    print()
    print("═" * W)
    print(f"  ✅  {step_name} COMPLETED  —  {elapsed_s:.0f}s")
    print("═" * W)
    print()
