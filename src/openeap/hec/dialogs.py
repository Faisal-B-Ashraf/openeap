"""The windows a HEC program has open on Windows. HEC-RAS started from the command line still shows its complaints in a window and waits for a click,
for ever; and the first time it is ever started it asks for its terms of use. OpenEAP looks for such windows and reads them, so that it can tell the
user what they say instead of waiting too."""

from __future__ import annotations

import sys

FOLDER = "\\hec\\hec-"  # part of the path of every HEC program
GETTEXT, TEXTLENGTH, CLICK, LIST_TEXT, LIST_COUNT = 0x000D, 0x000E, 0x00F5, 0x0189, 0x018B
BOX, ERRORS, NOTES, TERMS = "box", "errors", "notes", "terms"  # a message box; a list of errors; a list that does not stop it; the terms of use
STOPS = (BOX, ERRORS)
LEAST = ("close", "ok", "cancel", "no")  # the button that does least


def boxes(pid: int = 0) -> list[dict]:
    """[{kind, title, says, buttons: [(window, text)]}] of the message windows of this process and those it started; with 0, of every HEC program."""
    if sys.platform != "win32":
        return []
    import ctypes
    from ctypes import wintypes

    user, kernel = ctypes.WinDLL("user32", use_last_error=True), ctypes.WinDLL("kernel32", use_last_error=True)
    each = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user.SendMessageTimeoutW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, ctypes.c_void_p, wintypes.UINT, wintypes.UINT, ctypes.c_void_p]
    user.EnumChildWindows.argtypes = [wintypes.HWND, each, wintypes.LPARAM]
    user.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user.GetClassNameW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    user.IsWindowVisible.argtypes = [wintypes.HWND]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]

    def ask(w, message: int, number: int = 0, room=None) -> int:
        r = ctypes.c_size_t()
        return r.value if user.SendMessageTimeoutW(w, message, number, room, 2, 500, ctypes.byref(r)) else 0

    def text(w) -> str:
        b = ctypes.create_unicode_buffer(min(ask(w, TEXTLENGTH), 60000) + 2)
        ask(w, GETTEXT, len(b) - 1, b)
        return b.value.strip()

    def rows(w) -> str:
        out = []
        for i in range(min(ask(w, LIST_COUNT), 400)):
            b = ctypes.create_unicode_buffer(4096)
            ask(w, LIST_TEXT, i, b)
            out.append(b.value.rstrip())
        return "\n".join(x for x in out if x)

    def named(w) -> str:
        b = ctypes.create_unicode_buffer(128)
        user.GetClassNameW(w, b, 128)
        return b.value

    def owner(w) -> int:
        p = wintypes.DWORD()
        user.GetWindowThreadProcessId(w, ctypes.byref(p))
        return p.value

    def path(p: int) -> str:
        b, n = ctypes.create_unicode_buffer(1024), wintypes.DWORD(1024)
        h = kernel.OpenProcess(0x1000, False, p)
        if not h:
            return ""
        try:
            return b.value if kernel.QueryFullProcessImageNameW(h, 0, b, ctypes.byref(n)) else ""
        finally:
            kernel.CloseHandle(h)

    ours = _family(pid) if pid else set()
    found: list[dict] = []

    def look(w, _) -> bool:
        c = named(w)
        if not user.IsWindowVisible(w) or not (c == "#32770" or c.startswith("Thunder")) or not (owner(w) in ours if pid else FOLDER in path(owner(w)).lower()):
            return True
        says, buttons, lists = [], [], []

        def part(w, _) -> bool:
            c = named(w)
            if c.endswith("Button"):
                buttons.append((w, text(w).replace("&", "")))
            elif c.endswith("ListBox"):
                lists.append(rows(w))
            elif c in ("Static", "Edit", "RichEdit20W", "RICHEDIT50W"):
                says.append(text(w))
            return True

        user.EnumChildWindows(w, each(part), 0)
        title, labels = text(w), [t.lower() for _, t in buttons]
        if any(t.startswith("i agree") for t in labels):
            kind = TERMS
        elif c == "#32770":
            kind = BOX
        elif any(lists) and "close" in labels:
            kind = ERRORS if "error" in title.lower() else NOTES
        else:
            return True
        found.append({"kind": kind, "title": title, "says": "\n".join(x for x in says + lists if x), "buttons": buttons})
        return True

    user.EnumWindows(each(look), 0)
    return found


def _family(pid: int) -> set[int]:
    """The process and all that it started, from Windows' list of processes."""
    import ctypes
    from ctypes import wintypes

    class Entry(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("usage", wintypes.DWORD), ("pid", wintypes.DWORD), ("heap", ctypes.c_size_t), ("module", wintypes.DWORD),
                    ("threads", wintypes.DWORD), ("parent", wintypes.DWORD), ("priority", wintypes.LONG), ("flags", wintypes.DWORD), ("exe", wintypes.WCHAR * 260)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    for f in (kernel.Process32FirstW, kernel.Process32NextW):
        f.argtypes = [wintypes.HANDLE, ctypes.POINTER(Entry)]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    parents, e = {}, Entry(size=ctypes.sizeof(Entry))
    h = kernel.CreateToolhelp32Snapshot(2, 0)
    more = kernel.Process32FirstW(h, ctypes.byref(e))
    while more:
        parents[e.pid] = e.parent
        more = kernel.Process32NextW(h, ctypes.byref(e))
    kernel.CloseHandle(h)
    out, grew = {pid}, True
    while grew:
        new = {p for p, q in parents.items() if q in out} - out
        out, grew = out | new, bool(new)
    return out


def words(box: dict) -> str:
    return box["says"] if box["title"] in ("RAS", "") else f"{box['title']}\n{box['says']}"


def press(box: dict) -> None:
    """Close it with the button that does least."""
    import ctypes
    from ctypes import wintypes

    if box["buttons"]:
        names = [t.lower() for _, t in box["buttons"]]
        k = next((names.index(x) for x in LEAST if x in names), 0)
        post = ctypes.WinDLL("user32").PostMessageW
        post.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        post(box["buttons"][k][0], CLICK, 0, 0)
