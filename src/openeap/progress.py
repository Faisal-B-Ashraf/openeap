"""Long work: what is going to happen, how long it takes on this computer, and how far it is.

A `Progress` stands in for the `say` function that the modeling code is given. Called with a line of text it passes the
line on; besides that the code tells it which step begins and how large it is. The time of a step is a base time, worked
out from the size of the model, times the pace of this computer. The pace is measured while the steps run, so the time
left gets better on the way, and it is kept for the next run (`home()`/pace.json: a few numbers, nothing of the project).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional

from .plain import write_text

SLOWEST, FASTEST = 8.0, 0.125  # a measured pace outside this is a hiccup, not the computer
SURE_S = 60.0  # a step this long counts as much as what was known before


@dataclass
class Step:
    key: str
    label: str
    base_s: float  # on the computer the base times were measured on
    pace: str = ""  # steps with the same pace are slow or fast together: "hms", "2d", "1d", "web", "maps", "lookup"
    state: str = "next"  # next | now | done | skipped
    took_s: float = 0.0


def home() -> Path:
    """Where OpenEAP keeps what belongs to the computer and not to a project."""
    own = os.environ.get("OPENEAP_HOME")
    if own:
        return Path(own)
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "OpenEAP"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "openeap"


def paces() -> dict[str, float]:
    """How long this computer takes for each kind of step, over the base time."""
    try:
        got = json.loads((home() / "pace.json").read_text(encoding="utf-8"))
        return {str(k): min(max(float(v), FASTEST), SLOWEST) for k, v in got.items()}
    except (OSError, ValueError, AttributeError, TypeError):
        return {}


# ------------------------------------------------------------------ words


def about(seconds: float) -> str:
    """'under a minute', 'about 7 minutes', 'about 1 hour 20 minutes'."""
    return "under a minute" if seconds < 50 else f"about {_long(_round(seconds / 60))}"


def spent(seconds: float) -> str:
    """'40 seconds', '7 minutes', for what is over."""
    return f"{max(round(seconds), 1)} second{'s' if round(seconds) > 1 else ''}" if seconds < 100 else _long(int(round(seconds / 60)))


def _round(minutes: float) -> int:
    to = 1 if minutes < 10 else 5 if minutes < 90 else 10
    return max(int(round(minutes / to)) * to, 1)


def _long(minutes: int) -> str:
    h, m = divmod(minutes, 60)
    words = [f"{h} hour{'s' if h != 1 else ''}"] if h else []
    return " ".join(words + ([f"{m} minute{'s' if m != 1 else ''}"] if m or not h else []))


def _short(minutes: int) -> str:
    h, m = divmod(minutes, 60)
    return f"{h} h {m} min" if h else f"{m} min"


def total(steps: Iterable[Step], known: Optional[dict[str, float]] = None) -> str:
    """The time of all steps as a range: wide until this computer has done such work before."""
    known = paces() if known is None else known
    steps = list(steps)
    low = high = 0.0
    for s in steps:
        t, sure = s.base_s * known.get(s.pace, 1.0), s.pace in known or not s.pace
        a, b = (0.6, 1.7) if not sure else (0.8, 1.5) if s.pace in ("2d", "lookup") else (0.85, 1.2)  # it also depends on how fast the water runs in 2D, and on how well the dam shows in the lidar
        low, high = low + t * a, high + t * b
    if high < 50:
        return "under a minute"
    a, b = _round(low / 60), _round(high / 60)
    if a == b:
        return f"about {_long(b)}"
    return f"about {a} to {b} minutes" if b < 60 else f"about {_long(a)} to {_long(b)}"


def clock(t: float) -> str:
    return time.strftime("%I:%M %p", time.localtime(t)).lstrip("0")


def when(t: float) -> str:
    """'at 4:15 PM', and with the day where that is not today."""
    then = time.localtime(t)
    return f"at {clock(t)}" if then[:3] == time.localtime()[:3] else f"on {time.strftime('%B', then)} {then.tm_mday} at {clock(t)}"


# ------------------------------------------------------------------ how far


def look(d: dict[str, Any], now: float) -> dict[str, Any]:
    """Where the work stands at `now`, from Progress.data(): percent, seconds so far and left, the step and its number."""
    steps, r = d["steps"], d.get("round")
    done = sum(s["took"] for s in steps)
    left = sum(s["est"] for s in steps if s["state"] == "next")
    at = next((i for i, s in enumerate(steps) if s["state"] == "now"), None)
    if r and at is not None:
        e, est, f = max(now - r["at"], 0.0), r["est"], r.get("fraction") or 0.0
        if f > 0.02:  # the program says how far it is: believe it more the further it gets
            est = (1 - f) * est + f * (r["fraction_at"] - r["at"]) / f
        done += e
        left += max(est - e, (0.0 if f > 0.02 else 0.1) * e)
    ended = d.get("ended")
    pct = 100.0 if ended and d.get("ok") else min(max(100.0 * done / max(done + left, 1e-6), d.get("least", 0.0)), 99.0)
    shown = [i for i, s in enumerate(steps) if s["state"] != "skipped"]
    return {"percent": pct, "so_far_s": (ended or now) - d["began"], "left_s": 0.0 if ended else left, "ends_at": now + left, "of": len(shown),
            "number": shown.index(at) + 1 if at is not None else 0, "label": steps[at]["label"] if at is not None else "", "steps": steps, "text": d.get("text", "")}


def words(v: dict[str, Any]) -> str:
    """'43%, 12 min so far, about 16 min left, done around 4:15 PM'"""
    so_far, left = max(int(v["so_far_s"] / 60), 0), v["left_s"]
    return (f"{v['percent']:.0f}%, {f'{_short(so_far)} so far' if so_far else 'just started'}, "
            + ("less than a minute left" if left < 50 else f"about {_short(max(round(left / 60), 1))} left, done around {clock(v['ends_at'])}"))


class Progress:
    def __init__(self, steps: Iterable[Step], out: Callable[[str], None] = lambda s: None, file: Optional[Path] = None, now: Callable[[], float] = time.time,
                 watch: Optional[Callable[[dict], None]] = None):
        """out: gets every line of text. file: the state is kept there for a page in another process. watch: called with look() at every change."""
        self.steps, self.out, self.file, self.now, self.watch = list(steps), out, file, now, watch
        self.known = paces()
        self.pace = dict(self.known)
        self.began, self.ended, self.ok, self.least, self.text = now(), None, False, 0.0, ""
        self.part = ""  # added to the keys of the steps, when a model goes through the same ones twice
        self.round: Optional[dict[str, Any]] = None  # the part of the current step that runs now
        self._measured: dict[str, list[float]] = {}
        self._save()

    def __call__(self, text: str) -> None:
        self.text = text
        self.out(text)
        self._save()

    def _step(self, key: str) -> Optional[Step]:
        return next((s for s in self.steps if s.key == key + self.part), None)

    def _est(self, s: Step) -> float:
        return s.base_s * self.pace.get(s.pace, 1.0)

    def start(self, key: str, base_s: Optional[float] = None) -> None:
        """`key` begins now, or begins again: the same step over, with other settings. The step before it is finished."""
        s = self._step(key)
        if s is None:
            return
        self._finish(again=s.state == "now")
        i = self.steps.index(s)
        for x in self.steps[:i]:
            if x.state == "next":
                x.state = "skipped"
        if base_s is not None:
            s.base_s = base_s
        first, s.state = s.state != "now", "now"
        self.round = {"at": self.now(), "est": self._est(s), "base": s.base_s, "fraction": None, "fraction_at": None}
        if first and self._est(s) >= 5:
            v = look(self.data(), self.now())
            self.out(f"[{v['number']}/{v['of']}] {s.label} ({about(self._est(s))}). " + ("Just started, " if v["percent"] < 1 else f"{v['percent']:.0f}% done, ")
                     + (f"{about(v['left_s'])} left." if v["left_s"] >= 50 else "less than a minute left."))
        self._save()

    def again(self, key: str) -> None:
        """The work goes back to a step that was over, and the ones after it come once more. Only here does the bar go back."""
        s = self._step(key)
        if s is None:
            return
        self._finish()
        for x in self.steps[self.steps.index(s) + 1:]:
            x.state = "next" if x.state == "done" else x.state
        self.least = 0.0
        self.start(key)

    def size(self, key: str, base_s: float) -> None:
        """A later step turns out larger or smaller than thought."""
        s = self._step(key)
        if s is not None and s.state == "next":
            s.base_s = base_s
            self._save()

    def at(self, fraction: Optional[float] = None) -> None:
        """How much of the current round is done, where the program tells; None only marks that it is alive."""
        if self.round is not None and fraction is not None and fraction != self.round["fraction"]:
            self.round.update(fraction=min(max(float(fraction), 0.0), 1.0), fraction_at=self.now())
        self._save()

    def there(self) -> None:
        """What this round would work out is there already. It takes no time, and it says nothing about the pace of the computer."""
        if self.round is not None:
            self.round.update(est=0.0, base=0.0)
            self._save()

    def _finish(self, again: bool = False) -> None:
        s, r = next((x for x in self.steps if x.state == "now"), None), self.round
        if s is None or r is None:
            return
        took = self.now() - r["at"]
        s.took_s += took
        s.state = "now" if again else "done"
        if s.pace and r["base"] >= 5 and took >= 1:
            t = self._measured.setdefault(s.pace, [0.0, 0.0])
            t[0], t[1] = t[0] + took, t[1] + r["base"]
            old = self.pace.get(s.pace, 1.0)  # a short step says less about the long ones to come
            self.pace[s.pace] = min(max((took + SURE_S * old) / (r["base"] + SURE_S), FASTEST), SLOWEST)
        self.round = None

    def end(self, ok: bool = True) -> None:
        self._finish()
        self.ended, self.ok = self.now(), ok
        if ok:
            for s in self.steps:
                if s.state == "next":
                    s.state = "skipped"
            self._remember()
        self._save()

    def _remember(self) -> None:
        new = {k: a / b for k, (a, b) in self._measured.items() if b > 0}
        if not new:
            return
        try:
            home().mkdir(parents=True, exist_ok=True)
            write_text(home() / "pace.json", json.dumps({k: round(v, 3) for k, v in {**paces(), **new}.items()}))
        except OSError:
            pass  # the next estimate is then only as good as this one

    def data(self) -> dict[str, Any]:
        return {"began": self.began, "ended": self.ended, "ok": self.ok, "least": self.least, "text": self.text, "round": self.round,
                "steps": [{"key": s.key, "label": s.label, "state": s.state, "took": s.took_s, "est": self._est(s)} for s in self.steps]}

    def _save(self) -> None:
        v = look(self.data(), self.now())
        self.least = v["percent"]  # the bar does not go back by itself
        if self.watch is not None:
            self.watch(v)
        if self.file is None:
            return
        try:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.file.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data()), encoding="utf-8")
            os.replace(tmp, self.file)
        except OSError:
            pass  # the page is reading it just now; the next change writes it again


class _Quiet(Progress):
    """For code that was given a plain function, or none."""

    def __init__(self) -> None:
        super().__init__([])


def of(say: Any) -> Progress:
    """The Progress behind a `say` function; one that shows nothing when it is a plain function."""
    return say if isinstance(say, Progress) else _Quiet()


@contextmanager
def over(steps: Iterable[Step], say: Callable[[str], None]) -> Iterator[Progress]:
    """`with over(steps, say) as p:` the work, which tells `p` how far it is. The bar of a terminal follows it, and so does the step of a larger work that `say` is the Progress of. It ends as done
    only when nothing was raised."""
    p, ok = Progress(steps, say, watch=(lambda v: say.at(v["percent"] / 100)) if isinstance(say, Progress) else None), False
    if isinstance(say, Bar):
        say.follow(p)
    try:
        yield p
        ok = True
    finally:
        p.end(ok)


def read(file: Path) -> Optional[dict[str, Any]]:
    try:
        return look(json.loads(Path(file).read_text(encoding="utf-8")), time.time())
    except (OSError, ValueError, KeyError, TypeError):
        return None


# ------------------------------------------------------------------ in a terminal


class Bar:
    """`with Bar(sys.stdout) as bar:` a function that prints lines, with the progress bar kept under them. In a file or a pipe only the lines."""

    def __init__(self, stream=None):
        self.stream, self.lines, self.progress = stream, [], None
        self.live = bool(stream is not None and getattr(stream, "isatty", lambda: False)())
        self._lock, self._stop, self._drawn = threading.RLock(), threading.Event(), 0
        self._thread: Optional[threading.Thread] = None

    def follow(self, p: Progress) -> None:
        self.progress = p
        if self.live and self._thread is None:
            self._thread = threading.Thread(target=self._tick, daemon=True)
            self._thread.start()

    def __call__(self, text: str) -> None:
        self.lines.append(text)
        if self.stream is None:
            return
        with self._lock:
            self._clear()
            print(text, file=self.stream, flush=True)
            self._draw()

    def __enter__(self) -> "Bar":
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        with self._lock:
            self._clear()

    def _tick(self) -> None:
        while not self._stop.wait(1.0):
            with self._lock:
                self._draw()

    def _clear(self) -> None:
        if self._drawn:
            print("\r" + " " * self._drawn + "\r", end="", file=self.stream, flush=True)
            self._drawn = 0

    def _draw(self) -> None:
        if not self.live or self.progress is None or self.progress.ended or self._stop.is_set():
            return
        text = bar(look(self.progress.data(), self.progress.now()), shutil.get_terminal_size().columns - 1)
        print("\r" + text.ljust(self._drawn), end="", file=self.stream, flush=True)
        self._drawn = len(text)


def bar(v: dict[str, Any], width: int = 100) -> str:
    text = words(v)
    n = max(min(width - len(text) - 3, 30), 5)
    k = int(round(n * v["percent"] / 100))
    return f"[{'#' * k}{'-' * (n - k)}] {text}"[:max(width, 20)]


__all__ = ["Bar", "Progress", "Step", "about", "bar", "look", "of", "over", "paces", "read", "spent", "total", "words"]
