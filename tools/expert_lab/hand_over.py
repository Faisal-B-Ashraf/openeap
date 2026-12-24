"""Let the workers of a round end with the dam they are at, so that others with newer code can take over.

    python hand_over.py <old claims folder> <new claims folder>

It takes the lock of every dam that no old worker is at and keeps it, so they find nothing more to do. A dam that one of them is still at gets locked for the new workers until it is finished.
LAB_CLAIMS tells the new ones their folder. It ends by itself after the last old worker.
"""
import fcntl
import sys
import time
from pathlib import Path

import lab


def lock(folder: Path, name: str):
    f = open(folder / name, "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except BlockingIOError:
        f.close()
        return None


def main(old: Path, new: Path) -> None:
    new.mkdir(parents=True, exist_ok=True)
    names = [f"{k}_{kind}" for k in lab.dams() for kind in ("2d", "1d")]
    ours, theirs = {}, {}
    for n in names:
        ours[n] = lock(old, n)
        if ours[n] is None:
            theirs[n] = lock(new, n)
    print("still at work:", ", ".join(theirs), flush=True)
    while theirs:
        time.sleep(10)
        for n in list(theirs):
            ours[n] = lock(old, n)
            if ours[n]:  # its worker has let go of it
                mine = theirs.pop(n)
                if mine:
                    mine.close()
                print(time.strftime("%H:%M:%S"), n, "is finished", flush=True)
    time.sleep(300)  # until each old worker has looked through the list once more and ended


if __name__ == "__main__":
    main(*(Path(x) for x in sys.argv[1:3]))
