"""Download Google Speech Commands v0.02 and keep only what the KWS classifier needs.

Usage (from final/):
    uv run tools/get_speech_commands.py                    # download (~2.3 GB stream) + extract
    uv run tools/get_speech_commands.py --tar D:/speech_commands_v0.02.tar.gz   # already downloaded

The archive is read as a stream and only these files are written to
data/speech_commands/: all "six" and "seven" clips, up to --per-word clips of every
other word (for the "other" class) and the _background_noise_ recordings. The full
archive is never stored, so ~0.6 GB of disk is enough.
Dataset: Warden 2018, "Speech Commands: A Dataset for Limited-Vocabulary Speech
Recognition", CC BY 4.0 (huggingface.co/datasets/google/speech_commands, v0.02)."""
import argparse, os, sys, tarfile, time, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "speech_commands")
URL = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
TARGETS = ("six", "seven")


class Progress:
    """File-like wrapper that prints download progress."""
    def __init__(self, f, total):
        self.f, self.total, self.n, self.t0, self.last = f, total, 0, time.time(), 0

    def read(self, size=-1):
        b = self.f.read(size)
        self.n += len(b)
        if time.time() - self.last > 2:
            self.last = time.time()
            mb = self.n / 1e6
            rate = mb / max(self.last - self.t0, 1e-6)
            tot = f"/{self.total / 1e6:.0f}" if self.total else ""
            print(f"\r  {mb:7.0f}{tot} MB  {rate:5.1f} MB/s", end="", flush=True)
        return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", default=None, help="use a local .tar.gz instead of downloading")
    ap.add_argument("--url", default=URL)
    ap.add_argument("--per-word", type=int, default=600, help="max clips of each non-target word")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    if args.tar:
        src = Progress(open(args.tar, "rb"), os.path.getsize(args.tar))
    else:
        print(f"downloading {args.url}")
        resp = urllib.request.urlopen(args.url)
        src = Progress(resp, int(resp.headers.get("Content-Length", 0)))

    counts = {}
    with tarfile.open(fileobj=src, mode="r|gz") as tar:
        for m in tar:
            name = m.name[2:] if m.name.startswith("./") else m.name
            if not m.isfile():
                continue
            parts = name.split("/")
            if len(parts) == 1:                     # LICENSE, README, *_list.txt
                if name.endswith(".txt") or name == "LICENSE":
                    data = tar.extractfile(m).read()
                    open(os.path.join(OUT, name), "wb").write(data)
                continue
            word = parts[0]
            if word != "_background_noise_" and word not in TARGETS:
                if counts.get(word, 0) >= args.per_word:
                    continue
            if not name.endswith(".wav"):
                continue
            os.makedirs(os.path.join(OUT, word), exist_ok=True)
            data = tar.extractfile(m).read()
            open(os.path.join(OUT, name), "wb").write(data)
            counts[word] = counts.get(word, 0) + 1
    print()
    for w in sorted(counts):
        print(f"  {w:20s} {counts[w]:5d}")
    if not all(counts.get(t, 0) for t in TARGETS):
        sys.exit("six / seven missing -> wrong archive?")
    print(f"saved to {OUT}\nnext: uv run tools/train_kws.py")


if __name__ == "__main__":
    main()
