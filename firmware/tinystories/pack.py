"""Pack the published TinyStories 260K checkpoint and a user prompt for RV64."""
import argparse
import hashlib
import io
from pathlib import Path
import struct


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{path}: expected the original karpathy/tinyllamas stories260K file")
    return data


def encode(prompt, pieces):
    # The byte fallbacks occupy IDs 3..258. Greedily merge adjacent pieces
    # according to the scores of the supplied 512-piece vocabulary.
    vocab = {text: (score, i) for i, (score, text) in enumerate(pieces) if i >= 259}
    ids = []
    for c in (" " + prompt if prompt else ""):
        raw = c.encode()
        if raw in vocab:
            ids.append(vocab[raw][1])
        else:
            ids.extend(b + 3 for b in raw)
    while True:
        candidates = ((vocab.get(pieces[a][1] + pieces[b][1]), i)
                      for i, (a, b) in enumerate(zip(ids, ids[1:])))
        best = max(((entry[0], -i, entry[1]) for entry, i in candidates if entry), default=None)
        if best is None:
            return ids
        _, neg, token = best
        ids[-neg:2-neg] = [token]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--tokens", type=int, default=48)
    args = parser.parse_args()
    weights = checked(args.checkpoint, "b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696")
    tok = io.BytesIO(checked(args.tokenizer, "037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312"))
    tok.read(4)
    table = bytearray()
    pieces = []
    for i in range(512):
        score, length = struct.unpack("<fi", tok.read(8))
        piece = tok.read(length)
        pieces.append((score, piece))
        if 3 <= i <= 258:
            piece = bytes([i-3])
        table.extend(struct.pack("<B7s", len(piece), piece))
    if len(args.prompt.encode()) > 512 or not args.prompt.isprintable():
        parser.error("use a printable prompt of at most 512 bytes")
    ids = encode(args.prompt, pieces)
    if args.tokens < 1 or len(ids) + args.tokens > 512:
        parser.error("prompt and generation must fit the 512-token context")
    control = struct.pack("<HH", len(ids), args.tokens)
    prompt = struct.pack(f"<{len(ids)}H", *ids)
    # Fixed-size prompt area keeps offsets and firmware identical for all prompts.
    notice = Path(__file__).with_name("LICENSE-tinyllamas.txt").read_bytes()
    args.output.write_bytes(weights[28:] + table + control + prompt.ljust(1024, b"\0") + notice)


if __name__ == "__main__":
    main()
