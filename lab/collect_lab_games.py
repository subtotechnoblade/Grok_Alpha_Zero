"""Move the lab PCs' finished games out of the shared OneDrive folder into one local folder, gzip-compressed.

python collect_lab_games.py [--shared <shared folder>] [--dest <local folder>] [--every 60] [--once]

Every --every seconds, each finished <shared>/<PC run>/shard_NNNNN.h5 is rewritten as
<dest>/<PC run>_shard_NNNNN.h5 with every dataset gzip-compressed (attributes kept, readable by h5py as before),
checked to hold the same games, and only then deleted from the shared folder. Files still uploading
(.partial, or locked by OneDrive) are left for the next pass."""
import argparse
import os
import time
from datetime import datetime
from pathlib import Path

import h5py as h5

SHARED = Path.home() / "OneDrive - Seneca" / "gomoku"
DEST = Path(__file__).resolve().parents[1] / "tmp" / "lab_games"


def compress(src_path, dest_path):
    staged = dest_path.with_name(dest_path.name + ".partial")
    with h5.File(src_path, "r") as src, h5.File(staged, "w", libver="latest") as dst:
        dst.attrs.update(dict(src.attrs))
        for key, item in src.items():
            data = item[...]
            if data.ndim == 0 or data.size < 64:
                dst.create_dataset(key, data=data, maxshape=item.maxshape)
            else:
                dst.create_dataset(key, data=data, maxshape=item.maxshape, compression="gzip", compression_opts=4,
                                   shuffle=True)
            dst[key].attrs.update(dict(item.attrs))
        games = int(src["game_stats"][2])
    with h5.File(staged, "r") as check:
        assert int(check["game_stats"][2]) == games and len(check) >= 1
    os.replace(staged, dest_path)
    return games


def collect(shared, dest):
    moved = games = before = after = 0
    for shard in sorted(shared.glob("*/shard_*.h5")):
        target = dest / f"{shard.parent.name}_{shard.name}"
        try:
            size = shard.stat().st_size
            if not target.exists():
                games += compress(shard, target)
            shard.unlink()
        except (OSError, AssertionError) as error:
            print(f"  skipped {shard.parent.name}/{shard.name} for now: {str(error).splitlines()[0][:100]}", flush=True)
            continue
        moved += 1
        before += size
        after += target.stat().st_size
    return moved, games, before, after


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shared", type=Path, default=SHARED)
    parser.add_argument("--dest", type=Path, default=DEST)
    parser.add_argument("--every", type=float, default=60)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    print(f"collecting {args.shared}\\*\\shard_*.h5 -> {args.dest}", flush=True)
    while True:
        moved, games, before, after = collect(args.shared, args.dest)
        if moved:
            total = len(list(args.dest.glob("*.h5")))
            print(f"{datetime.now():%H:%M:%S} moved {moved} shards ({games} games), {before / 2 ** 20:.1f} MB -> "
                  f"{after / 2 ** 20:.1f} MB | {total} shards in {args.dest}", flush=True)
        if args.once:
            break
        time.sleep(args.every)


if __name__ == "__main__":
    main()
