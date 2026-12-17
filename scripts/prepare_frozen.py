"""Make a separate pose-stripped copy of a native HTCE memory bank."""
import argparse
import json
from pathlib import Path


def strip_poses(value):
    if isinstance(value, list):
        return [strip_poses(item) for item in value]
    if isinstance(value, dict):
        return {key: None if key in ("position", "rotation") else strip_poses(item)
                for key, item in value.items()}
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    bank = json.loads(args.source.read_text(encoding="utf-8"))
    if not bank.get("rooms") or "room_edges" not in bank:
        parser.error("Expected an HTCE snapshot with rooms and room_edges.")
    args.directory.mkdir(parents=True, exist_ok=True)
    target = args.directory / "hm3dv1_frozen_source.json"
    if target.exists():
        parser.error(f"Refusing to overwrite {target}")
    with target.open("x", encoding="utf-8") as stream:
        json.dump(strip_poses(bank), stream, ensure_ascii=False)
    print(target)


if __name__ == "__main__":
    main()
