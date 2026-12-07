"""Kept so `python -m src.data.prepare_road_mix` still works: the road dataset of src/data/prepare_mix.py."""
import sys

from .prepare_mix import class_mask, parse_ids, main as _main      # noqa: F401  (names the tests import)


def main(argv=None):
    _main(["--cls", "road", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    main()
