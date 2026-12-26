"""promptshield prepare | baseline | train | evaluate | predict"""
import argparse
import sys


def main(argv=None):
    p = argparse.ArgumentParser(prog="promptshield")
    p.add_subparsers(dest="command", required=True)
    p.parse_args(argv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
