#!/usr/bin/env python3
"""Public stateless Critic CLI. Only the explicit run verb launches providers."""
import sys
from pathlib import Path

if sys.version_info < (3, 11):
    sys.exit("critic.py needs Python 3.11 or newer; this is " + sys.version.split()[0])

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime.cli import main as cli_main


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["report"]:
        from runtime.report import main as report_main
        return report_main(args[1:])
    if args[:1] and args[0] in ("bench", "eco-bench", "preset", "decision-native", "host"):
        print(f"critic.py: '{args[0]}' is not part of this plugin", file=sys.stderr)
        return 2
    if args[:1] == ["budget"]:
        from runtime.budget import main as budget_main
        return budget_main(args[1:])
    if args[:1] == ["fable-log"]:
        from runtime.fable_log import main as fable_log_main
        return fable_log_main(args[1:])
    if args[:1] == ["close"]:
        from runtime.recheck import main as close_main
        return close_main(args[1:])
    if args[:1] == ["pr-table"]:
        from runtime.pr_table import main as pr_table_main
        return pr_table_main(args[1:])
    return cli_main(args)


if __name__ == "__main__":
    sys.exit(main())
