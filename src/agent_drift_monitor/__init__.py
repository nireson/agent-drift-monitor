"""agent-drift-monitor: flag Claude Code agents that drift, loop, or get stuck."""

__version__ = "0.1.0"

import logging as _logging

# Library code logs; applications (the CLI) decide where logs go.
_logging.getLogger(__name__).addHandler(_logging.NullHandler())
