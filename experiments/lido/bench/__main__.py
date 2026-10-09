# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""`python -m experiments.lido.bench <subcommand>`: the benchmark CLI (`cli.main`)."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
