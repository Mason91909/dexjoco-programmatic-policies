# Contributing

For a new controller, specify the known task assumptions, calibration, demonstration selection budget and all observations it consumes. Keep simulator access in `zero_setup/sim.py`. A task generator should request wrist images explicitly and return one absolute command per step. Add synthetic tests covering malformed inputs, ambiguous perception and loss of visibility.

For a result, include the commit, environment setup, template source, seeds, renderer and complete trial counts. Show failures. If the movement can satisfy the simulator without performing the intended operation, report a separate event metric. Reserve fresh seeds for new designs. The published seeds are now public development information.

Run `bash scripts/check.sh` after installing `.[dev,data]`. To report a regression, include the task, mode, seed, first failing command and a minimal sanitized record. Keep private paths, credentials, model archives, raw demonstrations and generated run directories out of commits.
