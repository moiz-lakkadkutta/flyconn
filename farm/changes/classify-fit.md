### Fixed
- `flyconn classify run` checks before the long run that the inputs fit the datasets: ids or a `--type` that the query dataset does not have, a neuron in two groups, and groups without a single reference neuron each give one plain line and exit code 1. Groups with only some unknown ids still run with the warning.
