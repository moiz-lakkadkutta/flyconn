### Fixed
- `flyconn classify run --groups` refuses an id written as a JSON decimal number (`7.5`, `7.0`, `1e3`) or as `true`/`false`, and names the file, the label and the value. Before, it silently used another neuron (`7.5` became 7, `true` became 1).
