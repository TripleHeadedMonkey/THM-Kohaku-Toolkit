# Local training components

Place reviewed, trusted components in `optimizers/`, `schedulers/`,
`timesteps/`, `weightings/`, `losses/`, `captions/`, `datasets/`, `planners/`, `masks/`, `conditioning/`, `updates/`, `adapters/`, or `full_weights/` here (one `custom_<id>` folder each). Each needs `component.json` and
`implementation.py`. Refresh the editor to discover them. See
[the extension guide](../docs/CUSTOM_COMPONENTS.md).

Only install code you trust to run on your machine. Discovery reads metadata
without executing the Python implementation. Custom local files are ignored
by Git so they don't accidentally become part of the Toolkit repository.
