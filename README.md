# OpenCompositor

Two early, work-in-progress Rust projects developed together:

- **OpenCompositor** (`compositor/`, with its headless core in `compositor-core/`): a node-based compositor for image sequences such as EXR renders.
- **OpenNG** (`open-ng/`): a node-editor library, usable on its own, natively and in the browser. See [open-ng/README.md](open-ng/README.md).

## Status

- **Nodes:** Reader and Writer; Exposure, Saturation, Grade, Premult and Unpremult; Merge and Blur; TimeOffset and FrameHold. With undo, viewer slots and a parameters panel.
- **Projects:** saved as native USD.
- **Files:** EXR and PNG stills and numbered sequences, with a frame range, offset and reload.
- **Time:** a timebar, playback forwards and backwards in real time or every frame, looping and scrubbing, from a viewer cache of reduced copies.
- **Animation:** numeric parameters animate by USD time samples, read as other USD tools read them. Each has a key button in the panel, the timebar shows the keys of the panel's node, and Alt+Left and Alt+Right go between them.
- **Evaluation:** on the GPU or the CPU (at the widest SIMD level the machine has), off the GUI thread. Everything but the window lives in `opencompositor-core`, which runs headless without Qt.
- **Rendering:** a project's Writers render to numbered half-float EXR sequences, from File › Render with progress and Cancel, or headless with `--render`, on the GPU or the CPU.

## Goals

OpenCompositor aims for a Nuke-style node workflow with fast interactive feedback, GPU and CPU execution, OpenColorIO color management, Python automation, headless rendering, USD scenes, and OpenFX plugins. It is also exploring the application of USD for composable and reusable compositing workflows.

OpenNG aims to be a fast, programmable node editor for applications that own their graph data, running natively and in the browser.

## Building

On NixOS, or anywhere with Nix, `flake.nix` supplies everything below: `nix develop`, or `direnv allow` once, then the same Cargo commands.

Everything but the window builds with Cargo:

```sh
cargo build --workspace --exclude opencompositor
cargo test --workspace --exclude opencompositor
```

The window, `compositor/`, needs Qt 6 with its private headers. Arch's `qt6-base` and `qt6-wayland` have them; elsewhere, install Qt with [aqtinstall](https://github.com/miurahr/aqtinstall) and set `QMAKE` to its `qmake`.

```sh
cargo build --workspace
cargo run -p opencompositor
cargo run -p opencompositor -- shot.usda   # opens a project file
cargo run --release -p opencompositor -- --render shot.usda [--frames FIRST-LAST] [--writer NAME]...   # renders its Writers without a window
cargo test --workspace
```

The window must run against the Qt it was built with, and refuses to start otherwise. It draws with Vulkan; `WGPU_BACKEND` chooses another backend, and `WGPU_ADAPTER_NAME` or `WGPU_POWER_PREF` another GPU. `--cpu` evaluates, and renders, on the CPU.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.
