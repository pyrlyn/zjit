---
title: Status
release_status: stable
release_tag: v0.4.0
tags:
  - status
---

# Status

Latest stable release: [zjit 0.4.0](https://github.com/pyrlyn/zjit/releases/tag/v0.4.0) (December 2, 2026).
The release has no binary assets; build it from the tagged source with Zig 0.17.0.

## Installation

### Zig package

```sh
zig fetch --save git+https://github.com/pyrlyn/zjit#v0.4.0
```

```zig
// build.zig.zon: .dependencies = .{ .zjit = .{ .url = "git+https://github.com/pyrlyn/zjit#v0.4.0", .hash = "..." } }
const zjit = b.dependency("zjit", .{ .target = target, .optimize = optimize, .bc2jit = false });
exe.root_module.addImport("pyrlyn_jit", zjit.module("pyrlyn_jit"));
```

### C/C++ library

```sh
git clone --branch v0.4.0 --depth 1 https://github.com/pyrlyn/zjit.git
cd zjit
zig build install -Doptimize=ReleaseFast --prefix /opt/zjit
# lib/libpyrlyn-jit.a, lib/libpyrlyn-jit.{dylib,so}, include/pyrlyn_jit.h, include/pyrlyn_jit.hpp,
# lib/pkgconfig/pyrlyn-jit.pc
```

CMake (`add_subdirectory`, FetchContent, CPM, `find_package`) and pkg-config usage:
[Building](BUILDING.md#using-from-cc-install-pkg-config-cmake-cpm). Use `GIT_TAG v0.4.0` instead of
`main` to pin the release.
