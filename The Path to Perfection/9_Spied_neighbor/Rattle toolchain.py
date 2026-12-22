# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0

"""The Rattle toolchain."""

module(name = "rattle")

# For the tests that call C.
bazel_dep(name = "rules_cc", version = "0.2.18")

bazel_dep(name = "rules_rust", version = "0.74.0")

# These hold what rules_rust loads to the versions that we test with.
bazel_dep(name = "bazel_skylib", version = "1.9.0")
bazel_dep(name = "platforms", version = "1.1.0")
bazel_dep(name = "rules_shell", version = "0.8.0")

# The compiler that antt's rust-toolchain.toml names.
rust = use_extension("@rules_rust//rust:extensions.bzl", "rust")
rust.toolchain(
    edition = "2024",
    # Bazel may pick gold, which the toolchain warns against.
    extra_exec_rustc_flags = ["-Clink-arg=-fuse-ld=bfd"],
    # antt overflows its stack if it isn't optimized, and its cache tells builds apart by their ids.
    extra_rustc_flags = [
        "-Copt-level=3",
        "-Clink-arg=-fuse-ld=bfd",
        "-Clink-arg=-Wl,--build-id=sha1",
    ],
    rustfmt_version = "nightly/2026-08-15",
    sha256s = {
        "2026-08-15/cargo-nightly-aarch64-unknown-linux-gnu.tar.gz": "645290692749fd9b09ea5c6be3075a...
        "2026-08-15/cargo-nightly-x86_64-unknown-linux-gnu.tar.gz": "a00f701da31271c4fd1e1f1beb4a5b1...
        "2026-08-15/clippy-nightly-aarch64-unknown-linux-gnu.tar.gz": "ce51f8595dd5c1d402d186584c290...
        "2026-08-15/clippy-nightly-x86_64-unknown-linux-gnu.tar.gz": "6030fa0c01ab0f6eb45d3be500f156...
        "2026-08-15/llvm-tools-nightly-aarch64-unknown-linux-gnu.tar.gz": "cf71f7b0439fbc0a305107539...
        "2026-08-15/llvm-tools-nightly-x86_64-unknown-linux-gnu.tar.gz": "de1ee71ba3231e13685acab396...
        "2026-08-15/rust-std-nightly-aarch64-unknown-linux-gnu.tar.gz": "75bb229b7896438603e839d9b18...
        "2026-08-15/rust-std-nightly-x86_64-unknown-linux-gnu.tar.gz": "a35feec0624e680018e80408fd5d...
        "2026-08-15/rustc-nightly-aarch64-unknown-linux-gnu.tar.gz": "f9d1897643a7cf35925aaa13458d0a...
        "2026-08-15/rustc-nightly-x86_64-unknown-linux-gnu.tar.gz": "c55dd47911d44fb0f14f4aafcbfed83...
        "2026-08-15/rustfmt-nightly-aarch64-unknown-linux-gnu.tar.gz": "e46cd8512528e4f30b6488e3f58b...
        "2026-08-15/rustfmt-nightly-x86_64-unknown-linux-gnu.tar.gz": "1a8b006754f0966fe3c7a7173f5a2...
    },
    urls = ["https://static.rust-lang.org/dist/{}.tar.gz"],
    versions = ["nightly/2026-08-15"],
)
use_repo(rust, "rust_toolchains")

# rules_rust reads only the root module's settings, so another root picks the compiler itself.
register_toolchains(
    "@rust_toolchains//:all",
    dev_dependency = True,
)

antt_src = use_repo_rule("//bazel:antt_src.bzl", "antt_src")

antt_src(name = "antt_src")

call_table = use_repo_rule("//logic/linux/table:call_table.bzl", "call_table")

call_table(name = "call_table")

x86_model = use_repo_rule("//compiler/backend/refinement/model/source:x86_model.bzl", "x86_model")

x86_model(name = "x86_model")
