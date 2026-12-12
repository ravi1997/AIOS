# AIOS development environment: the same toolchain CI uses.
#   docker build -t aios-dev .
#   docker run --rm -it -v "$PWD":/work -w /work aios-dev
FROM ubuntu:24.04

ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git \
        cmake ninja-build \
        g++-14 \
        clang-19 clang-format-19 clang-tidy-19 libclang-rt-19-dev \
        doctest-dev \
        gdb qemu-system-x86 xorriso \
    && rm -rf /var/lib/apt/lists/*

# Unversioned names for editors and ad-hoc use.
RUN update-alternatives --install /usr/bin/clang-format clang-format /usr/bin/clang-format-19 100 \
 && update-alternatives --install /usr/bin/clang-tidy clang-tidy /usr/bin/clang-tidy-19 100 \
 && update-alternatives --install /usr/bin/run-clang-tidy run-clang-tidy /usr/bin/run-clang-tidy-19 100

RUN useradd --create-home --shell /bin/bash dev
USER dev
WORKDIR /work

CMD ["bash"]
