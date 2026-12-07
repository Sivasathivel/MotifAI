# Linux compatibility spike (temporary)

Answers two questions: does MotifAI work on common Linux distributions, and can
vector search work on Alpine (musl)? Remove or fold into `ci.yml` once decided.

## Run

- **GitHub:** push a branch named `spike/linux-compat...`.
- **Locally, with Docker:**

  ```bash
  docker run --rm -v "$PWD":/src:ro debian:12 sh /src/ci/linux/run.sh
  docker run --rm -v "$PWD":/src:ro alpine:3.23 sh /src/ci/linux/run.sh
  ```

## Reading the results

- **glibc distributions:** a pass means a normal `pip install` worked and the tests passed.
- **Alpine:** the job first records whether a normal install works (expected: no),
  then uses a **workaround**: `onnxruntime` from Alpine's package repository
  (3.23 or newer) and `sqlite-vec` compiled from its source release. A pass shows
  the components work together. It does **not** show that `pip install motif-ai`
  works on Alpine.
- The workaround uses Alpine's own Python. It does not cover the `python:*-alpine`
  images, whose Python cannot see packages installed with `apk`.
