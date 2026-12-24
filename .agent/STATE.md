STATUS: IN_PROGRESS

## Current State
- **Phase:** Bootstrap -> Phase 1 (Runtime & Memory Foundation: `xla-runtime`)
- **Active Git SHA:** pending bootstrap commit
- **Hardware:** probing via Profile-SubAgent
- **no_improve_streak:** 0

## Best Verified Metrics
- None yet (pre-Phase 1)

## Immediate Next Task
1. Complete hardware & toolchain probe.
2. Scaffold Cargo workspace (`xla-ir`, `xla-runtime`, `xla-codegen`, `xla-cpu-ref`, `xla-bench`) and implement Phase 1 (`xla-runtime`) via `Codegen-SubAgent`.
3. Verify Phase 1 via `Verify-SubAgent`, commit, and rotate thread.
