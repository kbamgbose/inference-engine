---
name: socratic-engineering
description: Guide feature work in this inference-engine learning project through collaborative design, bounded implementation, deep code study, validation, independent Socratic assessment, and publication. Use when planning, building, explaining, or assessing an engine milestone.
---

# Socratic engineering cycle

Apply this cycle to each feature or coherent milestone. Keep its stage and the
remaining small steps visible in the project plan. The user's explicit pace and
scope control take precedence: explain before coding, implement only the agreed
step, and do not treat a milestone list as authorization for the whole milestone.
If earlier work predates this cycle, record what evidence exists and what is
missing; do not retroactively declare a stage complete.

1. **Design the feature — work collaboratively with AI.** Establish the user
   problem, observable behavior, constraints, invariants, failure modes, and
   alternatives. Connect the toy design to production scale. Agree on the next
   bounded implementation step and its acceptance criteria before writing code.
2. **Build the feature — use coding agents aggressively where useful.** Execute
   the agreed step. Delegate independent, well-scoped coding or review work to
   agents when available and useful, with one owner integrating and explaining
   the result. Parallel work must not enlarge the agreed scope or skip the
   user's explanation-before-code requirement. Describe changed files,
   important logic, assumptions, and remaining work after each change.
3. **Understand the implementation.** Walk through the algorithm, state
   transitions, tensor shapes, numerical behavior, data movement, bottlenecks,
   and operational trade-offs using the actual code. Invite questions and
   resolve confusion before claiming understanding. Give an ordered codebase
   reading list with what to inspect in each file.
4. **Benchmark and validate.** Establish correctness against an independent
   oracle or invariant, then measure with a reproducible workload and stated
   hardware/software configuration. Separate estimates from measurements and
   local latency from system throughput. Record limitations and regressions;
   do not claim production performance from toy or single-request tests.
5. **Socratic assessment.** Give the learner a fresh scenario or code change to
   reason through without an answer, hints, or agent assistance first. Ask for
   predictions, calculations, failure analysis, and design trade-offs. After
   their independent attempt, probe reasoning and provide specific feedback.
   Revisit weak areas and reassess. Passing tests or following an explanation
   is not evidence of independent mastery.
6. **Publish and move on.** Once the learner can independently explain the
   mechanism, defend trade-offs, predict failure/performance behavior, and
   interpret benchmark evidence at a hiring-relevant level, preserve the
   smallest useful code, test, benchmark, or documentation artifact. Publish
   only to the destination and extent the user authorizes; then move on.

This is a solo-owned repository. When publishing is authorized, a normal
commit and direct push is the default. Do not propose or require a pull request
as a milestone gate, create a new Markdown file solely for closeout, or add a
review ceremony when there is no external reviewer. Use a pull request when the
user explicitly asks for one or when contributing to an external repository.
An earlier plan's PR wording is not a standing requirement: check the current
branch and merged state before acting, and do not reopen completed work.

Treat stage completion as evidence-based, not a ceremonial checkbox. Some
understanding and validation happen during building, but do not skip the
dedicated study, benchmark, or assessment gates. Report the current stage,
completed evidence, next small step, and remaining stages. If the plan changes,
state exactly what changed and why.
