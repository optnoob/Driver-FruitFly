# CLAUDE.md

This is the authoritative control surface for all coding agents operating in this repository. Follow these rules at all times.

## 1. Agent Workflow
1. **Read Core Documentation:** Always review architectural and contributing guidelines before making structural changes.
2. **Plan Before Execution:** For non-trivial changes, draft an execution plan in the project's planning directory or scratchpad.
3. **Smallest Coherent Change:** Implement the smallest functional change possible. Do not bundle unrelated refactors.
4. **Test & Validate:** Run local linters, type checkers, and test suites before finalizing any implementation.
5. **Update Documentation:** Update relevant documentation (features, architecture, README) in the *same commit/PR* as the code changes.
6. **No Drive-by Improvements:** Only change files directly relevant to the current task.
7. **Clean up:** Move completed execution plans to an archive or mark them as done.

## 2. Quality Expectations
- **DRY (Don't Repeat Yourself):** Do not duplicate logic, types, or constants. Extract shared code only when it is used in 2 or more places.
- **File Size limits:** Keep files under 500 lines. If a file grows larger, thoughtfully refactor and split the logic.
- **Strict Typing:** No implicit type assumptions. Use explicit types, interfaces, or strictly typed data models for all variables and function signatures.
- **Logging:** Use structured logging (e.g., JSON loggers). No bare `print()` or `console.log()` statements in production code.
- **Testing:** Tests must be added or updated for every behavioral change.
- **Boring Technology:** Prefer standard, composable libraries and established language features over clever abstractions or complex metaprogramming.

## 3. Universal Architectural Principles
- **Strict Layering:** Maintain clear boundaries (e.g., types -> data/repo -> business logic -> routing/API). No backward imports across layers.
- **Boundary Validation:** All external request/response data must be validated at the system boundary.
- **Isolation of Dependencies:** Wrap all external APIs, SDKs, and database clients in dedicated adapters or repository layers. Do not leak SDK-specific code into business logic.
- **Statelessness:** No shared mutable state across architectural layers.
- **Separation of Concerns:** Do not place business logic in routing handlers, controllers, or UI components.
- If user left annotation for code, you continue keeping a new annotation. This is for the benefit of user reading codes 

## 4. Diff & Documentation Discipline
Documentation rot destroys agent reliability. Always update documentation alongside code changes. 

| Change Type | Expected Action |
|-------------|-----------------|
| Feature logic, inputs, outputs | Update feature documentation |
| System layout, dependencies | Update architectural overviews |
| Setup, scope, environment vars | Update `README.md` |
| Security or Permissions | Update security documentation |
| Active execution plans | Check off completed steps, create new steps |

## 5. When Unsure
- Prefer small pull requests over large architectural shifts.
- Never bypass lint, type, or formatting rules without explicit instruction from the user.
- Ask for clarification before making destructive, irreversible changes, or deleting significant amounts of code.
- If documentation and implementation conflict, assume the implementation is the current reality, but update the documentation to match in your current PR.

## 6. Running Environment
- To compile python, refer to @suggested_py_env.md py location.