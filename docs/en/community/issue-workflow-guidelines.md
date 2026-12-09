# Issue Workflow Guidelines

This document defines the standard lifecycle for Issues in the Triton Ascend project — from creation through triage, active handling, and final closure. It establishes consistent label usage, owner assignment, and communication expectations to ensure smooth collaboration between contributors and maintainers.

## 1. Label Categories

### 1.1 Status Labels

These labels track where an issue stands in the workflow.

| Label           | Description                                                                                                                      |
|-----------------|----------------------------------------------------------------------------------------------------------------------------------|
| `triage review` | Newly filed or unseen issue awaiting initial assessment by a maintainer                                                          |
| `triaged`       | Assessment complete; type, priority, and module have been determined                                                             |
| `wait-feedback` | Blocked on an external dependency or awaiting a response. Any signed-in user adds it by commenting `/wait-feedback` at the start of an Issue comment. A later comment that does not start with `/wait-feedback` removes it |
| `tracking`      | Long-lived issue for ongoing or routine work (e.g., phased deprecation, upstream alignment)                                      |
| `resolved`      | Resolution has been provided (merged PR or non-code answer) and the issue may remain open briefly for confirmation before close  |
| `stale`         | Applied automatically to inactive `resolved` / `wait-feedback` issues as the final warning before auto-closure                   |
| `duplicated`    | A duplicate of an existing open issue or merged PR                                                                               |
| `invalid`       | The issue report is invalid, unclear, or not reproducible                                                                        |
| `wontfix`       | The issue will not be addressed; as this issue is out of scope, unviable, or intentionally ignored for the foreseeable future    |

### 1.2 Type Labels

These labels describe the nature of the issue.

| Label             | Description                                                                                      |
|-------------------|--------------------------------------------------------------------------------------------------|
| `feature request` | Request for new functionality                                                                    |
| `RFC`             | Request for Comments — significant architectural or design change requiring community discussion |
| `question`        | A general question; no code change may be required                                               |
| `documentation`   | Improvements or corrections to documentation                                                     |
| `installation`    | Issues related to setup and deployment                                                           |
| `performance`     | Performance regression, bottleneck, or optimization request                                      |
| `bug`             | Something is not working correctly or behaves unexpectedly                                       |

### 1.3 Priority Labels (Optional)

| Label    | Description                                                    |
|----------|----------------------------------------------------------------|
| `high`   | High priority; should be resolved in the current or next cycle |
| `medium` | Normal priority; handled in the regular development flow       |
| `low`    | Low priority; edge case or minor issue that can be deferred    |

### 1.4 Contribution Labels (Optional)

| Label              | Description                                                      |
|--------------------|------------------------------------------------------------------|
| `good first issue` | A well-scoped, low-complexity task suitable for new contributors |
| `help wanted`      | Community contributions are welcome and encouraged               |

## 2. Workflow

![Issue workflow from initial review through classification, tracking and closure](../figures/issue_label_workflow.png)

### Phase 1 — First Response

When an issue is first picked up by the on-call maintainer:

- If the initial assessment establishes the type, priority and module, apply `triaged` and the module label.
- If classification needs more investigation, apply `triage review` and route the issue to the appropriate maintainer.

### Phase 2 — Triage and Analysis

After a thorough review of the issue content:

- Verify and apply the appropriate **issue type** label (`bug`, `feature request`, `RFC`, `question`, `documentation`, `installation`, `performance`, etc.).
- Handle terminal states:
    - For duplicates, apply the `duplicated` label, provide an explanation and a link to the existing issue or PR. If there are no further questions, close the issue.
    - For invalid and wontfix reports, provide an explanation, apply the `invalid` or `wontfix` with `resolved` label, and close the issue. The issue creator can comment or request to reopen if they have further questions.
- Once an issue marked `triage review` has been assessed and classified, replace that label with `triaged`.
- Optionally apply a **priority** label (`high`, `medium`, or `low`).
- If community contributions are welcome, apply `help wanted`. For well-scoped beginner-friendly tasks, also apply `good first issue`.

### Phase 3 — Closure

After triage, the issue moves into tracking and implementation:

- Keep the issue in progress until it is resolved through a merged PR or another confirmed resolution path.
- For work that spans multiple releases or is handled incrementally (e.g., API deprecation, upstream alignment), apply `tracking` so maintainers can mark progress without closing the issue prematurely. Issues that only carry `tracking` (without `resolved` or `wait-feedback`) are not auto-staled.
- Once a resolution is ready, apply `resolved` (optionally keep the issue open briefly for confirmation), ideally with a reference to the merged PR or a short explanation. Close manually after confirmation, or let automation close it.
- When the issue is blocked on the reporter or an external party, add `wait-feedback`. Any signed-in user can do this by commenting `/wait-feedback` at the start of the Issue; maintainers can also apply the label by hand. That command comment leaves the label in place. A later comment that does not start with `/wait-feedback` removes it.
- **Automatic `stale` (issues):** only open issues labeled `resolved` or `wait-feedback` with **7 days** of inactivity are marked `stale`. After another **14 days** without activity they are closed. Other open issues are not auto-staled by this policy. A comment that does not start with `/wait-feedback` removes `wait-feedback` immediately. On the next stale run, an update also removes `stale` and the matching `resolved` or `wait-feedback` label.
- **Automatic `stale` (PRs):** unchanged — PRs are marked `stale` after **45 days** of inactivity and closed after another **14 days** (`P0` and `WIP` are exempt).
