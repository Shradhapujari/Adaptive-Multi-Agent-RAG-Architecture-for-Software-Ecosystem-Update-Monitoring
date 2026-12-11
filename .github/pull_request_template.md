<!--
Title: <component>: <what changed>
  component = feedback-loop | guardrails | agents/<name> | fixes | edits
  e.g. "guardrails: reject 'not safe to update' under a Patch-now verdict"
-->

## Component
<!-- feedback-loop, guardrails, agents/<name>, fixes or edits. Name the files or functions touched. -->

## Focus
<!-- Tick the one this change is mainly for. -->
- [ ] Answer accuracy
- [ ] Efficiency
- [ ] Reliability

## Problem
<!-- What was wrong or missing, with one concrete example (question asked, what the app did). -->

## Commits and their goals
<!-- One line per commit: short sha, title, the single goal that commit meets. -->
- `sha` title: goal

## How this serves the project goals
<!--
Project goals: answer the software question asked, correctly and with cited sources;
give a safe-to-update verdict only when the evidence supports it; stay fast and
dependable on a local 8B model.
Say which goal this moves and how.
-->

## Checks
- [ ] Full test suite passes (count: )
- [ ] No keys in the diff; `.streamlit/secrets.toml` still ignored
