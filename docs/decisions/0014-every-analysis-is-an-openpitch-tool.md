# 0014: Every analysis is an OpenPitch tool, with no hosted service needed

- Status: accepted
- Date: 2026-11-25

## Context
OpenPitch is meant as an open alternative to sports video systems that need a
subscription ([overview.md](../design/overview.md)). During development many results
were first worked out with throwaway scripts: the offset between two cameras, the angle
between them, how far a tripod drifted, how two detection runs differ, which settings
a recording was made with. A result that only exists because a developer, or an AI
assistant, ran such a script cannot be reproduced by the coaches and clubs who use
OpenPitch.

## Decision
- Every computation the workflow needs ships as an OpenPitch command (core function
  plus CLI, and in Studio where coaches need it): measuring, comparing, summarizing and
  checking footage, not only the main pipeline.
- OpenPitch runs fully on the user's own machines. It never calls a hosted AI model or
  any other online service to analyze footage. Models run locally; their weights are
  downloaded once (0007) or trained locally (0013).
- Where a step needs a person's judgement (is the seam clean, is that a ball), OpenPitch
  shows what is needed to judge it: Studio views, stills, or reports with numbers.
- A measurement made with a script during development is either turned into a command
  or listed as a gap in the design docs.

## Consequences
- Some features take longer, since a one-off check becomes a tested command.
- The design docs' measured numbers can be reproduced by anyone with the footage.
- Development may still use AI assistants; the product must not need them.
