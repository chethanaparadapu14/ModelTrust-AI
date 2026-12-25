# ModelTrust AI - Independent Usability Testing

## Objective

Determine whether users can operate ModelTrust AI
and correctly interpret its evaluation evidence
without assistance from the project developer.

## Participants

Recruit at least three willing independent users.

Participation is voluntary.

Do not record real names, contact details or other
unnecessary personal information.

Use anonymous trial identifiers.

## Testing environment

Use a verified local ModelTrust installation.

Use synthetic example data only for initial trials.

Do not redistribute benchmark datasets or developmental
package artifacts before licensing review.

## Task 1 - Discover the interface

Ask the participant to identify the available
ModelTrust commands and evaluation options.

## Task 2 - Generate reports

Provide a synthetic CSV with:

- target as the classification target.
- group_id as the group identifier.

Ask the participant to generate both HTML and JSON
evaluations using the README and CLI help.

Do not provide additional instructions unless requested.

Record assistance separately from unaided completion.

## Task 3 - Interpret results

Ask the participant:

1. What is the difference between random-row and
   group-separated evaluation?

2. Which protocol matches the unseen-group objective?

3. Does a positive performance gap independently
   prove leakage?

4. Does a ranking reversal prove statistical
   superiority?

5. How should inconclusive uncertainty be interpreted?

Record responses before explaining the answers.

## Task 4 - Repeatability and applicability

Ask whether the participant can repeat the process
or identify another suitable grouped classification
problem.

Do not require them to provide private data.

## Measurements

Record:

- Anonymous trial identifier.
- Unaided task completion.
- Successful HTML and JSON creation.
- Time to completion.
- Number of assistance requests.
- Correct interpretation of core findings.
- Observed errors.
- Ability to repeat the evaluation.
- Optional measured comparison with an incumbent
  workflow, when comparable.

## Preliminary acceptance criteria

- At least three unaided completions.
- At least two participants correctly interpret
  the core evaluation findings.
- At least one participant repeats the evaluation
  or demonstrates a suitable additional case.
- Independently observed practical workflow advantage.

These are preliminary product-validation targets,
not statistical evidence of general usability.

## Result integrity

Do not fabricate, simulate or pre-fill participant results.

Distinguish external observations from developer testing.

Document unsuccessful trials and limitations.

Independent validation remains pending until genuine
participant observations are collected.
