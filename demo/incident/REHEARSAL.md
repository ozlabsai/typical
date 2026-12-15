# Incident continuity rehearsal

Adapted Stageshow’s `payout-flow` example. The report history moves aside for a linked decision, with the verdict above the three scores. The narrow layout stacks the result below the reports.

The arrival expands the history at 1.85 seconds. The result moves in at 4.05 seconds, the connector and scores follow at 5 seconds, and the label check appears at 6.75 seconds. Playback holds the result until the viewer selects another case or replays it. Timing is illustrative.

## Checks

- Compared the original fixture against the synthetic predictions. All 36 top choices, scores and expected labels come from the two matching checkpoint and input combinations. English explanations are editorial.
- Checked the six cases in both modes at 320, 390, 550, 680 and 900 CSS pixels in headless Chrome. Verified report counts, verdicts, mismatch labels and layout bounds.
- Reviewed the first example at 900 and 390 pixels in motion, reduced motion and marked states. Exercised Skip, Replay, switching the example during playback and toggling reduced motion. Used touch emulation at 390 pixels.
- Fixed uneven framing, fractional icon positions and a slight jump when the cards settled. The manual connector warning at 2.4 seconds coincides with measuring the newly opened row. The connector stays hidden until the result arrives.
- A separate visual review found no significant issues against the reference.

The wide and narrow film and state checks ended with the following gate result.

> rehearsal passed (necessary, not sufficient: references/verify.md and the fresh eye in review.md still stand)

Some captures also reported sampling gaps, so they cannot rule out single-frame motion defects. Reviewed the slowed transition sheets as well. Physical phones and other browser engines were not tested. The animation replays saved outputs and does not measure latency or validate real-world performance.
