# Brain Multiverse: outsider retest, 2026-12-23

Simulated persona: hotel receptionist, 33, no science since school, phone 390x844, headless Chromium.
One simulated player. It says nothing about what real people would enjoy.
The earlier report was read only after the first full playthrough. Screenshots are in
`/private/tmp/claude-502/s/094113037471/scratchpad/play/bm-middle/` (temporary folder).

## Runs
1. Simple story with taps, to the end.
2. Keyboard only, mostly opposite choices, one reload midway, double Enter. One stray trip to the expert page and back (state kept).
3. Short extra runs to reproduce the double-press result. No console errors.

## Verdict: NOT READY
A quick double Enter answers a question the player never saw, and two mouth pictures are hard to tell from their opposite.

## Bug (reproduced twice, keyboard)
Double Enter on "Test more versions" skips "What will the mouth do in version 2?", picks "It pulls back" and then says
"You called it." (`d4.png`, `d5.png`). Double presses on other steps did not skip. Real touch double-tap was not tested;
the buttons sit at a different height there, so it may not happen by touch.

## Pictures against text
- "Version 1 reaches out too, but less far": the mouth is a short stub that looks like the earlier "pulls back" picture (`06.png`, `04.png`).
- "Version 1: no clear change" (`09.png`) and "Version 2: the mouth pulls back here too" (`10.png`): the two mouths differ by a few pixels. Seen in both runs.
- Seen once: idea 2 opens with "the mouth pulls back without them too" while the mouth is nearly at the "before" line (`15.png`).

## First moment lost
"A version that shows the same as our idea holds it up. Version 1 does not." I read it twice.

## Words not understood
"holds it up" / "holds up", "model", "versions of the model", "the uncertain cells", "set differently",
"In the most likely version", "no clear change".

## Predicting
Version 1 had a small reason (it happened once already). Version 2 was blind. "Most will" after one yes and one no was close to blind.
Idea 2 had a weak reason (idea 1 held up). The answer is always acknowledged ("You called it" / "Not what you said").

## Middle
It does not repeat itself now: two single guesses, one "most" guess, the rest runs by itself with "Skip ahead". Idea 2 is one guess.

## Ending
It says what was found. In my words: two guesses both looked right in the first computer copy of a fly brain. Trying 12 copies,
one still worked in 9 and the other in only 4, so one try is not enough to trust it. Real flies would need testing.
The small print under "Start over" is long and I would skip it.

## Cut off, covered, small
Nothing cut off or covered in the simple story. The "before" and "sugar" labels beside the small fly are tiny.

## Keyboard
Focus was visible on every step checked. On the count screens it lands on the headline, where Enter does nothing; one Tab
reaches the button. After a reload it starts at the top of the page. Progress survives reload.

## Where I would have closed it
I would have finished. The nearest point to quitting was the "holds it up" screen.

## Earlier problems
| Earlier problem | Now |
|---|---|
| Lost at "Pull back" / "Stay put" and the unexplained "before" line | Mostly gone: version 1's reach is stated and the answers are "It pulls back" / "It does not". The short mouth is still hard to read. |
| Layout jump and "Something else" | "Something else" gone. The layout still changes suddenly. |
| Words: model, uncertain cell, holds the idea up, set differently, most likely version, no clear change | Still there. "pushes on" / "holds back" now have a picture and read fine. |
| Boxes fill from both ends, no key | Key added. Version 1's box still sits at the far right. |
| Ideas 2 to 6 look identical | Gone: only two ideas in the simple story. |
| "check" groups, "sturdiest", all-six list | Not in the simple story. |
| Blind guessing | Partly still there. |
| "You called it" on an unclear result | Not seen; but see the double Enter bug. |
| Middle repeats | Gone. |
| Ending has no conclusion | Gone. |
| "before" line across the face when the mouth never comes out | Gone (seen on version 8). |
| Reload loses progress | Gone. |
| Browser Back leaves the game | Not tested. |
| "3 of 12" against "5 of 12" after "check" | Not tested (expert page not replayed). |
| Result screen taller than the phone | Gone in the simple story. |
| Double-tap did not skip | Double Enter now can (above). |

## After the fixes

Replayed once from a fresh page, same simulated persona and phone size. **READY**: the blocker is gone.

1. **Double press:** quick double Enter, double Space and double click (scripted, not real touch) on all 13 steps of the
   simple story each moved exactly one step. No question was answered for the player.
   **Single press:** works, but presses in the first 0.4 to 0.5 s of a screen are ignored. Most buttons look faded then.
   "Try a second idea" and "So what did we learn?" look ready and still ignore the press (timed in the page;
   "Try a second idea" also seen twice by hand). Minor: a second press works.
2. **Wording:** the "holds it up" sentence is gone and I was not lost there. "set differently" and "uncertain cells" are
   replaced by plainer words. New unclear word: "pillar" ("That is one pillar"). "model" and "versions" remain, but the
   "So we make several versions..." screen explains them better.
3. **Guesses:** each now has a clue that leans one way without giving the answer.
4. **Pictures:** I can tell them apart: ghost outline with "last time" (reaches less far), blue up arrow (pulls back),
   blue equals sign (no clear change). Pictures and text agreed. The version 2 pull is small; the arrow carries it.
5. **Small-fly labels:** readable now.
6. **Browser Back:** still leaves the game from the middle of the story (no step-by-step Back). Progress had survived
   reload in the first run; returning after Back was not checked separately. No console errors. Nothing else newly broken seen.
