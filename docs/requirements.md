# Client brief: Kestrel Padel Club match reports

> A fictional brief in the style of real requests for sports video
> analytics. The club, the people and the thresholds are invented; the
> footage is real: public YouTube recordings, used locally and not
> redistributed. The measured values in section 9 are ours.

## 1. Who we are and what we need

Kestrel Padel Club has four indoor courts, each with one camera high
behind a back glass, and a PC in the office that records every booking as
a 1080p file at 25 or 30 FPS. Players keep asking for their video, and
nobody watches a 90-minute file to the end.

We want a program on that PC that turns the recording of a booking into
what players want: how many rallies they played and how long, how much
each of them ran and where they stood, who hit how many shots, the match
without the dead time, and a short highlights reel. Files we can send to
the players ourselves; no app, cloud or dashboard.

- Offline. Overnight is fine, but a booking must not take longer to
  process than it took to play.
- No identification of people: players are `P1` to `P4` by where they
  stand at the start.
- Video stays on our PC.
- Honest output: what the program cannot measure is left out, not
  estimated.
- One calibration per court, by a staff member clicking the court on a
  still. After that, a booking is one command.

## 2. Recordings

Our cameras are fixed, high behind the back glass, roughly centred, with
the whole court in view, no cuts or zoom, constant indoor light. Until
they are installed, two public recordings like ours stand in:

- Match A: a club replay camera, beginners' doubles (1080p at 60 FPS,
  54 minutes, wide-angle lens, scoreboard overlay). The pipeline is built
  and tuned on it.
- Match C: another club's camera at another venue (1080p at 25 FPS,
  28 minutes, wide-angle lens, glass walls with the neighbouring courts
  in view). The acceptance test: a new calibration and nothing else.

A ground-level, side or hand-held camera is out of scope; the pilot
should say so.

## 3. Court and calibration

A padel court is 20 x 10 m, the net across the middle, service lines
6.95 m from it.

- The staff member roughly clicks four or more court points the camera
  sees; the program refines the calibration from the court's own lines,
  draws them back on a still and reports how well each fits. One file per
  court, `configs/court_<court>.json`.
- Club cameras are wide-angle and bend straight lines, so the calibration
  carries a lens model.
- From it, floor points map to metres and a minimap.
- Check: the service and centre lines reproject within 10 px at 1080p; a
  player on the T is placed within 0.5 m of it.
- If the camera is knocked, the program notices and refits, or stops and
  says why rather than producing positions that are off.

## 4. Players

- Track the four players through the booking; each keeps the same label
  `P1`..`P4`, also after a change of ends, by appearance and not by
  position alone.
- Every loss and recovery of identity is logged; identity swaps per hour
  are reported with and without re-identification.
- A player's position is the point between the feet on the floor. From
  it: distance covered per rally and in total, and a heatmap per player.
- People off the court (bench, behind the glass, ball kids) are ignored.

## 5. Ball and rallies

- Track the ball in the picture. Gaps up to 0.3 s (behind a player, the
  net post, a glass frame) are filled and marked as filled.
- Measure the ball detector as it comes (a public model) and after
  fine-tuning on match A, to show what that buys.
- A rally runs from the serve until the ball is dead. From the rallies:
  their count and length, shots per rally, the share of the booking in
  play, and the longest rallies with their times.

## 6. Shots

- A shot is the moment the ball changes direction at a player; the hitter
  is checked against the pose (a wrist at the ball, a swing).
- Per player: shots, rallies played, how far from the net they hit from.

## 7. Outputs

One command on one recording writes into one folder:

- `report.html` and `report.json`: the booking in figures (rallies,
  active play, shots), a table per player (shots, rallies, distance, how
  far from the net), a heatmap per player, rally lengths, the longest
  rallies.
- `condensed.mp4`: every rally, from a second before the serve to a
  second after its end, back to back.
- `highlights.mp4`: the five rallies with the most shots, with player
  labels, the ball's trail, the shots, a count of the returns and the
  minimap drawn on.
- `rallies.csv` and `hits.csv` for a spreadsheet.

## 8. Hardware and speed

- A small PC with an NVIDIA GPU like the RTX 3050 laptop it is developed
  on; at most 4 GB of GPU memory.
- 60 minutes of 1080p processed in under 60 minutes, all steps included.
- If processing fails, the message says at which minute and why.
- The README lists the models, their licences and what each was trained
  on.

## 9. Acceptance on the stand-in footage

Ball, shots, identities and rallies are checked against hand labels,
about 5 minutes of each match. B, C2 and D in the measured values are
recordings we added ourselves (README, "Footage and licences").

| Check | Footage | Target | Measured |
|---|---|---|---|
| Calibration | A, C | service and centre lines within 10 px; T-mark within 0.5 m | service and centre lines 0.2 to 1.0 px RMS (B as well), all features 0.9 to 1.8 px RMS; the T-mark is not checked on its own (the lines through it are within 1 px) |
| Calibration drift | A, C | court lines checked every 10 minutes; a knocked camera is detected | drift over the whole recordings 0.8 to 1.0 px (A), 0.2 px (C), 0.3 to 0.6 px (B); a synthetic 6 px shift reads over 3 px |
| Ball | A, C | found within 10 px on at least 80 % of labelled frames where it is visible; false detections under 10 %; before and after fine-tuning | as published (tennis): A 61.7 % found, 19.3 % false; C 49.9 %, 1.2 %. Fine-tuned on A: A 82.3 %, 4.5 %; C 66.8 %, 3.4 %. Fine-tuned on A and C2: A 86.2 %, 3.7 %; C 83.7 %, 3.8 % |
| Player identity | A, with a change of ends | four tracks throughout; every swap after the change of ends recovered within 5 s; swaps per hour with and without re-ID | ten minutes each of A, C and B (with a change of ends): 0, 0 and 1 wrong crops of 160 with re-ID; label jumps beyond reach 5, 2 and 3 without re-ID and none with it; swaps per hour not reported yet |
| Shots | A, C | within 0.3 s of the labelled shots, precision and recall at least 85 % | A, C and C2 (five windows), each left out of training in turn: picture and sound 89.8 % recall, 80.3 % precision; picture only 86.3 %, 77.4 %. Shots inside found rallies: 88.4 %, 87.8 % and 85.0 %, 88.0 % |
| Rallies | A, C | count within 1 of a hand count over 10 minutes; each labelled rally matched by one found rally; start and end within 2.5 s | A (15 min): 59 and 59 found of 58 (picture only, with sound); C (5 min): 20 and 21 of 22; C2 (5 min): 23 and 23 of 22; off by 2 in a 5-minute window at most (A 20:00 and C, picture only); one found rally covers two labelled ones (C2, a fault out and the second serve 1.7 s later); start within 2.5 s 98 % and 99 %, end 87 % and 87 % |
| Outputs | A | one command gives every file of section 7; the condensed match holds every rally whole and nothing else | `make analyse` (`make demo` on 5 minutes of A) writes all six files into one folder. A 25:00-30:00: condensed 130.5 s = the 18 rallies (94.7 s) with 1 s either side; highlights rallies 5, 8, 9, 3, 13 with 8, 8, 8, 7, 7 shots, every other rally 6 or fewer |
| New venue | C | new calibration only; ball, shots and rallies reported next to A | C needed changes (the ball detector fine-tuned on C2, the next court at its venue; edit cuts in its upload), so D, a match at a third venue, is the test, models frozen: ball 87.4 % found, 9.7 % false (the next court's ball through the far glass); shots 87.0 % / 61.5 % (with sound 90.9 % / 67.3 %), inside rallies 87.0 % / 72.0 % (90.9 % / 77.8 %); rallies 19 found of 18 (with sound 20), start 17 and end 15 of 17 within 2.5 s (with sound 18 and 17 of 18) |
| Speed | A | 60 minutes in under 60 minutes on the RTX 3050, GPU memory under 4 GB | met, narrowly: 5 minutes of A in 284 s, 0.95 times real time; GPU memory 620 MB at most |

Must not happen:

- Positions or heatmaps from a calibration that failed its check.
- Someone off the court counted as a player.
- Thresholds tuned on match C.

## 10. Not in the pilot

- Stroke types: from one camera behind the court, forehand, backhand and
  overhead cannot be told apart reliably enough. Shots and who hit them
  are in; their type is not.
- Scoring of points, games and sets: we count rallies.
- Line calls, bounce positions, ball speed.
- Automatic court detection, live processing, a web or mobile interface.
- Several cameras per court, 3D reconstruction.
- Anything that identifies a person across bookings.
