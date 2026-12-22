# Client brief: Kestrel Padel Club match reports

> This is a fictional brief written in the style of real requests for sports
> video analytics (club owners, coaching apps, ball-machine vendors). The
> club, the people and the thresholds are invented; the footage is real:
> three public YouTube recordings filmed from a fixed camera behind and
> above a padel court (two club replay cameras and one broadcast final),
> used locally and not redistributed. Labels come from our own hand
> labelling. The brief is the single source
> of truth for the pipeline, the outputs and the acceptance tests in this
> repository.

## 1. Who we are and what we need

Kestrel Padel Club has four indoor courts. Each court has one camera
mounted high behind one of the back glasses, so the whole court is in view,
and a PC in the office records every booking as a 1080p file at 25 or
30 FPS. Players ask us for their video all the time. Today we hand them a
90-minute file that nobody watches to the end.

We want a program on that office PC that takes the recording of one booking
and produces what players actually want to see: how many rallies they
played and how long, how much each of them ran and where they stood, who
hit how many shots, the match without the dead time between points, and a
short highlights reel with the best rallies. We do not want an app, a cloud subscription or a web dashboard. We want files we
can send to the players ourselves.

Constraints we care about:

- Offline processing of files. Overnight is fine, but a booking must not
  take longer to process than it took to play.
- No identification of people. Players are `P1` to `P4` by where they stand
  at the start; staff may type names into a config file for one booking if
  the players agree.
- Video stays on our PC. The outputs are files; we decide who gets them.
- Honest output. A number the program cannot measure is left out, not
  estimated.
- One calibration per court, done once by a staff member by clicking the
  court corners on a still from that camera. After that, a booking is one
  command.

## 2. Recording in scope

Our cameras are fixed, high behind the back glass, roughly centred on the
court. The whole court is visible, including the far back glass. The footage
has no cuts and no zoom. Lighting is constant indoor light.

The pilot is built and checked on stand-in footage from three cameras, two
of them like ours and one harder:

- Match A: a club replay camera, beginners' doubles (Padel Flow, YouTube,
  1080p at 60 FPS, 54 minutes, no cuts, scoreboard overlay from the replay
  system). This is the footage our own cameras will produce, and the one
  the pipeline is tuned on.
- Match B: a professional exhibition match (SCI-MX Padel Series,
  Manchester 2026, Tapia and Chingotto against Garrido and Aguirre; YouTube,
  1080p at 25 FPS, 57 minutes). One fixed camera behind the back glass, no
  cuts, no lens distortion worth the name, but the glass reflects the crowd
  and the near players over the court. Professional play gives the ball
  tracker a fair test; the reflections test that the player filter does
  not count ghosts.
- Match C: a second club camera at another venue (Explore Padel, YouTube,
  1080p at 25 FPS, 28 minutes, wide-angle lens, transparent walls with
  players on the neighbouring courts in view). The generalisation check:
  it gets a new court calibration and nothing else, no tuning, and its
  numbers are reported next to A and B.
- Match C2: another match at C's venue (Explore Padel, 62 minutes, the
  next court, the camera as high as in C). Never measured on: it shows
  what labelling some minutes of a new venue buys there, with C measured
  before and after.
- Match D (the C' of section 9): a third venue (Explore Padel, 34
  minutes, transparent walls, matches on the next courts). Nothing is
  looked at or tuned on it before the final numbers.
- Reserve, not part of the acceptance: the FIP World Championships 2024
  final broadcast (main camera behind the court, but the feed cuts to
  replays and close-ups and the camera pans a little). If time allows, the
  pilot shows that it can skip everything that is not the main court view
  and list the skipped segments; this is the one feature that broadcast
  footage needs and club cameras do not.

Labels. Ball positions, hits, rallies and identities are checked against
our own hand labels, made with the labelling tools in this repository:
about 5 minutes of each match.

A ground-level camera, a side camera or a phone held by hand are not in
scope. We expect the pilot to state that plainly.

## 3. Court and calibration

A padel court is 20 x 10 m with the net across the middle, service lines
6.95 m from the net and a centre service line in each half.

- Calibration: a staff member roughly clicks four or more court points the
  camera can see (corners, net ends, the T marks; a camera on the back wall
  does not see the near corners). The program then refines the calibration
  from the court's own lines and edges, draws them back on a still so the
  staff member sees at once whether it is right, and reports how closely
  each line fits. The result is saved per court in `configs/court_<court>.json`.
- From the calibration the program maps points on the floor to court
  coordinates in metres and draws a minimap.
- Check: court lines that were not used for calibration (the service lines
  and centre lines) reproject within 10 px at 1080p; a player standing on
  a known mark (the service-line T) is placed within 0.5 m of it on the
  minimap.
- Lens: club cameras are wide-angle and bend straight lines (match A's
  service line sags by 60 px across the frame). The calibration therefore
  carries a radial distortion model, fitted once per camera from the court's
  own straight lines, and all positions pass through it. A camera that needs
  none has a zero model.
- Drift: if the view moves (the camera being knocked or re-mounted), the
  program notices, reports from which minute, and refits the calibration
  from the court lines if it can; otherwise it stops processing that
  booking and says why rather than producing positions that are off.

## 4. Players

- Detect and track the four players for the whole booking. The same person
  must keep the same label `P1`..`P4` through the booking, including after
  a change of ends, when the pairs swap sides. The program keeps identity by
  appearance (re-identification), not by position alone.
- Every loss and recovery of identity is logged. The report says how many
  times an identity had to be recovered and how many seconds of each
  player's track are missing. Identity swaps per hour are reported both
  with and without re-identification, so we can see what it buys us.
- A player's position is the point between the feet, mapped to the floor.
  From it: distance covered per rally and total, average and top speed over
  a rally, a heatmap per player per half of the court they played on.
- Everyone who is not on the court is ignored: people on the bench, behind
  the glass, ball kids, the umpire's chair. The court polygon from the
  calibration plus a margin for players who run outside the court at the
  back door is the filter.

## 5. Ball and rallies

- Track the ball in the frame. Short gaps are allowed (the ball is hidden by
  a player, the net post or the glass frame) and are interpolated up to
  0.3 s; interpolated stretches are marked as such in the data and drawn
  dashed in the video.
- The ball detector is measured twice: as it comes (a public tennis or
  padel model) and after fine-tuning on frames from match A, so the report
  shows what fine-tuning on the client's own footage buys.
- A rally starts when the ball is first hit after a pause and ends when the
  ball has not been hit for 2.5 s or has left the court for good. From the
  rallies: their count, duration, shots per rally, the share of the
  booking that was active play, and a list of the longest rallies with
  timestamps.
- Not in the pilot: bounce positions, in/out calls, ball speed in km/h. The
  camera is single and the glass walls bounce the ball in ways a floor
  homography does not capture, so we do not want a number we cannot trust.

## 6. Shots

- A shot is the moment the ball changes direction next to a player. The
  player who hit it is the one nearest the ball at that moment, checked
  against the pose (a wrist at the ball, an arm that swings).
- Per player: shots, rallies played, the distance from the net they hit
  from.
- Stroke types (forehand, backhand, smash and so on) are not in the pilot
  (section 10).

## 7. Outputs

One command on one recording produces, in a folder named after the booking:

- `report.html`, one page to open in any browser, and `report.json` with
  the same numbers: the booking in figures (rallies, active play, shots),
  a per-player table (shots, rallies they hit in, distance covered, how
  far from the net they played), a heatmap of where each player stood,
  the rally lengths, and the longest rallies with their times.
- `condensed.mp4`: the whole booking without the dead time. Every rally
  from a second before its first shot to a second after its end, back to
  back, with the rally number and its returns (shots after the serve)
  in a corner.
- `highlights.mp4`: the five rallies with the most shots, each after a
  short title card, drawn over: player labels, the ball's trail, a flash
  at every shot, a running count of the returns, and the minimap.
- Epic mode (`--epic`, for fun): the same reel with captions and an
  announcer at every other return from the third (Double, Triple, Mega,
  Monster ...), in a synthetic voice made locally.
- Data view (`--data-view`): the highlights drawn on a picture of the
  court rendered from the calibration (floor, lines, glass, net) instead
  of the recording, with the players as their pose skeletons. It shows
  what the program sees without a single frame of the footage, so it can
  be shared where the recording cannot.
- `rallies.csv` and `hits.csv` for anyone who wants to open them in a
  spreadsheet.

## 8. Hardware and performance

- Development runs on a laptop with an NVIDIA RTX 3050 (4 GB). The office
  PC will be a small PC with a similar GPU; the program must not need more
  than 4 GB of GPU memory.
- 60 minutes of 1080p footage are processed in under 60 minutes on that
  GPU, all steps included. The report states the processing time and the
  speed of each stage.
- One command per booking, one `court.json` per court, no services to keep
  running. If processing fails halfway, the message says at which minute
  and why.
- Models and their licences are listed in the README, with the data each
  one was trained or fine-tuned on.

## 9. Acceptance on the stand-in footage

Values marked "to be measured" are filled in once the pipeline runs; the
targets are what we consider a working pilot. Ball, hits, identities and
rallies are measured against our own hand labels (about 5 minutes of each
match).

| Check | Footage | Target | Measured |
|---|---|---|---|
| Calibration | A, B, C | service and centre lines within 10 px after the lens model; T-mark within 0.5 m | service and centre lines 0.2 to 1.0 px RMS, all features 0.9 to 1.8 px RMS; the T-mark is not checked on its own (the lines through it are within 1 px) |
| Calibration drift | A, B, C | reprojection error of the court lines checked every 10 minutes against the calibration, reported; a knocked camera is detected, not silently mapped | drift over the whole recordings 0.8 to 1.0 px (A), 0.3 to 0.6 px (B), 0.2 px (C); a synthetic 6 px shift reads over 3 px |
| Main-view filter (optional) | broadcast reserve | every replay, close-up and crowd shot skipped; the list matches a hand-made list of cuts for 10 minutes | not built |
| Ball detection | A, C | the ball found within 10 px on at least 80 % of hand-labelled frames where it is visible; false detections under 5 %; before and after fine-tuning on match A | after fine-tuning on A and C2: A 86.2 % found, 3.7 % false; C 83.7 %, 3.8 %. As published (tennis): A 61.7 %, 19.3 %; C 49.9 %, 1.2 %. Fine-tuned on A only: A 82.3 %, 4.5 %; C 66.8 %, 3.4 % |
| Player identity | A (segment with at least one change of ends) | four tracks for the whole segment; every swap after the change of ends recovered within 5 s; identity log matches what a person sees; swaps per hour reported with and without re-ID | ten minutes each of A, B (with a change of ends) and C: 0, 1 and 0 wrong crops of 160 with re-ID; label jumps beyond reach 5, 3, 2 without re-ID and none with it; swaps per hour not reported yet |
| Hit moments | A, C | hits within 0.3 s of the hand-labelled hits, precision and recall at least 85 % | A, C and C2 (five windows), each left out of training in turn: picture and sound 89.8 % recall, 80.3 % precision; picture only 86.3 %, 77.4 %. Hits inside found rallies: 88.4 %, 87.8 % and 85.0 %, 88.0 % |
| Outputs | A | one command gives every file of section 7; the condensed match holds every found rally whole and nothing else; the highlights are the five rallies with the most shots; the data view holds no pixel of the recording | `padelcam report` (in `make demo`) writes report.html, report.json, condensed.mp4, highlights.mp4, rallies.csv and hits.csv into one folder. A 25:00-30:00: condensed 130.5 s = the 18 rallies (94.7 s) with 1 s either side, nothing between them; highlights rallies 5, 8, 9, 3, 13 with 8, 8, 8, 7, 7 shots, every other rally 6 or fewer; the data view is drawn on the rendered court only, the recording's sound left out too |
| Rallies | A, B, C | rally count within 1 of a hand count over 10 minutes; each hand-counted rally matched by one found rally, none overlapping the next; start and end within 2.5 s | A (15 min): 59 and 59 found of 58 (picture only, with sound); C (5 labelled min): 20 and 21 of 22; C2 (5 min): 23 and 23 of 22; off by 2 in a 5-minute window at most (A 20:00 and C, picture only); no found rally overlaps the next; one overlaps two labelled ones (C2, a fault out and the second serve 1.7 s later); start within 2.5 s 98 % and 99 %, end 87 % and 87 %. B has no rally labels |
| Generalisation | C | same pipeline, new calibration only; ball, hits and rallies measured against the 5 hand-labelled minutes and reported next to A | C needed changes (a ball window from its venue, edit cuts), so the fresh match D is the test, models frozen: ball 87.4 % found, 11.6 % false (the next court's ball through the far glass); hits 87.0 % / 61.5 % (with sound 90.9 % / 67.3 %), inside rallies 87.0 % / 72.0 % (90.9 % / 77.8 %); rallies 19 found of 18 (with sound 20), start 17 and end 15 of 17 within 2.5 s (with sound 18 and 17 of 18) |
| Speed | A | 60 minutes processed in under 60 minutes on the RTX 3050, GPU memory under 4 GB | met, narrowly: 5 minutes of A in 284 s, 0.95 times real time (was 673 s); GPU memory 620 MB at most |

Things that must not happen:

- No positions, distances or heatmaps for a segment whose calibration
  failed the check; the segment is listed as unprocessed instead.
- No person outside the court counted as a player, and no player label
  reassigned to a ball kid or umpire during a pause.
- No tuning of thresholds on match C. If C needs changes, they are made,
  then C is replaced by a fresh match C' for the final numbers (match D).

## 10. Out of scope for the pilot

- Stroke types. From one camera behind the court, forehand, backhand and
  overhead strokes cannot be told apart reliably enough to be worth a
  number, and players asked for the video and the rallies, not for a
  stroke table. The shots and who hit them are in; their type is not.
- Point, game and set scoring. We count rallies, not points.
- Line calls, bounce positions, ball speed in km/h.
- Automatic court detection. One click session per court is acceptable.
- A web or mobile interface, live processing of the camera stream,
  notifications. The engine can take an RTSP stream (it shares its stream
  and detector layer with the cambox project), but this is not promised for
  the pilot.
- Several cameras per court or any 3D reconstruction.
- Faces, names, anything that identifies a person across bookings.
- Other sports. Tennis from a similar camera would reuse most of the
  pipeline; this is noted, not promised.
