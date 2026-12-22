# Hand labels

Made by hand on the recordings that `scripts/get_samples.sh` downloads;
frame numbers and times are of those files. Used to train the models
(`configs/*_train.json`) and to measure them (`docs/measurements.md`).

| file | match, window | used for |
|---|---|---|
| `ball_train_a.csv` | A 20:00-25:00 | training the ball detector |
| `ball_train_c2.csv` | C2 20:00-25:00 | training the ball detector |
| `ball_train_c2_3000.csv` | C2 50:00-55:00 | setting the ball's in-play rules (`padelcam.ball.foreign`); a training try, not kept |
| `ball_train_e.csv` | E 30:00-35:00 | a training try, not kept |
| `ball_eval_a.csv` | A 25:00-30:00 | measuring the ball |
| `ball_eval_c.csv` | C 20:00-25:00 | measuring the ball |
| `ball_eval_d.csv` | D 20:00-25:00 | measuring the ball (fresh match) |
| `hits_a_1200.csv` | A 20:00-25:00 | training hits and rallies |
| `hits_a_1500.csv` | A 25:00-30:00 | training hits and rallies |
| `hits_a_2400.csv` | A 40:00-45:00 | training hits and rallies |
| `hits_c_1200.csv` | C 20:00-25:00 | training hits and rallies |
| `hits_c2_1800.csv` | C2 30:00-35:00 | training hits and rallies |
| `hits_d_1200.csv` | D 20:00-25:00 | measuring hits and rallies (fresh match) |

**Ball** (`tools/ball_labeler.py`, disputed frames then gone over with
`tools/ball_review.py`): `frame, t, x, y, vis, x2, y2, vis2, reviewed`,
x and y in pixels of the full frame. `vis`: 1 the ball, 0 no ball,
2 a ball that cannot be placed (frame left out), 3 a ball carried by a
player, 4 a ball lying still. A second free ball goes in `x2, y2,
vis2`. Details: `padelcam.ball.evaluate`.

**Hits and rallies** (`tools/hit_labeler.py`): `kind, frame, t`, one
row per mark. `hit`: a racket touches the ball in play, serves and
faults included. `end`: the point is over (second bounce, net, out, a
fault). What counts and what does not: the docstring of
`tools/hit_labeler.py`.
