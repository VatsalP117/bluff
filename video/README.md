# Launch video

`bluff-launch.mp4` is 24 seconds, 1920x1080 at 60 fps, with sound. It was made with [Bloodshot](https://github.com/anomalyco/bloodshot) v0.1.0.

To render it again, from a Bloodshot checkout that has been set up:

```sh
/path/to/bluff/video/sync.sh .
./scripts/bloodshot verify bluff
./target/bluff --render target/cut.mp4
```

`art.py` draws the pictures in `art/`. The fonts are Bowlby One and Figtree (bold), both under the SIL Open Font License.

The round in the film is a real one, found with `scripts/find_round.js`. The 95% trust figure is the network's own reading, and its bid of two 6s is one it makes 36% of the time in that position. The bluff rates of 12%, 30% and 59% are measured at the two ends and the middle of the slider. The numbers shown while the slider moves are filled in between them.
