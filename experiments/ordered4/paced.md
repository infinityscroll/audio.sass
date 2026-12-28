# Supplemental development check · actual callback timing

Planned after the 200-tick burst and wheel test, before any timing on this
paced file. Compare the installed Ordered4 v1 client to the fused graph bank
using the same resident model, cached CPU frontend, direct text decoder,
480 ms delay, one live stream and the original 15.92 s public development
clip 1673-143396-0006. Warm one burst per arm. Six paired blocks on the same
board, balanced order, no tuning, stop on disagreement or missing input.

Primary diagnostic: pooled nearest-rank p95 milliseconds from the sender's
PCM-ready timestamp on the packet enabling a decision to a **nonempty commit
callback**, non-drain. Include transport and backlog. The target is 10% less
than fused. The sender is the independent process in `vox/pcm_source.py`,
reading 320 samples at a time at 16 kHz. No access to subsequent packets or
consumer timing. Cache starts fresh each time. Require matching IDs, all
callbacks, final text and stop as well as full graph replay. Also report p50,
p99, printable callbacks, scheduled tick to host ID, late steady ticks (>80 ms),
finalization, jitter, and drops. Resample six paired blocks 10,000 times under
the same seed as the operator comparison. This measures run variation only.

One repeated debug recording is not a speaker study, end-of-word delay,
independent WER or a long-session test. Do not trade it against any of those.
