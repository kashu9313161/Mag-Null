# TALK: a 15-minute presentation of MAG_NULL

For coworkers with no radio background. **[SLIDE n]** marks a slide change;
the suggested visual follows. Times are cumulative. Every number below is from
the walkthrough parts, which give the sources.

---

**[SLIDE 1, 0:00] Title.** *Visual: `img/console_overview.png`.*

"This is MAG_NULL, a passive radio system that notices drones. Passive means it
only listens: it never transmits, never jams, and never decodes what a drone
says. In 15 minutes I'll take you from a radio wave to this screen, and then
show you where it fails, because that part matters most."

**[SLIDE 2, 0:45] Why listen to radio?** *Visual: a drone, a controller and two
arrows labelled control and video.*

"A drone and its controller keep talking over radio: a control link and usually
a video link. Cameras need line of sight and radar costs a lot. Radio can be
heard around corners and at night. We can't read the messages, but we can
measure their shape and rhythm, and that's enough to tell them apart."

**[SLIDE 3, 1:45] Hopping links.** *Visual: `img/contact_hop_view.png`, top-left plot.*

"Many control links hop: short bursts that jump between a fixed set of channels
on a steady beat. Each dot here is one burst. A hopper leaves a recognisable
pattern of same-width bursts, a channel set, and a rhythm. In our simulator,
hopper-B hops every 3 ms over 11 channels. All of these simulator numbers are
illustrative, not a real product."

**[SLIDE 4, 2:45] From wave to numbers.** *Visual: the IQ clock-hand drawing from part 04.*

"A software-defined radio samples the wave millions of times a second. Each
sample is two numbers, I and Q, like a clock hand's x and y. At 20 million
samples per second we see a 20 MHz slice of spectrum, from −10 to +10 MHz.
One tone outside that range shows up in the wrong place. A test checks that a
12 MHz tone appears at −8 MHz."

**[SLIDE 5, 3:45] Spectrum and waterfall.** *Visual: `img/spectrum.png`, then `img/waterfall_marks.png`.*

"An FFT turns 1024 samples (51.2 microseconds) into power at 1024
frequencies, each about 19.5 kHz wide. Stack those over time and you get the
waterfall: frequency across, time down. The hops become dashes."

**[SLIDE 6, 4:45] Detection.** *Visual: the CFAR window diagram from part 07.*

"How do we decide a dash is real? CFAR. For each cell we average 160
neighbouring cells, skipping a guard band so the burst doesn't hide itself, and
flag the cell if it's 14.4 times above that average. That keeps false alarms in
pure noise at one in a million cells. Touching flagged cells become a burst,
measured for bandwidth, duration, centre and SNR. In 0.3 seconds of the demo
scene we found 175 bursts."

**[SLIDE 7, 6:00] Bursts to contacts.** *Visual: `img/contacts_rail.png` beside `img/inspector.png`.*

"175 bursts are too many for a person. The tracker groups bursts with the same
shape and rhythm into contacts. It uses a distance test, then the Hungarian
algorithm for bursts that overlap in time, then confirms a contact only when
3 of its first 4 twenty-millisecond windows held a burst. In the demo, three
contacts were confirmed within 0.07 seconds. When we compare with the
simulator's answer key, in a separate step the pipeline never sees, the hop
intervals were within about 1 % of truth, and no contact mixed two emitters."

**[SLIDE 8, 7:15] The console.** *Visual: `img/console_overview.png`, with the regions marked.*

"Contacts on the left, map and RF in the middle, details on the right. Note
the labels: 'From RF measurements only', 'Confidence: not available',
'Location: needs multi-sensor geolocation'. The screen tells the operator what
it does *not* know."

**[SLIDE 9, 8:00] Truth is fenced off.** *Visual: `img/eval_overlay.png`.*

"In simulation we know where each emitter really is. Showing that as if we'd
measured it would be lying, so it appears only behind an overlay labelled
'SIMULATION TRUTH — NOT RF GEOLOCATION', and only for the simulator. In code,
only the eval module may read truth, and tests enforce that."

**[SLIDE 10, 8:45] Operator layer.** *Visual: `img/inspector.png` (risk) and `img/workflow_log.png`.*

"Every contact gets a risk score built from six named terms you can see:
drone-like waveform, regularity, persistence, rising power, strength, swarm.
The weights are illustrative, and it's not a classification. The operator then
works a fixed procedure: acknowledge, classify, dispose (using CISA's three
tiers) and close, with every step logged. Alerts save a raw radio clip with a
SHA-256 hash, so it counts as evidence."

**[SLIDE 11, 9:45] Real drone.** *Visual: `img/tampere_replay.png`.*

"We also ran a real recording: a Parrot Mambo's control link from Tampere
University, CC BY 4.0. Real RF found two problems the simulator never had: a
spike at 0 Hz from the receiver itself, and wide bursts splitting into
fragments. Fixing both took the result from 884 bursts and 35 contacts to 538
and 27."

**[SLIDE 12, 10:45] Machine learning: the honest part.** *Visual: the results table from part 12.*

"We trained a classifier on simulated signals. On the simulator it scores about
86 % in grouped cross-validation and 87 % on a frozen test set, and it's well
calibrated. Then we gave it the real drone. The right answer was 'unknown'.
It rejected only 3.4 % of bursts and labelled the rest as simulated families
with a median confidence of 0.91. On a simple pulsed carrier it produced over
2,000 false drone contacts per hour. So the console doesn't run it on live
signals."

**[SLIDE 13, 12:15] How we know.** *Visual: the list from part 13.*

"Every module has tests that compare against the answer key with stated
tolerances. ML is split by session, never by burst. Every number in our docs
points to a results file with the command and git commit that produced it."

**[SLIDE 14, 13:15] Limits and next steps.** *Visual: the table from part 14.*

"Next is P8b: real labelled data and real non-drone classes. Then P9: several
receivers, so we can estimate position, always with uncertainty shown. Then
P10: terrain. What it will never do: transmit, jam, or decode DJI DroneID."

**[SLIDE 15, 14:15] Close.** *Visual: the Mermaid diagram from README.*

"Raw samples, spectrogram, CFAR, bursts, contacts, operator. Every stage
consumes only the previous stage's output. Questions?"

---

## 12 questions with answers

1. **Is this legal to run?**
   It only receives, with no transmission and no decoding of message content.
   Local rules on radio monitoring still apply; this walkthrough doesn't give
   legal advice.

2. **Can it tell me the drone's serial number or GPS position?**
   No. Serial number isn't available from passive signal analysis, and position
   needs several receivers (P9). The console lists both under "Not available".

3. **Why not just use the classifier? 87 % sounds good.**
   That 87 % is on simulated data. On a real drone recording it rejected only
   3.35 % of bursts as unknown and mislabelled the rest with high confidence.

4. **What stops simulator answers leaking into the pipeline?**
   Sources return IQ only, truth sits behind separate accessors, and
   `tests/test_truth_isolation.py` fails if pipeline code imports the simulator
   or calls the truth accessors outside `magnull/eval/`.

5. **How do you avoid false alarms from noise?**
   CFAR with Pfa 10⁻⁶ per cell, a minimum burst size of 6 cells, and 3-of-4
   confirmation. In 2.5 h of receiver noise there were 0 bursts and 0
   contacts.

6. **What about Wi-Fi and Bluetooth in the same band?**
   They can look similar by shape. The strongest real contact matched Bluetooth
   LE timing and channels, so we only claim "consistent with", never a protocol.

7. **Why does the 5-drone scene show 7 or 8 contacts?**
   Some emitters split into extra contacts and the oven is a contact too. The
   evaluation overlay exists to inspect such splits on the simulator.

8. **Is the risk score a threat level?**
   No. It is a weighted sum of six shown terms with illustrative weights, a
   prompt for operator attention, and the screen says "not a classification".

9. **Why can't the RTL-SDR see drones at 2.4 GHz?**
   It tunes about 24–1766 MHz. For 2.4 GHz we use the simulator and the
   Tampere recording.

10. **Does it run in real time?**
    On the simulator, yes, displayed in 40× slow motion. At 120 MS/s the
    pure-Python pipeline runs at 0.013× real time.

11. **Why split ML data by session?**
    Bursts from one session are near-copies. A random split puts copies on both
    sides and inflates the score.

12. **What's the biggest thing you'd change with more time?**
    Real labelled recordings (P8b), because the classifier's failure comes from
    having only simulated training data.
