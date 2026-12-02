# Glossary

Each entry has one plain sentence, then an everyday analogy in italics. The
part where the term is explained in full is in brackets.

**Aliasing**: a signal outside the sampled frequency range folds back in and
shows up at the wrong frequency. *A spinning wheel in a film that seems to turn
backwards.* [04]

**Allowlist (fingerprint)**: a list of known, friendly emitters matched by
their RF fingerprint (band, hop interval, bandwidth), whose alerts are
suppressed. *A guest list checked by outfit, not by passport.* [11]

**Association**: deciding which contact each new burst belongs to.
*Sorting incoming letters into the right person's pigeonhole.* [09]

**Bandwidth (99 %)**: the width of the frequency band that holds 99 % of a
burst's power. *How wide a road a truck actually needs, ignoring its mirrors.* [07]

**Bin**: one frequency slot of an FFT, sample rate ÷ FFT size wide.
*One key on a piano.* [05]

**Burst**: one continuous transmission found by the detector, with a start,
end, centre, bandwidth and SNR. *One sentence in an overheard conversation.* [07]

**CA-CFAR**: a detector that flags a cell when its power exceeds a multiple of
the average of nearby cells. *Noticing a voice because it's louder than the
people right around it.* [07]

**Calibration (probability)**: adjusting a model's confidences so that "80 %"
is right about 80 % of the time. *Correcting a bathroom scale that always reads
2 kg heavy.* [12]

**Carrier**: the basic radio wave that a signal is put onto.
*The blank paper you write the letter on.* [03]

**Chirp**: a tone that sweeps steadily across a band.
*A slide whistle.* [03]

**CISA tiers**: the three response levels (log it; document and monitor;
report to law enforcement) used for the disposition step. *A doctor's "go home,
come back if worse, go to A&E now".* [11]

**complex64**: a number type made of two 32-bit floats (I and Q), 8 bytes per
sample. *A map coordinate: two numbers that only make sense together.* [04]

**Contact**: a group of bursts the tracker believes come from one transmitter.
*A numbered caller on a phone-in show whose name you don't know.* [09]

**dB / dBm**: dB is a logarithmic ratio (10 log10); dBm is power relative to
1 milliwatt. *The Richter scale, where each step is a multiplication.* [02, 05]

**DC artefact**: a false signal at exactly 0 Hz offset, caused by the
receiver's own leakage. *The hum of your own fridge showing up in every
recording.* [08]

**Duty cycle**: the fraction of each hop interval the transmitter is on.
*How much of each minute a lighthouse lamp is lit.* [07]

**Dwell**: how long a hopper stays on one channel per hop.
*How long a bee stays on each flower.* [03]

**ECE (expected calibration error)**: the average gap between stated
confidence and actual accuracy. *How far off a weather forecaster's "70 %
chance of rain" is on average.* [12]

**Evidence (SigMF + SHA-256)**: a raw IQ clip saved in a standard format with a
fingerprint hash, so anyone can check it wasn't altered. *A sealed, numbered
evidence bag.* [11]

**FFT**: a fast algorithm that turns samples over time into power per
frequency. *A prism splitting white light into colours.* [05]

**FHSS**: frequency-hopping spread spectrum; the transmitter jumps between
channels on a schedule. *Two friends changing meeting spots on a secret
timetable.* [03]

**Fragment merge**: absorbing narrow pieces that a wide burst was wrongly split
into. *Taping a torn page back together before filing it.* [08]

**Free-space path loss (FSPL)**: how much weaker a signal gets over distance
with nothing in the way. *A torch beam spreading out and dimming the further it
goes.* [02]

**Gate (d²)**: the distance test a burst must pass to join a contact.
*A bouncer checking you look like the photo on the ticket.* [09]

**GFSK**: sending bits as small, smoothed shifts up or down in frequency.
*Humming slightly higher for 1 and lower for 0, without sudden jumps.* [03]

**Grouped cross-validation**: testing a model on whole sessions it never saw
in training. *Testing a student with a different exam paper, not the practice
one with the numbers changed.* [12]

**Ground truth**: what the simulator really transmitted, kept away from the
pipeline. *The answer key that only the examiner may open.* [13]

**Guard cells**: cells next to the cell under test that CFAR skips, so a burst
doesn't hide itself. *Not counting the people at your own table when judging
how loud the room is.* [07]

**Hop interval**: the time between the starts of consecutive hops.
*The beat of a metronome.* [09]

**Hungarian method**: an algorithm that pairs items with each other at the
lowest total cost. *Seating guests so the total unhappiness is smallest.* [09]

**IQ sample**: one measurement of the radio wave as two numbers, in-phase (I)
and quadrature (Q). *A clock hand described by how far it points right and how
far up.* [04]

**LoRa / CSS** (background, not implemented): chirp spread spectrum, where data
is coded in where each chirp starts. *A slide whistle where the starting note
carries the message.* [03]

**M-of-N confirmation**: a contact is confirmed once M of its first N time
windows held a burst (here 3 of 4). *Believing a rumour once three of four
friends mention it.* [09]

**Noise floor**: the power level of each frequency when nothing is
transmitting. *The background hum of a room when nobody is talking.* [06]

**Nyquist range**: the span of frequencies a given sample rate can represent,
±fs/2 for complex IQ. *How fast a camera must shoot to capture a wheel's spin
correctly.* [04]

**OFDM**: many slow sub-carriers side by side forming one wide, flat signal,
typical of video links. *A multi-lane motorway instead of one fast lane.* [03]

**Open set**: a classifier's ability to answer "unknown" for inputs unlike its
training classes. *A bird guide that admits "not in this book".* [12]

**Passive / receive-only**: listening without ever transmitting.
*A birdwatcher, not a bird caller.* [01]

**Pfa (probability of false alarm)**: the chance that pure noise crosses the
detection threshold in one cell; here 10⁻⁶. *How often a smoke alarm goes off
with no smoke.* [07]

**Purity / completeness**: purity asks whether each contact holds only one
emitter; completeness asks whether each emitter ended up in only one contact.
*No mixed-up pigeonholes; no person's mail split across two.* [09, 13]

**Risk score (transparent)**: a weighted sum of named, shown terms out of 100,
with illustrative weights; it is not a classification. *A checklist score where
every tick is visible.* [11]

**SDR (software-defined radio)**: a receiver that samples the radio wave and
does the rest in software. *A camera that records raw footage for editing
later.* [04]

**SigMF**: an open format for IQ recordings: a raw data file plus a JSON
description. *A photo with its EXIF information attached.* [08]

**SNR (signal-to-noise ratio)**: how far a signal sits above the noise, in dB.
*How clearly you hear a friend over the café chatter.* [02]

**Spectrogram / waterfall**: spectra stacked over time as an image.
*A piano roll for radio.* [06]

**Spectral leakage / window**: a hard cut at the slice edges smears a signal
across many bins, and a window fades the edges to prevent it. *Fading music in
and out instead of chopping it.* [05]

**Swarm alert**: one grouped alert when at least 3 drone-like contacts are
confirmed at once. *Noticing a group, not just individuals.* [11]

**Swept interferer**: a carrier whose frequency sweeps, such as a microwave
oven; it is narrow at any instant but covers a wide band over time.
*A lighthouse beam sweeping the coast.* [09]

**Tracker lifecycle**: TENTATIVE → CONFIRMED → QUIET → LOST, with IDs never
reused. *A case file: opened, active, dormant, closed.* [09]

**Training cells**: the cells around the guard band whose average sets CFAR's
noise estimate. *The people around the room whose chatter tells you how loud
it is.* [07]
