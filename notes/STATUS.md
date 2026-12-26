# Status (2026-12-26)

The demo works end to end: trained brain, nose, trust readout, honesty slider, browser page. See README for results.

Training lesson: with the entropy bonus below about 0.05, a learning rate of 5e-4 made play worse (0.018 back up to 0.06).
The final weights came from resuming at 1.5e-4 with a stronger KL leash.

Possible next steps: a write-up for the site, putting the page on the site, stronger training on 1v2 and larger setups.
