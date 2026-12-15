# Threat model (E31)

This document states the threat model for the adaptive attacker in E31. The paper uses this text.

## Assets and views

The system embeds two views of an IoT malware sample in one space:
- the static view: the ELF binary.
- the network view: the sandbox pcap of one run of the binary.

One encoder (jina-code-embeddings-0.5b with LoRA) embeds both views. A view-specific instruction prefix selects
the view. The downstream heads are: D-ss (static malware against benign, logistic regression on the static
embedding), D-sp and D-ps (pcap detection with the same head or a pcap prototype), the family heads (F-ss, F-pp,
F-sp, F-ps; cosine k-NN or prototype over AVClass families), and retrieval R (pcap to binary and binary to pcap).

The network view has no benign pcaps in the corpus. So there is no pcap-only detector. The network attack targets
family, retrieval and the cross-view link, not detection.

## Attacker capability

The attacker controls its own binary and the traffic of its own run. The attacker wants the binary to stay
functional. So the attacker can only make feasible edits.

Feasible static edits:
- add strings (a new section or padding), add unused symbols, add dead imports.
- edit some ELF header fields (entry, flags, osabi) to a common benign value.
- strip the symbol table.
- pad a section to push the real content past the text budget of the encoder.

Feasible network edits:
- add dummy flows with a chosen protocol, port and type.
- shape the protocol and port mix.

Not feasible (reported only as a reference): arbitrary token edits of the rendered text (A0, HotFlip). A token
edit does not map to a real binary, so it is not a real attack. The planned role of A0 was the worst case. The
E31 result shows that it is not: A0 appends single vocabulary tokens, chosen by a first-order gradient, and these
tokens pass through the fair-share render budget. At the same token budget this is weaker than adding whole
benign items (A0 ASR 0.33 vs A1 0.56 at 256 tokens). So E31 has no upper bound; A3 is the strongest attack.

## Attacker knowledge (white box)

The attacker knows, in the worst case:
- the encoder architecture and the LoRA weights.
- the D-ss head and its calibrated threshold.
- the feature pipeline (atoms, masks, render budget, tokenizer).

The attacker cannot change:
- the benign gallery.
- the training data of the encoder and the heads.

## Attacker goals

- G1: a malware binary is scored benign by D-ss (detection evasion).
- G2: a malware sample gets the wrong family (F-ss, F-ps).
- G3: the link pcap to binary is broken (retrieval R p to s and the family F-pp fall).

## Attack realisation (problem space)

Every attack edits atoms, then the pipeline renders the text again and embeds it again, exactly as in training.
So the attack result is a real embedding of a real feature set. The problem-space check confirms this: for a
sample of binaries, the same string and symbol edits are applied to copies of the binaries with `objcopy`
(binutils, no execution). The atoms are then extracted again from the edited copies with the normal static
pipeline. The re-extracted score matches the atom-level score. The edited copies stay on the GPU server in a
restricted directory. They are never in the public release.

## Defences (E31 mitigation, E32)

E31 tests one mitigation: the encoder is trained again on S-rand v2 with augmentation (random benign items and
padding injected into the static malware views, `xv_views.py --inject`). It stops the padding attack but not the
targeted item attacks.

E32 tests defences against the two causes of the evasion (`docs/full/e31_adaptive.md` §6). The attacker of the
threat model above also knows the defence, its weights and its threshold, and re-scores every edit through it.

- D1 (monotone item detector): every static item is scored alone; the unit score is a non-negative combination
  of features that can only rise when an item is added. So add-only edits (A1, A2, Ar) cannot lower the score
  (a property of the model, confirmed by 6 400 random checks and by the attacks, ASR 0). Only removal edits
  remain: strip and header changes evade it for 2.5 % of the detected malware. The cost is high: clean F1 0.835,
  FPR 0.076.
- D1g (max over the atom groups, one embedding per group): the defended model that we recommend. Clean F1 0.993,
  FPR 0.010. ASR at 256 added tokens 0.02 (A1) and 0.06 (A3). It is not strictly monotone. What remains: an
  attacker that can dilute the editable groups (strings, symbols, imports) below the threshold while no other
  group is above it; this is possible for at most 10 % (add-only) or 17 % (with strip and header edits) of the
  detected malware (search-free bound).
- D2 (per-group caps and rarity order) does not help; the OR of D1 at 1 % FPR with D-ss or D2 keeps the clean
  metrics but removes only a quarter to a third of the evasions.

What remains open: edits that the threat model calls infeasible are not tested against D1g (A0 style token
edits); the network view has no detector, so the network attack A4 (family) is not defended; the defences are
fit on the S-rand v2 data and are not tested over time (E30) or on new families.
