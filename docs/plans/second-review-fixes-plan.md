# Fixes from a second outside review

**Status:** ✅ Completed (2027-01-01). All five items are built and tested, and the published times were [measured again](sparse-networks-plan.md#version-060-measured-again-on-2027-01-01).

_Earlier status: ⏳ Partially implemented (2027-01-01). The published times were being measured again._

_Original status: 📋 Not started (2027-01-01)._

## Goal

Fix five findings from an outside review of version 0.5.0, before anyone considers Rust. Each was reproduced before it was fixed, and has a test that fails without the fix.

## Scope

In: the five items below.

Out: Rust, GPU code, and the memory of `Network.expected`, which still writes attendance out in full.

## Items

|     | Finding                                                                        | Before                                                                           | Done when                                                                               |
| --- | ------------------------------------------------------------------------------ | -------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| ✅  | 1. Arrays in settings could be changed after results were worked out from them | Changed activity had no effect until the network was sent to a worker            | No array in any settings can be changed, also after copying and pickling                |
| ✅  | 2. Very uneven activity defeats `SparseNetwork`                                | 48 million proposals, 6.5 s and 2.7 GiB for one day with 15,000 contacts         | Proposals and listed pairs are at most twice the contacts expected if everyone is there |
| ✅  | 3. A `block` below 1 leaves out contacts                                       | Every contact of a `Network`, and those of some groups only in a `SparseNetwork` | Both refuse it                                                                          |
| ✅  | 4. The script does not repeat the published comparison                         | No uneven activity, no absences and no whole experiments with `SparseNetwork`    | `speed.py --sparse 7` times every case in the plan for sparse networks                  |
| ✅  | 5. A manifest writes attendance out in full                                    | 40 MB for 100,000 people on 200 days                                             | The same checksum from 0.07 MB                                                          |

## Decisions

- **All settings, and not only `Network`.** `NetworkCell` had the same fault: it keeps the chances of recording, so changing the array given to `Reporting` changed the manifest and not the records. `Settings` in `arrays.py` is a base for every class of settings that holds arrays. It also replaces the code with which `Network` sent attendance to workers.
- **Pairs are sorted into proposed and listed one by one, and not group by group.** The review proposed drawing proposals in batches and a second method for uneven activity. Batches would limit the memory and not the time: 48 million proposals would still be drawn. Deciding for each pair limits both, and is one method for every network. Memory for a day then grows with its contacts, which have to be held anyway.
- **Draws of `SparseNetwork` change**, so this is version 0.6.0 and its manifest says `proposals 2`. All other draws, expected counts and descriptions of settings are the same to the last bit. That was checked for 416 results from networks, cells, epidemics and both engines.

## Review of the fixes

A review of the first version of these fixes found three faults. Each was reproduced, and has a test that failed before.

| Finding                                                                                                                                                     | Done                                                                                                                                            |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| The last group had no contacts in a `SparseNetwork` if its number was the largest of its integer type, such as 127 for `int8`. The sampler added one to it. | Both ends of a group are searched for without adding. `Network`, `Epidemic` and the summaries give the same for five integer types              |
| Arrays inside lists or tuples could be changed after copying or pickling                                                                                    | They are sent and closed like all others                                                                                                        |
| Networks pickled by version 0.5.0 failed on their next draw, and a `World` loaded without an error but could be changed                                     | Another version's settings are refused, with an error that says so. Moving them over would hide that a `SparseNetwork` now draws other contacts |

It also measured what the sampler keeps for partners. That grows with people times groups, and [the design](../design.md) now says so.

## Review

| Risk                                                                    | Resolution                                                                                                        |
| ----------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------- |
| Pickling forgets that an array is read-only                             | Arrays are closed again when settings arrive. Tested for pickling and both kinds of copy                          |
| The array behind a repeated one stays open                              | It is closed first. Tested                                                                                        |
| Someone relies on changing an array in place                            | It raises an error, and the docstring names `dataclasses.replace`. Nothing in this repository did                 |
| A list in a stage can still change                                      | Lists become tuples. Manifests describe both alike                                                                |
| Totals of activity overflow, or lose quiet people beside very loud ones | Totals are added up as logarithms, from the least active person up                                                |
| The new sampler is wrong in a way that only some networks show          | The chance of every history in 54 settings, the chance of each pair beside a dominant person, and expected counts |
