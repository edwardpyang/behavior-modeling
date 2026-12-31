"""Compare networks of made-up people with engines that know less about who meets whom."""

from dataclasses import replace

import numpy as np
from scipy.special import expit, logit

from socialsim.arrays import Array, Generator
from socialsim.network import Network

HALVINGS = 60
MATCHED = 1e-9  # Largest relative difference between totals that count as equal.


def uneven_activity(people: int, shape: float, generator: Generator) -> Array:
    """Draw one weight per person with an average of one. A small ``shape`` makes a few people account for most contacts."""
    weights: Array = generator.gamma(shape, 1 / shape, people) + np.finfo(float).tiny
    return weights


def match_totals(network: Network, activity: Array) -> tuple[Network, list[tuple[str, str]]]:
    """Give people these weights and lower or raise each chance so that expected contacts stay as they are.

    Also return the pairs of groups in which no two people can meet, which have nothing to match. Everyone must be
    present every day. Chances of 0 and 1 stay as they are.
    """
    if not network.present.all() or network.activity is not None:
        raise ValueError("start from people who are always present and equally active")
    day = replace(network, present=network.present[:1])
    target = day.expected()[0]
    people = np.bincount(network.group, minlength=len(network.groups))
    possible = np.outer(people, people) - np.diag(people)
    base, effort = logit(network.probability), 2 * np.abs(np.log(activity)).max()
    low, high = base - effort, base + effort  # Even the most and the least active pair lie between these.
    for _ in range(HALVINGS):
        middle = (low + high) / 2
        short = replace(day, probability=expit(middle), activity=activity).expected()[0] < target
        low, high = np.where(short, middle, low), np.where(short, high, middle)
    matched = replace(network, probability=expit((low + high) / 2), activity=activity)
    if not np.allclose(matched.expected()[0], target, rtol=MATCHED, atol=0):
        raise ValueError("these weights are too uneven to match the totals")
    unmatched = [(network.groups[one], network.groups[other]) for one, other in zip(*np.nonzero(np.triu(possible == 0)), strict=True)]
    return matched, unmatched
