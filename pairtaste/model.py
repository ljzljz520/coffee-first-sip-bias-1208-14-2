"""Ballot storage model for the paired-tasting panel.

Complete ballots are packed into a single int key per ballot so that
replaying millions of records is a C-speed counting pass.  Ballots where
the taster missed a cup are invalid for statistics; they are kept in a
separate list so they can be listed on their own.
"""

from array import array
from dataclasses import dataclass

ORDER_AB = 0  # sample A served in the first cup position
ORDER_BA = 1  # sample B served in the first cup position
CHOICE_FIRST = 0
CHOICE_SECOND = 1


@dataclass
class Flight:
    """One evaluated pair of samples."""

    id: int
    name: str
    kind: str  # 'same_pot' | 'control'
    sample_a: str
    sample_b: str
    serving_order: int = ORDER_AB  # order used for upcoming ballots

    def swap_serving_order(self) -> int:
        self.serving_order ^= 1
        return self.serving_order


class BallotLog:
    """Append-only log of ballots.

    keys:               packed int per complete ballot
    incomplete_flights: flight id per incomplete ballot (packed for counting)
    incomplete_records: full detail of each incomplete ballot for the UI
    """

    __slots__ = ("keys", "incomplete_flights", "incomplete_records")

    def __init__(self):
        self.keys = array("i")
        self.incomplete_flights = array("i")
        self.incomplete_records = []

    @staticmethod
    def pack(flight_id: int, order_idx: int, choice_idx: int) -> int:
        return (flight_id << 2) | (order_idx << 1) | choice_idx

    def append_complete(self, flight_id: int, order_idx: int, choice_idx: int) -> None:
        self.keys.append(self.pack(flight_id, order_idx, choice_idx))

    def append_incomplete(self, flight_id: int, record: dict) -> None:
        self.incomplete_flights.append(flight_id)
        self.incomplete_records.append(record)

    @property
    def n_complete(self) -> int:
        return len(self.keys)

    @property
    def n_incomplete(self) -> int:
        return len(self.incomplete_flights)
