"""Canonical ELRP wire serializer and communication accounting."""
from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum
from typing import Sequence


class WireState(IntEnum):
    IDLE = 0
    REQUEST = 1
    HOLD = 2
    RELEASE = 3
    TIMEOUT_HALT = 4
    PREPARE = 5


@dataclass(frozen=True)
class ProtocolMessage:
    source: int
    position: tuple[int, int]
    goal: tuple[int, int]
    wait_age: int
    token: float
    state: WireState
    resource_id: int | None
    timer: int
    proposal: int
    commitment: tuple[int, ...] = ()


_BASE = struct.Struct("!HBBBBHfBHBB")


def serialize_message(message: ProtocolMessage) -> bytes:
    """Serialize to exactly 17 + K bytes, where K is commitment length."""
    for coordinate in (*message.position, *message.goal):
        if not 0 <= coordinate <= 255:
            raise ValueError("wire coordinates require uint8")
    if any(not 0 <= action <= 255 for action in message.commitment):
        raise ValueError("commitment actions require uint8")
    base = _BASE.pack(
        message.source,
        message.position[0], message.position[1],
        message.goal[0], message.goal[1],
        message.wait_age,
        message.token,
        int(message.state),
        0xFFFF if message.resource_id is None else message.resource_id,
        message.timer,
        message.proposal,
    )
    return base + bytes(message.commitment)


def communication_load(payloads: Sequence[bytes], neighbor_sets: Sequence[Sequence[int]]) -> dict[str, object]:
    if len(payloads) != len(neighbor_sets):
        raise ValueError("one neighbor set is required per sender")
    for sender, neighbors in enumerate(neighbor_sets):
        if sender in neighbors:
            raise ValueError("communication neighbor sets must exclude self")
    tx_by_agent = tuple(len(payload) for payload in payloads)
    rx_by_agent = tuple(
        sum(len(payloads[sender]) for sender, recipients in enumerate(neighbor_sets) if receiver in recipients)
        for receiver in range(len(payloads))
    )
    return {
        "payload_bytes": tx_by_agent,
        "transmit_bytes_by_agent": tx_by_agent,
        "global_transmit_bytes": sum(tx_by_agent),
        "receive_bytes_by_agent": rx_by_agent,
        "global_receive_bytes": sum(rx_by_agent),
        "messages_transmitted": len(payloads),
        "receiver_deliveries": sum(len(n) for n in neighbor_sets),
    }
