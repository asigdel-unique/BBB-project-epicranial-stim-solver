"""Electrode geometry and current-sharing generator.

Builds contact areas and current-weight vectors for bipolar and concentric
(4+1) epicranial stimulation layouts.

Coordinate convention
---------------------
Origin is at the center of the center contact.  All contacts lie in the
z = 0 plane (scalp surface).  The 4-contact return ring is placed on a
circle of radius ``ring_radius`` at 0°, 90°, 180°, 270°.
"""

from __future__ import annotations

import dataclasses
from typing import Literal

import numpy as np


@dataclasses.dataclass(frozen=True)
class Contact:
    """Single disc electrode contact."""
    x: float          # center x [m]
    y: float          # center y [m]
    radius: float     # contact radius [m]
    area: float       # pi * radius^2 [m^2]
    current: float    # signed current [A], positive = anode


@dataclasses.dataclass(frozen=True)
class ArrayLayout:
    """Complete electrode array."""
    name: str
    contacts: tuple[Contact, ...]
    total_current: float       # magnitude of injected current [A]
    duration: float            # stimulation duration [s]
    total_charge: float        # total_current * duration [C]

    @property
    def n_contacts(self) -> int:
        return len(self.contacts)

    def charge_density_per_contact(self) -> np.ndarray:
        """Charge density |Q|/A for each contact [C/m^2]."""
        return np.array([
            abs(c.current) * self.duration / c.area for c in self.contacts
        ])

    def current_density_per_contact(self) -> np.ndarray:
        """Average current density |I|/A for each contact [A/m^2]."""
        return np.array([abs(c.current) / c.area for c in self.contacts])


def _disc_area(radius: float) -> float:
    return np.pi * radius ** 2


def build_bipolar(
    anode_radius: float = 2.0e-3,
    cathode_radius: float = 2.0e-3,
    separation: float = 10.0e-3,
    total_current: float = 1.0e-3,
    duration: float = 300.0,
) -> ArrayLayout:
    """Standard bipolar pair separated along x-axis.

    Parameters
    ----------
    anode_radius, cathode_radius : float
        Contact radii [m].
    separation : float
        Center-to-center distance [m].
    total_current : float
        Injected current magnitude [A].
    duration : float
        Stimulation duration [s].
    """
    anode = Contact(
        x=-separation / 2, y=0.0,
        radius=anode_radius, area=_disc_area(anode_radius),
        current=total_current,
    )
    cathode = Contact(
        x=separation / 2, y=0.0,
        radius=cathode_radius, area=_disc_area(cathode_radius),
        current=-total_current,
    )
    return ArrayLayout(
        name="bipolar",
        contacts=(anode, cathode),
        total_current=total_current,
        duration=duration,
        total_charge=total_current * duration,
    )


def build_concentric_4plus1(
    center_radius: float = 2.0e-3,
    ring_radius: float = 10.0e-3,
    return_contact_radius: float = 2.0e-3,
    total_current: float = 1.0e-3,
    duration: float = 300.0,
    current_sharing: Literal["equal", "area_weighted"] = "equal",
) -> ArrayLayout:
    """Concentric 4+1 ring array.

    Center contact is the cathode (stimulating).  Four return contacts
    sit on a ring and share the return current.

    Parameters
    ----------
    center_radius : float
        Center contact radius [m].
    ring_radius : float
        Distance from origin to each return contact center [m].
    return_contact_radius : float
        Radius of each return contact [m].
    total_current : float
        Total injected current magnitude [A].
    duration : float
        Stimulation duration [s].
    current_sharing : {"equal", "area_weighted"}
        How to split return current among the four outer contacts.
    """
    center = Contact(
        x=0.0, y=0.0,
        radius=center_radius, area=_disc_area(center_radius),
        current=-total_current,
    )

    angles = np.array([0.0, np.pi / 2, np.pi, 3 * np.pi / 2])
    return_areas = np.full(4, _disc_area(return_contact_radius))

    if current_sharing == "equal":
        weights = np.full(4, 0.25)
    else:
        weights = return_areas / return_areas.sum()

    returns = []
    for i, angle in enumerate(angles):
        returns.append(Contact(
            x=ring_radius * np.cos(angle),
            y=ring_radius * np.sin(angle),
            radius=return_contact_radius,
            area=return_areas[i],
            current=total_current * weights[i],
        ))

    return ArrayLayout(
        name="concentric_4plus1",
        contacts=(center, *returns),
        total_current=total_current,
        duration=duration,
        total_charge=total_current * duration,
    )


def contact_positions(layout: ArrayLayout) -> np.ndarray:
    """Return (N, 2) array of contact (x, y) positions [m]."""
    return np.array([(c.x, c.y) for c in layout.contacts])


def contact_currents(layout: ArrayLayout) -> np.ndarray:
    """Return (N,) array of signed contact currents [A]."""
    return np.array([c.current for c in layout.contacts])
