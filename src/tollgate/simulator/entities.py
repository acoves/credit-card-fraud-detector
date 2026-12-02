"""Synthetic customer, card, and merchant entity generation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

MCC_CODES = (
    "5411",  # Grocery stores
    "5812",  # Restaurants
    "5912",  # Drug stores
    "5541",  # Service stations
    "5999",  # Miscellaneous retail
    "5732",  # Electronics
    "5651",  # Clothing
    "4121",  # Taxis / rideshare
    "5311",  # Department stores
    "7011",  # Lodging
    "5942",  # Book stores
    "5814",  # Fast food
)

# Spain approximate geographic bounding box
LAT_MIN, LAT_MAX = 36.0, 43.7
LON_MIN, LON_MAX = -9.3, 3.3


@dataclass(frozen=True)
class Entities:
    """Vectorized customer/card and merchant tables."""

    n_customers: int
    customer_ids: NDArray[np.str_]
    card_ids: NDArray[np.str_]
    cust_lat: NDArray[np.float64]
    cust_lon: NDArray[np.float64]
    cust_mean_amount: NDArray[np.float64]
    cust_tx_per_day: NDArray[np.float64]
    cust_device_ids: NDArray[np.str_]
    cust_local_merchants: list[NDArray[np.int64]]

    n_merchants: int
    merchant_ids: NDArray[np.str_]
    merch_lat: NDArray[np.float64]
    merch_lon: NDArray[np.float64]
    merch_mcc: NDArray[np.str_]
    merch_channel: NDArray[np.str_]
    ecom_merchant_indices: NDArray[np.int64]


def _haversine_matrix(
    lat1: NDArray[np.float64],
    lon1: NDArray[np.float64],
    lat2: NDArray[np.float64],
    lon2: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute pairwise haversine distances (km) between N points and M points."""
    r_earth = 6371.0
    lat1_r = np.radians(lat1)[:, None]
    lon1_r = np.radians(lon1)[:, None]
    lat2_r = np.radians(lat2)[None, :]
    lon2_r = np.radians(lon2)[None, :]
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    res: NDArray[np.float64] = np.asarray(
        2.0 * r_earth * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))), dtype=np.float64
    )
    return res


def generate_entities(
    n_customers: int,
    n_merchants: int,
    rng: np.random.Generator,
) -> Entities:
    """Create deterministic synthetic customers, cards, and merchants."""
    customer_ids = np.array([f"cust_{i + 1:05d}" for i in range(n_customers)])
    card_ids = np.array([f"card_{i + 1:05d}" for i in range(n_customers)])
    cust_lat = rng.uniform(LAT_MIN, LAT_MAX, size=n_customers)
    cust_lon = rng.uniform(LON_MIN, LON_MAX, size=n_customers)
    cust_mean_amount = np.exp(rng.normal(loc=3.3, scale=0.65, size=n_customers))
    cust_tx_per_day = rng.uniform(0.5, 4.0, size=n_customers)
    cust_radius_km = rng.uniform(15.0, 60.0, size=n_customers)
    cust_device_ids = np.array([f"dev_{i + 1:05d}" for i in range(n_customers)])

    merchant_ids = np.array([f"m_{i + 1:04d}" for i in range(n_merchants)])
    merch_lat = rng.uniform(LAT_MIN, LAT_MAX, size=n_merchants)
    merch_lon = rng.uniform(LON_MIN, LON_MAX, size=n_merchants)
    merch_mcc = np.asarray(rng.choice(MCC_CODES, size=n_merchants), dtype=np.str_)
    merch_channel = np.asarray(
        rng.choice(["pos", "ecommerce"], size=n_merchants, p=[0.65, 0.35]), dtype=np.str_
    )

    pos_mask = merch_channel == "pos"
    ecom_indices = np.flatnonzero(~pos_mask).astype(np.int64)
    if len(ecom_indices) == 0:
        merch_channel[-1] = "ecommerce"
        pos_mask = merch_channel == "pos"
        ecom_indices = np.flatnonzero(~pos_mask).astype(np.int64)

    dists = _haversine_matrix(cust_lat, cust_lon, merch_lat, merch_lon)
    cust_local_merchants: list[NDArray[np.int64]] = []
    for c_idx in range(n_customers):
        eligible = np.flatnonzero(pos_mask & (dists[c_idx] <= cust_radius_km[c_idx]))
        if len(eligible) == 0:
            # Fallback to nearest POS merchants if radius is sparse.
            pos_idx = np.flatnonzero(pos_mask)
            if len(pos_idx) > 0:
                nearest = pos_idx[np.argsort(dists[c_idx, pos_idx])[:3]]
                eligible = nearest
            else:
                eligible = ecom_indices
        cust_local_merchants.append(eligible.astype(np.int64))

    return Entities(
        n_customers=n_customers,
        customer_ids=customer_ids,
        card_ids=card_ids,
        cust_lat=cust_lat,
        cust_lon=cust_lon,
        cust_mean_amount=cust_mean_amount,
        cust_tx_per_day=cust_tx_per_day,
        cust_device_ids=cust_device_ids,
        cust_local_merchants=cust_local_merchants,
        n_merchants=n_merchants,
        merchant_ids=merchant_ids,
        merch_lat=merch_lat,
        merch_lon=merch_lon,
        merch_mcc=merch_mcc,
        merch_channel=merch_channel,
        ecom_merchant_indices=ecom_indices,
    )
