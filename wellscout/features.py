"""Spatial feature engineering for exploration prospectivity."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .config import FeatureConfig

FEATURE_COLUMNS: list[str] = [
    "dist_discovery_km",
    "dist_dry_km",
    "dist_producer_km",
    "dist_producing_field_km",
    "local_success_rate",
    "local_exploration_density",
    "production_weighted_nb",
    "producer_density",
    "water_depth_m",
    "neighbour_depth_m",
    "formation_success_rate",
]

FEATURE_LABELS: dict[str, str] = {
    "dist_discovery_km": "Distance to nearest discovery (km)",
    "dist_dry_km": "Distance to nearest dry hole (km)",
    "dist_producer_km": "Distance to nearest producing well (km)",
    "dist_producing_field_km": "Distance to nearest producing field (km)",
    "local_success_rate": "Kernel-weighted local success rate",
    "local_exploration_density": "Kernel exploration well density",
    "production_weighted_nb": "Production-weighted neighbourhood",
    "producer_density": "Kernel producing-well density",
    "water_depth_m": "Water depth (m, interpolated)",
    "neighbour_depth_m": "Median depth of nearby exploration wells (m)",
    "formation_success_rate": "Success rate of the locally dominant formation",
}

_FAR_KM = 500.0
_FAR_M = _FAR_KM * 1000.0


def _xy(df: pd.DataFrame) -> np.ndarray:
    return np.column_stack([df["x"].to_numpy(float), df["y"].to_numpy(float)])


def _nearest_km(
    tree: cKDTree | None,
    pts: np.ndarray,
    excluded: list[np.ndarray] | None = None,
    ref_index: np.ndarray | None = None,
) -> np.ndarray:
    """Distance in km from each query point to the nearest reference point.

    excluded optionally lists, per query point, reference indices (in tree order) that must
    be ignored, for example the query well itself or wells in the same field.
    ref_index maps tree order back to the index space used by excluded.
    """
    n = len(pts)
    if tree is None or tree.n == 0:
        return np.full(n, _FAR_KM)
    k = min(8, tree.n)
    while True:
        dist, idx = tree.query(pts, k=k)
        dist = np.asarray(dist).reshape(n, k)
        idx = np.asarray(idx).reshape(n, k)
        out = np.full(n, np.nan)
        unresolved = 0
        for i in range(n):
            for j in range(k):
                if not np.isfinite(dist[i, j]):
                    continue
                ref = idx[i, j] if ref_index is None else ref_index[idx[i, j]]
                if excluded is not None and ref in excluded[i]:
                    continue
                out[i] = dist[i, j]
                break
            if np.isnan(out[i]):
                unresolved += 1
        if unresolved == 0 or k == tree.n:
            break
        k = min(tree.n, k * 4)
    out = np.where(np.isfinite(out), out, _FAR_M)
    return np.minimum(out / 1000.0, _FAR_KM)


class FeatureBuilder:
    """Build neighbourhood features for arbitrary query locations.

    Reference layers:
      * labelled exploration wells (discoveries and dry holes),
      * producing development wells,
      * fields with cumulative production,
      * all wellbores, used only to interpolate water depth.

    When features are computed for wells that are themselves part of the reference
    layers, pass self_ids so each well is excluded from its own neighbourhood.
    """

    def __init__(
        self,
        exploration: pd.DataFrame,
        producers: pd.DataFrame,
        field_production: pd.DataFrame,
        all_wells: pd.DataFrame,
        config: FeatureConfig | None = None,
    ) -> None:
        self.config = config or FeatureConfig()
        self.exploration = exploration.reset_index(drop=True)
        self.producers = producers.reset_index(drop=True)
        self.fields = field_production.reset_index(drop=True)
        self.all_wells = all_wells.reset_index(drop=True)

        self.ex_xy = _xy(self.exploration)
        self.ex_ids = self.exploration["wellbore_id"].to_numpy()
        self.ex_label = self.exploration["label"].to_numpy(int)
        self.ex_depth = self.exploration["depth_m"].to_numpy(float)
        self.ex_formation = self.exploration["formation_at_td"].fillna("").astype(str).to_numpy()
        self.base_rate = float(self.ex_label.mean()) if len(self.ex_label) else 0.5

        disc = self.ex_label == 1
        self.disc_tree = cKDTree(self.ex_xy[disc]) if disc.any() else None
        self.dry_tree = cKDTree(self.ex_xy[~disc]) if (~disc).any() else None
        self.ex_tree = cKDTree(self.ex_xy) if len(self.ex_xy) else None
        self.prod_tree = cKDTree(_xy(self.producers)) if len(self.producers) else None
        self.prod_xy = _xy(self.producers) if len(self.producers) else np.zeros((0, 2))
        self.prod_field = self.producers["field"].fillna("").astype(str).str.upper().to_numpy()
        producing = self.fields[self.fields["cumulative_oe_mill_sm3"] > 0]
        self.field_tree = cKDTree(_xy(producing)) if len(producing) else None
        self.producing_field_names = producing["field"].astype(str).str.upper().to_numpy()
        self.field_xy = _xy(self.fields) if len(self.fields) else np.zeros((0, 2))
        self.field_names = self.fields["field"].astype(str).str.upper().to_numpy()
        self.field_weight = np.log1p(self.fields["cumulative_oe_mill_sm3"].to_numpy(float))

        disc_idx = np.flatnonzero(disc)
        dry_idx = np.flatnonzero(~disc)
        self.disc_index = disc_idx
        self.dry_index = dry_idx

        wd = self.all_wells[np.isfinite(self.all_wells["water_depth_m"].to_numpy(float))]
        self.wd_tree = cKDTree(_xy(wd)) if len(wd) else None
        self.wd_values = wd["water_depth_m"].to_numpy(float)
        self.wd_ids = wd["wellbore_id"].to_numpy()

        self._formation_rate = self._formation_success_rates()

    def _formation_success_rates(self) -> dict[str, float]:
        rates: dict[str, float] = {}
        prior = self.config.success_prior_strength
        frame = pd.DataFrame({"f": self.ex_formation, "y": self.ex_label})
        frame = frame[frame["f"] != ""]
        for name, grp in frame.groupby("f"):
            rates[str(name)] = float((grp["y"].sum() + prior * self.base_rate) / (len(grp) + prior))
        return rates

    def _kernel(self, d_m: np.ndarray) -> np.ndarray:
        bw = self.config.bandwidth_km * 1000.0
        return np.exp(-0.5 * (d_m / bw) ** 2)

    def transform(
        self,
        x: np.ndarray,
        y: np.ndarray,
        self_ids: np.ndarray | None = None,
        self_fields: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Compute features at the given projected coordinates.

        self_ids marks query points that are labelled exploration wells, so each well is
        left out of its own neighbourhood. self_fields gives the field each of those wells
        belongs to (empty string if none). Producing wells and field production attached to
        that field are ignored for the well, because they exist only because the well (or a
        neighbouring well on the same structure) made the discovery.
        """
        pts = np.column_stack([np.asarray(x, float), np.asarray(y, float)])
        n = len(pts)
        exclude = self_ids is not None
        out: dict[str, np.ndarray] = {}

        own_ex: list[set[int]] | None = None
        own_field: list[str] = [""] * n
        if exclude:
            own_ex = [set(np.flatnonzero(self.ex_ids == sid).tolist()) for sid in self_ids]
            if self_fields is not None:
                own_field = [str(f).strip().upper() for f in self_fields]

        out["dist_discovery_km"] = _nearest_km(self.disc_tree, pts, own_ex, self.disc_index)
        out["dist_dry_km"] = _nearest_km(self.dry_tree, pts, own_ex, self.dry_index)

        prod_excl = None
        field_excl = None
        if exclude:
            prod_excl = [
                set(np.flatnonzero(self.prod_field == f).tolist()) if f else set()
                for f in own_field
            ]
            field_excl = [
                set(np.flatnonzero(self.producing_field_names == f).tolist()) if f else set()
                for f in own_field
            ]
        out["dist_producer_km"] = _nearest_km(self.prod_tree, pts, prod_excl)
        out["dist_producing_field_km"] = _nearest_km(self.field_tree, pts, field_excl)

        radius = max(4.0 * self.config.bandwidth_km, self.config.formation_radius_km) * 1000.0
        succ_num = np.zeros(n)
        succ_den = np.zeros(n)
        depth_med = np.full(n, np.nan)
        formation_rate = np.full(n, self.base_rate)
        if self.ex_tree is not None:
            neighbours = self.ex_tree.query_ball_point(pts, r=radius)
            k_form = self.config.nearest_formations
            form_radius = self.config.formation_radius_km * 1000.0
            for i, idx in enumerate(neighbours):
                idx_arr = np.asarray(idx, dtype=int)
                if exclude and len(idx_arr):
                    idx_arr = idx_arr[self.ex_ids[idx_arr] != self_ids[i]]
                if not len(idx_arr):
                    continue
                d = np.hypot(*(self.ex_xy[idx_arr] - pts[i]).T)
                w = self._kernel(d)
                succ_num[i] = float(np.sum(w * self.ex_label[idx_arr]))
                succ_den[i] = float(np.sum(w))
                depths = self.ex_depth[idx_arr]
                depths = depths[np.isfinite(depths)]
                if len(depths):
                    depth_med[i] = float(np.median(depths))
                near = np.argsort(d)[:k_form]
                near = near[d[near] <= form_radius]
                votes: dict[str, float] = {}
                for j in near:
                    f = self.ex_formation[idx_arr[j]]
                    if f:
                        votes[f] = votes.get(f, 0.0) + 1.0 / (1.0 + d[j] / 1000.0)
                if votes:
                    dominant = max(votes, key=lambda key: votes[key])
                    formation_rate[i] = self._formation_rate.get(dominant, self.base_rate)
        prior = self.config.success_prior_strength
        out["local_success_rate"] = (succ_num + prior * self.base_rate) / (succ_den + prior)
        out["local_exploration_density"] = succ_den
        fallback_depth = float(np.nanmedian(self.ex_depth)) if len(self.ex_depth) else 0.0
        out["neighbour_depth_m"] = np.where(np.isfinite(depth_med), depth_med, fallback_depth)
        out["formation_success_rate"] = formation_rate

        prod_nb = np.zeros(n)
        if len(self.field_xy):
            for start in range(0, n, 2000):
                chunk = pts[start : start + 2000]
                d = np.hypot(
                    chunk[:, None, 0] - self.field_xy[None, :, 0],
                    chunk[:, None, 1] - self.field_xy[None, :, 1],
                )
                weights = np.broadcast_to(self.field_weight, d.shape).copy()
                if exclude:
                    for r in range(len(chunk)):
                        f = own_field[start + r]
                        if f:
                            weights[r, self.field_names == f] = 0.0
                prod_nb[start : start + 2000] = np.sum(self._kernel(d) * weights, axis=1)
        out["production_weighted_nb"] = prod_nb

        prod_density = np.zeros(n)
        if self.prod_tree is not None:
            lists = self.prod_tree.query_ball_point(pts, r=4.0 * self.config.bandwidth_km * 1000.0)
            for i, idx in enumerate(lists):
                idx_arr = np.asarray(idx, dtype=int)
                if exclude and len(idx_arr) and own_field[i]:
                    idx_arr = idx_arr[self.prod_field[idx_arr] != own_field[i]]
                if len(idx_arr):
                    d = np.hypot(*(self.prod_xy[idx_arr] - pts[i]).T)
                    prod_density[i] = float(np.sum(self._kernel(d)))
        out["producer_density"] = prod_density

        water = np.full(n, np.nan)
        if self.wd_tree is not None:
            k = min(6, self.wd_tree.n)
            dist, idx = self.wd_tree.query(pts, k=k)
            dist = np.asarray(dist).reshape(n, k)
            idx = np.asarray(idx).reshape(n, k)
            for i in range(n):
                dd, ii = dist[i], idx[i]
                if exclude:
                    keep = self.wd_ids[ii] != self_ids[i]
                    if keep.any():
                        dd, ii = dd[keep], ii[keep]
                w = 1.0 / np.maximum(dd, 1.0) ** 2
                water[i] = float(np.sum(w * self.wd_values[ii]) / np.sum(w))
        median_wd = float(np.nanmedian(self.wd_values)) if len(self.wd_values) else 0.0
        out["water_depth_m"] = np.where(np.isfinite(water), water, median_wd)

        return pd.DataFrame({c: out[c] for c in FEATURE_COLUMNS})
