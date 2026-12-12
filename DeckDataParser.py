import json
import re
from pathlib import Path
from typing import Any

import numpy as np


def _normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


class DeckDataParser:
    FEATURE_NAMES = [
        "avg_elixir",
        "avg_health",
        "num_spells",
        "var_elixir",
        "num_buildings",
        "prop_air_defense",
        "prop_group_cards",
        "num_splash_cards",
    ]

    def __init__(
        self,
        cards_json_path: str | Path,
        stats_json_path: str | Path,
        exclude_zero_hp_from_avg: bool = True,
    ):
        self.exclude_zero_hp_from_avg = exclude_zero_hp_from_avg
        self.card_lookup = self._build_lookup(cards_json_path, stats_json_path)

    def _load_stats_index(self, stats_json_path: str | Path) -> dict[str, dict[str, Any]]:
        with open(stats_json_path, "r", encoding="utf-8") as f:
            raw_stats = json.load(f)

        stats_index: dict[str, dict[str, Any]] = {}

        def _extract(node: Any) -> None:
            if isinstance(node, dict):
                for k, v in node.items():
                    if isinstance(v, dict) and ("hitpoints" in v or "rarity" in v):
                        stats_index[_normalize_name(k)] = v
                    else:
                        _extract(v)
            elif isinstance(node, list):
                for item in node:
                    if isinstance(item, dict) and ("hitpoints" in item or "rarity" in item):
                        identifier = (
                            item.get("key")
                            or item.get("name")
                            or item.get("sc_key")
                            or item.get("id")
                        )
                        if identifier is not None:
                            stats_index[_normalize_name(str(identifier))] = item
                    else:
                        _extract(item)

        _extract(raw_stats)
        return stats_index

    def _build_lookup(
        self, cards_json_path: str | Path, stats_json_path: str | Path
    ) -> dict[int, dict[str, Any]]:
        with open(cards_json_path, "r", encoding="utf-8") as f:
            cards_data = json.load(f)

        stats_index = self._load_stats_index(stats_json_path)
        lookup: dict[int, dict[str, Any]] = {}

        for card in cards_data:
            card_id = int(card["id"])

            # Attempt to match on key, name, or sc_key
            stats = None
            for field in ("key", "name", "sc_key"):
                val = card.get(field)
                if val and _normalize_name(val) in stats_index:
                    stats = stats_index[_normalize_name(val)]
                    break
            if stats is None:
                print(f"[WARN] No stats match for: id={card_id}, name={card.get('name')}")
                continue

            stats = stats or {}
            card_type = str(card.get("type") or stats.get("type") or "").lower()
            targets = str(stats.get("targets") or "").lower()
            attack_type = str(stats.get("attack_type") or "").lower()
            elixir_val = card.get("elixir")
            elixir = float(elixir_val) if elixir_val is not None else np.nan

            hp_val = stats.get("hitpoints")
            hitpoints = float(hp_val) if hp_val is not None else 0.0

            lookup[card_id] = {
                "elixir": elixir,
                "hitpoints": hitpoints,
                "is_spell": card_type == "spell",
                "is_building": card_type == "building",
                "is_air_defense": targets in {"air", "both", "air & ground"},
                "is_group_card": bool(stats.get("groupCard", False)),
                "is_splash": attack_type in {"splash", "area"},
            }

        return lookup

    def parse_deck(self, card_ids: np.ndarray) -> dict[str, float]:
        ids = np.asarray(card_ids).ravel()
        if ids.shape[0] != 8:
            raise ValueError(f"Expected 8 card IDs, got {ids.shape[0]}.")

        try:
            cards = [self.card_lookup[int(cid)] for cid in ids]
        except KeyError as e:
            raise KeyError(f"Card ID {e.args[0]} not found in lookup table.") from e

        elixirs = np.array([c["elixir"] for c in cards], dtype=float)
        hitpoints = np.array([c["hitpoints"] for c in cards], dtype=float)

        if self.exclude_zero_hp_from_avg:
            valid_hp = hitpoints[hitpoints > 0]
            avg_health = float(np.mean(valid_hp)) if valid_hp.size > 0 else 0.0
        else:
            avg_health = float(np.mean(hitpoints))

        return {
            "avg_elixir": float(np.nanmean(elixirs)),
            "avg_health": avg_health,
            "num_spells": float(sum(c["is_spell"] for c in cards)),
            "var_elixir": float(np.nanvar(elixirs)),
            "num_buildings": float(sum(c["is_building"] for c in cards)),
            "prop_air_defense": float(sum(c["is_air_defense"] for c in cards)) / 8.0,
            "prop_group_cards": float(sum(c["is_group_card"] for c in cards)) / 8.0,
            "num_splash_cards": float(sum(c["is_splash"] for c in cards)),
        }

    def parse_deck_vector(self, card_ids: np.ndarray) -> np.ndarray:
        features = self.parse_deck(card_ids)
        return np.array([features[name] for name in self.FEATURE_NAMES], dtype=np.float64)

    def parse_batch(self, deck_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        valid_mask = np.zeros(deck_matrix.shape[0], dtype=bool)
        parsed_rows = []

        for i, deck in enumerate(deck_matrix):
            if all(int(cid) in self.card_lookup for cid in deck):
                parsed_rows.append(self.parse_deck_vector(deck))
                valid_mask[i] = True

        features = (
            np.vstack(parsed_rows)
            if parsed_rows
            else np.empty((0, len(self.FEATURE_NAMES)), dtype=np.float64)
        )
        return features, valid_mask