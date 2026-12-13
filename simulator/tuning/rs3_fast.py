"""rs3 (2026-12-10): cheaper copy of a FirstLight game state for rollouts (NEW file; rs3_search.clone_fl is unchanged).

clone_fast(G, owner, share=True, empty_caches=True)
  Same deep copy as rs3_search.clone_fl, plus:
  share         the tensorizer's read-only catalogs / specs are shared, not copied (clone_fl already shares catalog,
                config, deck, card_costs and the seat's schema / vocab / decks);
  empty_caches  the tensorizer's memo dicts (*_cache: placement tensors keyed by id(rows) with an identity check, per
                frame lookups) start empty in the copy.  A copied entry can never hit anyway (its key is the id of the
                ORIGINAL object), so an empty cache only changes speed, not results.
"""
import copy

import rs3_search as R3          # noqa: F401  (registers mappingproxy as atomic for deepcopy)

SHARE_TZ = ("catalog", "config", "deck", "card_costs", "ability_id_by_vocab_id", "ability_catalog",
            "ability_ids_by_card", "card_specs", "deck_roles", "effect_catalog", "entity_archetype_catalog",
            "entity_form_to_base_card")
SHARE_SEAT = ("schema", "vocab", "s", "voc", "H", "deck", "opp_deck", "flags")


def clone_fast(G, owner, share=True, empty_caches=True):
    memo = {id(G.B): owner}
    keep = []
    tz = G.tz
    if tz is not None:
        d = tz.__dict__
        names = SHARE_TZ if share else SHARE_TZ[:5]
        for nm in names:
            v = d.get(nm)
            if v is not None:
                memo[id(v)] = v
                keep.append(v)
        if empty_caches:
            for nm, v in d.items():
                if nm.endswith("_cache") and isinstance(v, dict):
                    memo[id(v)] = type(v)()
                    keep.append(v)
    if G.seat is not None:
        d = G.seat.__dict__
        for nm in SHARE_SEAT:
            v = d.get(nm)
            if v is not None:
                memo[id(v)] = v
                keep.append(v)
    Gc = copy.deepcopy(G, memo)
    Gc.seat.__dict__.pop("to_crforge", None)
    return Gc
