"""Side-by-side table of calib_stats outputs.  python calib_compare.py out/calib_phone.json out/calib_sim_X.json ..."""
import json
import sys

S = [json.load(open(p)) for p in sys.argv[1:]]
med = lambda v: "-" if v is None else (f"{v[0]:g} [{v[1]:g},{v[2]:g}] m{v[3]:g}" if isinstance(v, list) and len(v) == 5 else str(v))
ROWS = ["n_used", "lost", "lost_0_3", "crowns_for", "crowns_against", "end_s", "dmg_princess", "hog_plays_per_game",
        "hog_plays_per_min", "plays_per_min", "elixir_spent_per_min", "first_decision_tick_s", "first_own_play_s",
        "leak_phone_method_per_game", "time_share_at_10_ticklens", "sim_true_leak_per_game", "sim_true_cap_time_share",
        "opp_plays_known_to_model_per_min", "first_trainer_instance_s", "nonbat_instance_k_time_median",
        "nonbat_instance_k_y_median", "nonbat_instance_gap_s", "nonbat_instance_gap_share_lt3",
        "share_of_ticks_with_trainer_unit_on_our_half", "threat_episode_duration_s", "trainer_instances_per_min",
        "threat_episodes_ge3_per_game", "threat_episode_cost_ge3", "threat_episode_cost_ge9", "threat_episode_share_ge9",
        "big_push_own_plays", "big_push_own_elixir", "big_push_plays_same_lane_all", "big_push_troop_plays_same_lane",
        "big_push_troop_plays_d_threat", "first_push_ge8_start_s", "first_push_ge8_right_share", "first4_episodes_RRRR_LLLL_share_of_games",
        "sim_first_own_tower_t", "sim_true_trainer_plays_per_min", "sim_true_trainer_plays_per_game_by_kind"]
print("stat | " + " | ".join(s["label"] for s in S))
for k in ROWS:
  print(k + " | " + " | ".join(med(s.get(k)) if not isinstance(s.get(k), float) else f"{s[k]:.3f}" for s in S))
for k in ("elixir_at_ticks", "after_hog", "baseline_windows", "after_bridge_troop", "trainer_instance_first_seen_zone_share",
          "trainer_instances_per_game_by_class", "cards_per_game", "after_hog_new_in_lane_class", "after_hog_new_in_lane_y"):
  for s in S:
    d = s.get(k) or {}
    print(f"{k} [{s['label']}] " + " ".join(f"{a}={(round(b, 3) if isinstance(b, float) else b)}" for a, b in d.items()))
print("after_hog_new_in_lane_delay_s | " + " | ".join(med(s.get("after_hog_new_in_lane_delay_s")) for s in S))
