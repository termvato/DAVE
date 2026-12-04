"""Collect the audit's proposed corrections into photoreal/corrections.json (values with their evidence)."""
import json
import sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import *  # noqa: E402,F403
from rc_engine import cell  # noqa: E402

BASE_Z = cell.BASE_Z
side = {}
for cam in ("left", "right"):
    c = json.loads((TMP / f"calib_{cam}_lag1.json").read_text())
    c0 = json.loads((TMP / f"calib_{cam}_lag0.json").read_text())
    pos = np.array(c["world_pos"]) - [0, 0, BASE_Z]
    side[cam] = {
        "pos_base_frame": pos.round(4).tolist(), "xyaxes": np.round(c["xyaxes"], 5).tolist(), "fovy": c["fovy"],
        "cell_json_pos": cell.CELL["cameras"][cam]["pos"],
        "correction": {"rotation_deg": round(c["rotation_deg"], 2), "translation_mm": round(c["translation_mm"], 1),
                       "world_shift_mm": ((pos - np.array(cell.CELL["cameras"][cam]["pos"])) * 1000).round(1).tolist()},
        "score": {"robot_silhouette_soft_iou_test": [round(c["test_iou"][0], 3), round(c["test_iou"][1], 3)]},
        "repeatability": f"lag 0 fit: {c0['rotation_deg']:.2f} deg, {c0['translation_mm']:.0f} mm; fovy free: within 2.3 deg of 54.9, no score gain",
        "evidence": "photoreal/audit/calib_side.py: Nelder-Mead on the robot silhouette (moving foreground vs MuJoCo "
                    "segmentation) over 87 train / 87 test frames of policy-rollout episodes 59-89, joint states lagged 1 frame",
    }
w_nom = json.loads((TMP / "calib_wrist.json").read_text())
w_sh = json.loads((TMP / "calib_wrist_shifted.json").read_text())
out = {
    "description": "Proposed corrections to the organisers' cell (rc_engine/assets/cell/cell.json, embodiment.py), from "
                   "the sim-vs-real audit of 28 Nov 2026 (docs/research/research_sim_vs_real_20261128.md). Frame: robot base "
                   "(UR base_link), metres, as cell.json. Each entry has its evidence and confidence.",
    "side_cameras": side,
    "fixture": {
        "cell_json_nominal": cell.FIXTURE_NOMINAL,
        "proposed_for_training": {"xy": [0.57, 0.006], "yaw_deg": -89.5, "randomise_x_m": [0.54, 0.60]},
        "image_estimate": {"xy": [0.548, 0.005], "yaw_deg": -89.4,
                           "evidence": "wrist fit at the home pose with the organisers' wrist mount: x 0.5455 +- 0.0019, "
                                       "y 0.0033 +- 0.0023, yaw -88.6 +- 0.9 (30 episodes, IoU 0.61 -> 0.92); robot-"
                                       "calibrated side cameras prefer x 0.548 to 0.594 (right camera joint fit robot IoU "
                                       "0.355 vs 0.325); organisers' own scan has the fixture footprint 9 % over the CAD"},
        "fk_estimate": {"evidence": "joint states while the nut is seated: pad midpoint x 0.651-0.659, between the "
                                    "hex_m30 pocket at cell.json (0.6715) and at the shifted pose (0.6255)"},
        "confidence": "conflicting: measure base-centre to fixture-centre with a tape at the venue",
        "between_episodes": "stable: std 1.9 mm (x), 2.3 mm (y), 0.9 deg (yaw) over 30 clean wrist fits",
    },
    "scene_scale": {
        "organisers_scan_over_metric": {"fixture_footprint": [round(0.2725 / 0.250, 3), round(0.2499 / 0.230, 3)],
                                        "charuco_squares": 1.044, "table_height_vs_our_lidar": round(0.802 / 0.7397, 3),
                                        "table_size_vs_our_lidar": [round(2.5473 / 2.3319, 3), round(1.0639 / 1.0034, 3)]},
        "table_if_descaled_by_1.0842": {"height": 0.740, "size": [2.349, 0.981], "centre_xy": [0.573, 0.033],
                                         "table_z_in_base": -0.1725},
        "table_z_in_base_bound": "fingertips never go below 7.3 mm above the sim table in 90 episodes, so the real "
                                 "table is at most 7 mm higher in the base frame than cell.json (-0.187); -0.1725 is "
                                 "not excluded only if the fingertips never touched",
    },
    "wrist_camera": {
        "organisers": {"fovy": 61.1, "table_edge_row_home": 274, "real_table_edge_row_home": 281.2},
        "fit_fixture_nominal": {k: w_nom[k] for k in ("rotation_deg", "translation_mm", "fovy", "train_iou", "test_iou",
                                                         "cam_pos_in_body", "xyaxes_in_body")},
        "fit_fixture_shifted": {k: w_sh[k] for k in ("rotation_deg", "translation_mm", "fovy", "train_iou", "test_iou",
                                                        "cam_pos_in_body", "xyaxes_in_body")},
        "recommendation": "keep the organisers' mount; both fits trade a 40-49 mm translation for rotation and move "
                          "the table edge to rows 288 / 265 (real 281): not identified. Lens distortion: none "
                          "measurable (straight table edge bows 0.1 px), pinhole is right.",
    },
    "timing": {"image_lag_s": 0.05, "evidence": "robot-silhouette IoU peaks at +1 frame (images 50 ms older than "
                                                 "joint states) in both side cameras on fast frames (0.74 rad/s)"},
    "gripper": {"real_open_value": 0.802, "sim_open_value": 1.0,
                "evidence": "observation.state gripper max 0.802 except a few first frames at 1.0; action max 0.800"},
    "colours_srgb_median": json.loads((TMP / "colour_stats.json").read_text()),
}
(HERE.parent / "corrections.json").write_text(json.dumps(out, indent=1))
print("written", HERE.parent / "corrections.json")
