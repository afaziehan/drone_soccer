"""All tunable parameters in one place."""
from dataclasses import dataclass


@dataclass
class Config:
    # --- processing resolution -------------------------------------------
    scale: float = 0.5               # frames are processed at this scale

    # --- stabilisation (handheld camera -> fixed reference frame) ---------
    orb_features: int = 4000
    ratio_test: float = 0.75
    ransac_thresh: float = 3.0
    min_inliers: int = 40            # below this, chain through previous frame
    reference_frame: int = 0
    stab_ref_ymax: float = 1.0       # only reference-frame features above this fraction of
                                     # the height are matched (exclude foreground spectators)

    # --- background / static-light model ----------------------------------
    bg_sample_step: int = 10         # every Nth frame used for background median
    static_led_freq: float = 0.20    # pixel lit in >20% of samples => fixed light
    static_dilate: int = 7
    static_near_px: int = 21         # zone around fixed lights ...
    max_static_overlap: float = 0.5  # ... blobs mostly inside it are rejected

    # --- goal rings --------------------------------------------------------
    ring_diameter_m: float = 0.40    # official ring diameter (regulation sec. 5)
    ring_search_factor: float = 2.2  # search window = factor * ring radius
    ring_max_offset: float = 1.0     # hoop centre may swing this many diameters
    white_s_max: int = 70
    white_v_min: int = 215
    red_s_min: int = 45
    red_v_min: int = 120
    goal_red_on: float = 0.45        # red fraction of ring pixels => "goal light"
    goal_red_off: float = 0.25
    goal_min_frames: int = 4         # min red-on duration (frames)
    goal_fill_gap: int = 10          # frames: bridge short gaps where the ring was not found
    goal_merge_gap_s: float = 0.6    # red blinks closer than this are one goal
    goal_min_separation_s: float = 1.0

    # --- drone detection ---------------------------------------------------
    led_s_min: int = 80
    led_v_min: int = 130
    fg_diff: int = 28
    close_kernel: int = 17
    min_blob_area: int = 60          # px at processing scale (after closing)
    max_blob_area: int = 12000
    merge_dist: float = 22.0         # merge blob centroids closer than this
    max_red_share: float = 0.8       # reject blobs that are (almost) pure red
    ring_exclude_px: int = 9         # dilation of lit-ring mask excluded from detection

    # --- tracking ------------------------------------------------------------
    max_match_dist: float = 70.0     # px per frame (processing scale)
    max_missed: int = 12             # frames a track may coast
    min_track_len: int = 8
    min_track_motion: float = 40.0   # px; tracks moving less are static artefacts

    # --- sequence analysis -----------------------------------------------------
    pre_goal_window_s: float = 5.0   # attacking sequence analysed before goal
    post_goal_window_s: float = 0.5
    striker_search_s: float = 1.2    # striker must be at ring within this
    defender_radius_ring: float = 3.0   # "pressure" radius in ring diameters
    contact_radius_ring: float = 0.6    # "contact" radius in ring diameters (~0.24 m)
    attempt_radius_ring: float = 1.2    # drone this close to ring => attempt
    attempt_cooldown_s: float = 1.5
    striker_max_dist_ring: float = 0.45  # striker must pass within this (ring diam.)
    team_mode: str = "none"            # 'none' | 'colour' (LED-colour clustering)

    # --- RO1 trajectory reconstruction --------------------------------------
    link_max_gap_s: float = 0.8         # fragments separated by <= this are linkable
    link_base_px: float = 35.0          # linking gate: base + per-frame growth (px, proc. scale)
    link_px_per_frame: float = 12.0
    link_gap_cost: float = 2.0          # cost per frame of gap
    link_colour_cost: float = 60.0      # cost per unit of LED colour difference
    max_interp_gap_s: float = 0.5       # gaps longer than this split a trajectory
    max_plausible_speed_ms: float = 8.0 # faster raw steps = identity swap -> split (calibrated m/s)
    min_traj_s: float = 1.0             # shorter flights are not analysed
    median_window: int = 5              # frames; running median against centroid spikes
    smooth_window_s: float = 0.50       # Savitzky-Golay window (position / velocity)
    acc_window_s: float = 0.70          # wider windows for higher derivatives
    jerk_window_s: float = 1.00
    ring_separation_m: float = 6.0      # real distance between the ring centres (organiser:
                                        # 8 x 4 m net, rings 1 m from each end, 6 m apart);
                                        # None -> uncalibrated image-plane model
    goal_inset_m: float = 1.0           # ring centre to end net
    field_width_m: float = 4.0
    drone_diameter_m: float = 0.20      # protective cage (regulation: up to 20 cm); size check only
    focal_fallback_px: float = 2050.0   # processing-scale focal length when it cannot be solved
                                        # (median of the solved values over all matches)
    # Recording setup of the dataset (Drone Soccer Malaysia Madani, Putrajaya, 4-6 Apr 2026):
    # DJI Osmo Pocket 4, 1920x1080, 3x digital zoom, hand-held on its gimbal, one video per match.
    # The focal length is still solved per match from the rings, because the exact crop of the
    # digital zoom and stabilisation is not stored in the video metadata.

    # --- RO2 / RO3 flight performance & movement patterns -------------------
    hover_speed_ms: float = 0.25        # below: hovering
    min_hover_s: float = 0.4            # hover episode used for hover-stability metric
    sprint_speed_ms: float = 1.5        # above: sprint
    vertical_ratio: float = 0.7         # |vz| >= ratio*speed -> climb / descend
    turn_rate_dps: float = 120.0        # above: turning manoeuvre
    turn_min_speed_ms: float = 0.5      # heading / turn rate only defined above this speed
    pattern_window_s: float = 1.5       # window length for movement-pattern clustering
    pattern_hover_share: float = 0.7   # windows hovering this much = hover pattern
    pattern_k_min: int = 3           # clusters of the moving windows
    pattern_k_max: int = 5
