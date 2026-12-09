# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils

from isaaclab.assets import ArticulationCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.actuators import DCMotorCfg

from isaaclab.envs import DirectRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import CurriculumManager, CurriculumTermCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, MultiMeshRayCasterCfg, RayCasterCfg, patterns
from isaaclab.markers import VisualizationMarkersCfg

from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
import torch

#
# Pre-defined configs
##
# from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG  # isort: skip
import isaaclab.terrains as terrain_gen

from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg
from .utils import terrain_levels_vel


UNITREE_GO2_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=f"{ISAACLAB_NUCLEUS_DIR}/Robots/Unitree/Go2/go2.usd",
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=4, solver_velocity_iteration_count=0
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.4),
        joint_pos={
            ".*L_hip_joint": 0.1,
            ".*R_hip_joint": -0.1,
            "F[L,R]_thigh_joint": 0.8,
            "R[L,R]_thigh_joint": 1.0,
            ".*_calf_joint": -1.5,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "base_legs": DCMotorCfg(
            joint_names_expr=[".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"],
            effort_limit=23.5,
            saturation_effort=23.5,
            velocity_limit=30.0,
            stiffness=25.0,
            damping=0.5,
            friction=0.02,
        ),
    },
)

ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
    curriculum=True,
    size=(8.0, 8.0),
    border_width=40.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(
            proportion=0.1
            # proportion=0.0
        ),
        "boxes_1": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.05, 
            # proportion=0.0,
            grid_width=0.45, 
            grid_height_range=(0.05, 0.15), 
            # grid_height_range=(0.15, 0.15), 
            platform_width=2.0,
        ),
        "boxes_2": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.05, 
            # proportion=0.0,
            grid_width=0.92, 
            grid_height_range=(0.05, 0.15), 
            # grid_height_range=(0.15, 0.15), 
            platform_width=2.0,
        ),
        "star_10": terrain_gen.MeshStarTerrainCfg(
            proportion=0.05, 
            # proportion=0.0,
            num_bars=10, bar_width_range=(0.15, 0.20), bar_height_range=(0.05, 0.15), platform_width=2.0,
        ),
        "star_5": terrain_gen.MeshStarTerrainCfg(
            proportion=0.05, 
            # proportion=0.0,
            num_bars=5, bar_width_range=(0.15, 0.20), bar_height_range=(0.05, 0.15), platform_width=2.0,
        ),
        "random_rough_1": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.05, 
            # proportion=0.0,
            noise_range=(0.01, 0.05), noise_step=0.02, border_width=0.25
        ),
        "random_rough_2": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.05, 
            # proportion=0.0,
            noise_range=(0.01, 0.02), noise_step=0.01, border_width=0.25
        ),
        
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.1, 
            # proportion=0.0,
            slope_range=(0.2, 0.4), platform_width=2.0, border_width=0.25
        ),
        "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.1, 
            # proportion=0.0,
            slope_range=(0.2, 0.4), platform_width=2.0, border_width=0.25
        ),
        "pyramid_stairs_25": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.05,
            # proportion=0.0,
            step_height_range=(0.05, 0.25), step_width=0.25,
            platform_width=3.0, border_width=1.0, holes=False,
        ),
        "pyramid_stairs_30": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.05,
            # proportion=0.0,
            step_height_range=(0.05, 0.25), step_width=0.3,
            platform_width=3.0, border_width=1.0, holes=False,
        ),
        "pyramid_stairs_35": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.05,
            # proportion=0.0,
            step_height_range=(0.05, 0.25), step_width=0.35,
            platform_width=3.0, border_width=1.0, holes=False,
        ),
        "pyramid_stairs_40": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.05,
            # proportion=0.0,
            step_height_range=(0.05, 0.25), step_width=0.4,
            platform_width=3.0, border_width=1.0, holes=False,
        ),
        "pyramid_stairs_inv_25": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.05, 
            # proportion=1.0,
            step_height_range=(0.05, 0.25), step_width=0.25,
            platform_width=3.0, border_width=1.0, holes=False,
        ),
        "pyramid_stairs_inv_30": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.05, 
            # proportion=1.0,
            step_height_range=(0.05, 0.25), step_width=0.30,
            platform_width=3.0, border_width=1.0, holes=False,
        ),
        "pyramid_stairs_inv_35": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.05, 
            # proportion=1.0,
            step_height_range=(0.05, 0.25), step_width=0.35,
            platform_width=3.0, border_width=1.0, holes=False,
        ),
        "pyramid_stairs_inv_40": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.05, 
            # proportion=1.0,
            step_height_range=(0.05, 0.25), step_width=0.4,
            platform_width=3.0, border_width=1.0, holes=False,
        ),
    },
)

TEST_TERRAINS_CFG = TerrainGeneratorCfg(
    curriculum=True,
    size=(8.0, 8.0),
    border_width=1.0,
    num_rows=1,
    num_cols=1,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        "boxes_1": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=1.0, 
            # proportion=0.0,
            grid_width=0.81, 
            grid_height_range=(0.05, 0.15), 
            # grid_height_range=(0.15, 0.15), 
            platform_width=2.0,
        ),
    },
)



# ROUGH_TERRAINS_CFG = TerrainGeneratorCfg(
#     curriculum=True,

#     size=(8.0, 8.0),
#     border_width=4.0,

#     num_rows=10,
#     num_cols=20,

#     horizontal_scale=0.1,
#     vertical_scale=0.005,

#     slope_threshold=0.75,

#     use_cache=False,

#     sub_terrains={

#         "flat": terrain_gen.MeshPlaneTerrainCfg(
#             proportion=0.1,
#         ),

#         "boxes1": terrain_gen.MeshRandomGridTerrainCfg(
#             proportion=0.05,
#             grid_width=0.45,
#             grid_height_range=(0.05, 0.15),
#             platform_width=2.0,
#         ),
        
#         "boxes2": terrain_gen.MeshRandomGridTerrainCfg(
#             proportion=0.05,
#             grid_width=0.46,
#             grid_height_range=(0.05, 0.15),
#             platform_width=2.0,
#         ),

#         "star": terrain_gen.MeshStarTerrainCfg(
#             proportion=0.1,
#             num_bars=10,
#             bar_width_range=(0.15, 0.20),
#             bar_height_range=(0.05, 0.15),
#             platform_width=2.0,
#         ),

#         "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
#             proportion=0.1,
#             noise_range=(0.02, 0.06),
#             noise_step=0.02,
#             border_width=0.25,
#         ),

#         "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
#             proportion=0.1,
#             slope_range=(0.2, 0.4),
#             platform_width=2.0,
#             border_width=0.25,
#         ),

#         "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
#             proportion=0.1,
#             slope_range=(0.2, 0.4),
#             platform_width=2.0,
#             border_width=0.25,
#         ),

#         "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
#             proportion=0.2,
#             step_height_range=(0.05, 0.25),
#             step_width=0.3,
#             platform_width=3.0,
#             border_width=1.0,
#             holes=False,
#         ),

#         "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
#             proportion=0.2,
#             step_height_range=(0.05, 0.25),
#             step_width=0.3,
#             platform_width=3.0,
#             border_width=1.0,
#             holes=False,
#         ),
#     },
# )


@configclass
class Go2LidarRoughSceneCfg(InteractiveSceneCfg):
    """Scene configuration for the rough Go2 environment."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",

        terrain_type="generator",
        terrain_generator=ROUGH_TERRAINS_CFG,

        max_init_terrain_level=5,

        collision_group=-1,

        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),

        visual_material=sim_utils.MdlFileCfg(
            mdl_path="{NVIDIA_NUCLEUS_DIR}/Materials/Base/Architecture/Shingles_01.mdl",
            project_uvw=True,
        ),

        debug_vis=False,
    )
    

@configclass
class Go2LidarTestSceneCfg(InteractiveSceneCfg):
    """Scene configuration for the rough Go2 environment."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",

        terrain_type="generator",
        terrain_generator=TEST_TERRAINS_CFG,

        max_init_terrain_level=5,

        collision_group=-1,

        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),

        visual_material=sim_utils.MdlFileCfg(
            mdl_path="{NVIDIA_NUCLEUS_DIR}/Materials/Base/Architecture/Shingles_01.mdl",
            project_uvw=True,
        ),

        debug_vis=False,
    )
    
    

@configclass
class Go2LidarFlatSceneCfg(InteractiveSceneCfg):
    """Scene configuration for the flat Go2 environment."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        debug_vis=False,
    )

@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""
    terrain_level = CurriculumTermCfg(
        func=terrain_levels_vel,   # the standard manager-based term
        params={"asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.1,
        heading_command=True,
        rel_heading_envs=1.0,
        heading_control_stiffness=0.5,
        debug_vis=False,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-3.14, 3.14)
            # lin_vel_x=(0.0, 0.0), lin_vel_y=(-0.0, 0.0), ang_vel_z=(-0.0, 0.0), heading=(-3.14, 3.14)
        ),
    )
    
    

@configclass
class EventCfg:
    """Configuration for randomization."""

     # startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            "static_friction_range": (0.3, 1.2),
            "dynamic_friction_range": (0.3, 1.2),
            "restitution_range": (0.0, 0.15),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "mass_distribution_params": (-1.0, 3.0),
            "operation": "add",
        },
    )

    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "com_range": {"x": (-0.1, 0.1), "y": (-0.05, 0.05), "z": (-0.02, 0.02)},
        },
    )
    
    # base_external_force_torque = EventTerm(
    #     func=mdp.apply_external_force_torque,
    #     mode="reset",
    #     params={
    #         "asset_cfg": SceneEntityCfg("robot", body_names="base"),
    #         "force_range": (-5.0, 5.0),
    #         "torque_range": (-5.0, 5.0),
    #     },
    # )

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (-0.1, 0.1),
                "y": (-0.1, 0.1),
                "z": (-0.1, 0.1),
                "roll": (-0.1, 0.1),
                "pitch": (-0.1, 0.1),
                "yaw": (-0.1, 0.1),
            },
        },
    )
    randomize_joint_parameters = EventTerm(
        func=mdp.randomize_joint_parameters,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]), 
            "friction_distribution_params": (0.8, 1.2),
            "operation": "scale",
            "distribution": "uniform",
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (0.9, 1.1),
            "velocity_range": (-1.0, 1.0),
        },
    )
    
    actuator_gains = EventTerm(
    func=mdp.randomize_actuator_gains,
    mode="reset",
    params={
        "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
        "stiffness_distribution_params": (0.8, 1.2),
        "damping_distribution_params": (0.8, 1.2),
        "operation": "scale",
        "distribution": "uniform",
    },
    )

    # interval
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(10.0, 15.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.5, 0.5),
                                   "roll": (-0.5, 0.5), "pitch": (-0.5, 0.5), "yaw": (-0.5, 0.5)}},
    )
    
@configclass
class ObsScalesCfg:
    lin_vel: float = 2.0
    ang_vel: float = 0.25
    gravity: float = 1.0
    joint_pos: float = 1.0
    joint_vel: float = 0.05
    foot_pos: float = 5.0
    foot_vel: float = 0.1
    joint_acc: float = 0.0025
    torque: float = 0.05            # ≈ 1 / typical peak torque; for a 23.5 Nm limit use ~0.04
    cmd_scale: list = [2.0, 2.0, 0.5]
    action: float = 1.0
    height: float = 5.0             # heights/clearances are ~0.1–0.4 m → ~0.5–2
    contact_force: float = 0.01     # feet forces ~0–150 N → 0–1.5
    air_time: float = 1.0           # already clamped to 1 s
    feet_pos: float = 2.0           # offsets from the base, ~±0.3 m
    feet_vel: float = 0.5
    friction: float = 1.0        # 0.3–1.2
    restitution: float = 5.0     # 0–0.15 → 0–0.75
    mass: float = 0.5            # -1..+3 kg → -0.5..1.5
    com: float = 10.0            # ±0.1 m → ±1
    gain: float = 5.0            # ±0.2 → ±1



@configclass
class Go2LidarFlatEnvCfg(DirectRLEnvCfg):
    # env
    episode_length_s = 20.0
    decimation = 4
    action_space = 12
    observation_space = 60
    state_space = 0

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 200,
        render_interval=decimation,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        physx=sim_utils.PhysxCfg(
            gpu_max_rigid_contact_count=2**23,       # was 512*1024, now matches IsaacLab default
            gpu_max_rigid_patch_count=9503130,        # leave as-is, plausibly headroom for rough terrain
            gpu_found_lost_pairs_capacity=2**21,
            gpu_found_lost_aggregate_pairs_capacity=2**25,
            gpu_total_aggregate_pairs_capacity=2**21,
        ),
    )
    # scene
    
    scene: Go2LidarFlatSceneCfg = Go2LidarFlatSceneCfg(
        num_envs=8192,
        env_spacing=4.0,
        replicate_physics=True,
    )

    # events
    events: EventCfg = EventCfg()

    # command
    commands: CommandsCfg = CommandsCfg()
    env_marker_cfg = VisualizationMarkersCfg(
        prim_path="/Visuals/envMarkers",
        markers={
            "env": sim_utils.UsdFileCfg(
                usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/UIElements/arrow_x.usd",
                scale=(0.5, 0.5, 0.5),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 0.0, 1.0)),
            ),
        },
    )
    # robot
    robot: ArticulationCfg = UNITREE_GO2_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*", history_length=3, update_period=0.005, track_air_time=True
    )
    
    # Obs scales
    obs_scales: ObsScalesCfg = ObsScalesCfg()

    randomize = True
    
    delay: bool = True
    delay_length = 2

    vis_obs_stats: bool = False # to debug teacher obs
        
    clamp_actions = False
    desired_clip_actions = 3.0
    filter_actions = False
    filter_alpha = 0.8 
    
    
    
    
    desired_base_height = 0.28
    
    # desired_step_freq = 1.4
    # desired_duty_factor = 0.65
    # desired_phase_offset = [0.0, 0.5, 0.5, 0.0] #FL, FR, RL, RR

    foot_action_space = True
    if foot_action_space:
        action_scale = [0.06, 0.03, 0.08]
    else:
        action_scale = 0.25


    
    gait_freq_min = 1.6      # Hz at low speed
    gait_freq_slope = 1.0    # Hz per m/s of commanded speed
    gait_freq_max = 3.0
    gait_duty_max = 0.65     # standing/slow
    gait_duty_min = 0.55     # at the highest speed
    cmd_speed_max = 1.0      # your max commanded linear speed, adjust
    
    # reward scales
    lin_vel_reward_scale = 2.0
    heading_rew_reward_scale = 0.50
    height_reward_scale = 2.0
    progress_reward_scale = 1.5
    yaw_rate_reward_scale = 0.5
    z_vel_reward_scale = -1.0
    ang_vel_reward_scale = -0.15
    joint_torque_reward_scale = -2.0e-6
    joint_accel_reward_scale = -2.5e-7
    joint_energy_reward_scale = -1e-4
    
    
    feet_air_time_reward_scale = 0.05
    feet_long_air_reward_scale = -0.05
    feet_air_stand_reward_scale = -0.05
    feet_grounded_scale = 1.0
    # gait_reward_scale = 0.25
    undesired_contact_reward_scale = -1.0 
    flat_orientation_reward_scale = -2.5
    pitch_orientation_reward_scale = -3.0
    feet_vertical_surface_contacts_reward_scale = -0.25
    velocity_threshold = 0.03
    stand_still_scale = 50.0
    
    feet_to_hip_reward_scale = 1.0
    desired_hip_offset = 0.095

    max_air_time = 0.5               # s, a foot airborne longer than this is penalised

    # ---- new reward scales ----
    gait_phase_reward_scale = 0.5
    swing_force_reward_scale = -0.5
    swing_height_reward_scale = -50.0
    long_air_reward_scale = -5.0
    tripod_reward_scale = -1.0

    stance_slip_reward_scale = -0.25     # same value you tuned for feet_slip
    foot_action_rate_reward_scale = -3.0      # on (Δa * scale)^2 in m^2  (old -0.01 divided by ~scale^2 ≈ 0.003)
    foot_action_rate_2_reward_scale = -0.3
    joint_action_rate_reward_scale = -0.01     # on (Δa * scale)^2 in m^2  (old -0.01 divided by ~scale^2 ≈ 0.003)
    joint_action_rate_2_reward_scale = -0.001
    def_foot_pos_reward_scale = -2.0          # m^2; old -0.05 rad^2 * ~25 (1 rad ≈ 0.2 m at the foot)
    def_pos_reward_scale = -0.05 # joint action space
    foot_clearance_target = 0.08         # was 0.05; the clock-gated swing bump needs a visible lift
    foot_dev_axis_weights = (1.0, 2.0, 1.0)   # z raised from 0.5, the only term fighting a raised leg    foot_clearance_target = 0.05              # m above nominal stance height, in the body frame
    ik_saturation_reward_scale = -1.0
    foot_tracking_reward_scale = -10.0
    

@configclass
class Go2LidarRoughEnvCfg(Go2LidarFlatEnvCfg):
    # env
    observation_space = 247
    
    curriculum: CurriculumCfg = CurriculumCfg()
    
    

    # scene
    test: bool = False
    vis: bool = False
    if test:
        scene: Go2LidarTestSceneCfg = Go2LidarTestSceneCfg(
            num_envs=8192,
            env_spacing=4.0,
            replicate_physics=True,
        )
    else:
        scene: Go2LidarRoughSceneCfg = Go2LidarRoughSceneCfg(
            num_envs=8192,
            env_spacing=4.0,
            replicate_physics=True,
        )
    #  # Heightmap configuration
    # New grid-based heightmap config (values are in lidar frame).
    # NOTE: `res` is used as cell size in meters.
    
    # total tracked time = proprio_buffer_length * 0.02
    proprio_hist_length = 5
    
    
    max_ray_dist = 2.0
    res = 0.1
    x_range = [-0.3, 0.5]
    y_range = [-0.5, 0.5]
    
    sigma = 4.00
    n_zeros = 20
    max_reset_zeros_freq = 8
    max_rot = 2.0
    max_offset = 0.01
    
    height_scanner = RayCasterCfg(
        prim_path="/World/envs/env_.*/Robot/base/radar",
        update_period=1 / 60,
        offset=RayCasterCfg.OffsetCfg(
            # pos=lidar_offset,
            # rot=lidar_rotation,
        ),
        mesh_prim_paths=["/World"],
        ray_alignment="base",
        pattern_cfg=patterns.LidarPatternCfg(
            channels=64, vertical_fov_range=[0.0, 90.0], horizontal_fov_range=[-180, 180], horizontal_res=2.0
        ),
        max_distance=max_ray_dist,
        debug_vis=False,
    )
