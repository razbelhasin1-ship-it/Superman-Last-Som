class_name CameraTuning
extends Resource
## Framing and inertia of the chase camera. Edit data/tuning/camera.tres.

@export_group("Framing")
@export var dist_ground := 4.4
@export var dist_hover := 4.7
@export var dist_cruise := 7.4
@export var dist_sonic := 11.5
@export var dist_top := 14.0
@export var height_hover := 0.62          ## pivot above centre of mass
@export var height_fly := 1.15            ## camera raised above the path so he sits low in frame
@export var fov_hover := 50.0             ## vertical field of view, degrees
@export var fov_cruise := 55.0
@export var fov_sonic := 63.0
@export var fov_top := 67.0
@export var rest_pitch := -8.0            ## degrees, resting camera tilt on foot and in hover
@export var fly_pitch := -5.0             ## degrees looked down along the flight path

@export_group("Aim")
@export var aim_dist_hover := 3.3
@export var aim_dist_fly := 6.2
@export var aim_shoulder := 0.95
@export var aim_shoulder_fly := 1.7
@export var aim_tau := 0.16

@export_group("Inertia")
@export var follow_slow := 7.5            ## 1/s orientation follow in flight
@export var follow_fast := 5.2
@export var lag_gain := 0.016             ## metres per m/s^2 of acceleration
@export var lag_max := 3.4
@export var lag_in := 0.13
@export var lag_out := 0.55
@export var bank_share := 0.20            ## how much of his roll the horizon takes
@export var dist_tau := 0.55
@export var fov_tau := 0.5

@export_group("Look")
@export var look_speed := 0.0052          ## rad per canvas unit
@export var pitch_min := -86.0
@export var pitch_max := 82.0
@export var recenter_tau := 0.28
@export var auto_recenter_delay := 2.6

@export_group("Obstruction")
@export var probe_radius := 0.27
@export var pull_in := 16.0
@export var ease_out := 2.6
@export var min_dist := 0.75
