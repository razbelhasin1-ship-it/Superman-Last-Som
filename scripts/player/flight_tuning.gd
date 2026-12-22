class_name FlightTuning
extends Resource
## Every number that shapes how flight feels. Edit data/tuning/flight.tres, never the code.

@export_group("Hover")
@export var hover_speed := 13.0            ## m/s at full stick
@export var hover_rise := 11.0             ## m/s at full rocker
@export var hover_curve := 1.9             ## stick response exponent: small push = centimetres
@export var hover_tau_start := 0.17        ## s, time constant towards a new velocity
@export var hover_tau_stop := 0.10         ## s, time constant back to stillness
@export var hover_lift_height := 2.1       ## m, gentle take-off height

@export_group("Cruise and boost")
@export var cruise_speed := 29.0
@export var cruise_accel := 30.0
@export var climb_floor_speed := 19.0      ## unboosted vertical climb never drops below this
@export var boost_a0 := 23.0               ## boost acceleration = a0 + a1 * speed ...
@export var boost_a1 := 0.195
@export var sound_speed := 343.0           ## ... until here, then it eases towards top_speed
@export var top_speed := 920.0
@export var top_ease := 0.85
@export var boost_kick := 58.0             ## extra m/s^2 in the first instant
@export var boost_kick_tau := 0.16
@export var coast_rate := 0.155            ## 1/s, unboosted return towards cruise
@export var dive_gravity := 2.0            ## how much of gravity a dive converts to speed

@export_group("Steering")
## Turn rates in degrees per second at the speeds in `rate_speeds`.
@export var rate_speeds := PackedFloat32Array([0.0, 30.0, 100.0, 343.0, 920.0])
@export var yaw_rates := PackedFloat32Array([150.0, 118.0, 74.0, 38.0, 24.0])
@export var pitch_rates := PackedFloat32Array([130.0, 105.0, 72.0, 42.0, 27.0])
@export var steer_tau_slow := 0.10
@export var steer_tau_fast := 0.24
@export var pull_up_boost := 1.35          ## extra authority when raising the nose out of a dive
@export var pull_up_assist := 2.6          ## most authority when the ground is close
@export var level_rate := 200.0            ## deg/s roll back to upright after going over the top
@export var bank_max := 74.0
@export var bank_gain := 1.0

@export_group("Brake")
@export var brake_k := 2.35                ## 1/s
@export var brake_c := 26.0                ## m/s^2

@export_group("Launch, leap, fall")
@export var launch_hold := 0.18            ## s of holding before it counts as a strong launch
@export var launch_compress := 0.24        ## s of crouch before leaving the ground
@export var launch_speed := 62.0
@export var launch_accel := 210.0
@export var launch_time := 1.05            ## s before an untouched launch settles into a hover
@export var leap_rise := 25.0
@export var leap_forward := 13.0
@export var gravity := 21.0
@export var air_control := 22.0
@export var fall_speed_max := 95.0

@export_group("Ground")
@export var walk_speed := 1.7
@export var run_speed := 7.6
@export var ground_accel := 34.0
@export var ground_stop := 46.0
@export var dash_speed := 125.0            ## ground super-speed
@export var dash_accel := 46.0
@export var ground_turn_slow := 900.0      ## deg/s
@export var ground_turn_fast := 95.0

@export_group("Contact")
@export var glance_limit := 0.52           ## |v.n| below this slides, above it stops
@export var glance_friction := 0.10
@export var impact_min_speed := 16.0
@export var impact_bounce := 3.2
@export var heavy_land_speed := 17.0
@export var land_max_height := 34.0

@export_group("Limits")
@export var sea_level := -5.0
@export var skim_height := 0.55
@export var ceiling := 16000.0


func _table(values: PackedFloat32Array, s: float) -> float:
	var n := rate_speeds.size()
	for i in range(1, n):
		if s <= rate_speeds[i]:
			var t := (s - rate_speeds[i - 1]) / (rate_speeds[i] - rate_speeds[i - 1])
			return lerpf(values[i - 1], values[i], t)
	return values[n - 1]


func yaw_rate(s: float) -> float:
	return deg_to_rad(_table(yaw_rates, s))


func pitch_rate(s: float) -> float:
	return deg_to_rad(_table(pitch_rates, s))


func steer_tau(s: float) -> float:
	return lerpf(steer_tau_slow, steer_tau_fast, clampf(s / sound_speed, 0.0, 1.0))


## Boost acceleration at a given speed: builds with speed, then fades towards the top speed.
func boost_accel(s: float) -> float:
	if s <= sound_speed:
		return boost_a0 + boost_a1 * s
	var peak := boost_a0 + boost_a1 * sound_speed
	var x := clampf((s - sound_speed) / (top_speed - sound_speed), 0.0, 1.0)
	return peak * pow(1.0 - x, top_ease)
