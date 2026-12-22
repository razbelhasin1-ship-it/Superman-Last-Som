class_name AnimTuning
extends Resource
## How the body follows the flight path. Frequencies in Hz: lower trails longer.

@export_group("Unrolling")
@export var chest_hz := 2.5
@export var pelvis_hz := 1.75
@export var thigh_hz := 1.30
@export var shin_hz := 1.05
@export var damping := 0.72
@export var tilt_speeds: Curve            ## unused when empty; see HeroAnimator.tilt_for_speed
@export_group("Turning")
@export var bank_max := 1.22              ## rad
@export var bank_gain := 0.86
@export var bank_hz := 1.7
@export var head_lead := 0.42             ## s of turn the head looks ahead
@export var chest_twist := 0.20
@export var leg_trail := 0.26
@export_group("Hover")
@export var bob := 0.022
@export var bob_hz := 0.21
@export var breath_hz := 0.23
@export var lean := 0.34                  ## rad at full hover speed
@export_group("Ground")
@export var walk_stride := 0.86           ## metres per step at walking pace
@export var run_stride := 1.55
@export var step_hz_max := 4.6
