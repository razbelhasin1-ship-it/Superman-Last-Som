class_name HeroAnimator
extends Node
## Poses the hero from what he is actually doing: speed, turn rate, pitch rate, acceleration, contact.
## No clips. A handful of key poses are mixed by the flight state, each part of the body follows on its
## own spring (chest first, feet last), and hands and feet are solved onto what they touch.

enum K { HIPS, HIPS_ROT, SPINE, HEAD, L_ARM, L_FORE, L_HAND, L_GRIP, R_ARM, R_FORE, R_HAND, R_GRIP,
	L_THIGH, L_SHIN, L_FOOT, R_THIGH, R_SHIN, R_FOOT, SHOULDERS, COUNT }

const M := FlightModel.Mode
const HIP := HeroController.HIP

var rig: HeroRig
var hero: HeroController
var tuning: AnimTuning
var camera: ChaseCamera

# ---- driven by powers and scenes
var look_dir := Vector3.ZERO         ## world direction to aim the head and chest along; zero = none
var look_weight := 0.0
var grip_l := Vector3.ZERO           ## world hand targets while carrying
var grip_r := Vector3.ZERO
var grip_weight := 0.0
var grip_up := Vector3.UP            ## palm direction for the grips
var reach_down := 0.0                ## 0..1 bending to pick something up
var strain := 0.0                    ## 0..1 weight of the load, for the stance
var inhale := 0.0
var blowing := 0.0
var listening := 0.0
var scripted := false                ## a scene owns the face and the frame
var calm := 1.0                      ## scales idle motion (0 = statue)
var expression: Dictionary = {}      ## extra facial weights

var bank := 0.0
var step_phase := 0.0
var foot_events := 0                 ## increments at every footfall
var landing_crouch := 0.0

var _poses: Dictionary = {}
var _p: PackedVector3Array = []
var _rest_dir: Dictionary = {}
var _hinge: Dictionary = {}
var _len: Dictionary = {}
var _fingers: Array = []             ## [bone, axis, max angle, side]
var _palm: Dictionary = {}
var _grip_now := Vector2(-1, -1)

var _chest := Spring.new()
var _pelvis := Spring.new()
var _thigh := Spring.new()
var _shin := Spring.new()
var _bank := Spring.new()
var _twist := Spring.new(2.6, 0.85)
var _trail := Spring.new(1.25, 0.62)
var _pull := Spring.new(2.2, 0.8)
var _pull_leg := Spring.new(1.2, 0.6)
var _head_yaw := Spring.new(3.2, 0.95)
var _head_pitch := Spring.new(3.0, 0.95)
var _crouch := Spring.new(2.6, 0.62)
var _lean_x := Spring.new(1.6, 0.75)
var _lean_z := Spring.new(1.6, 0.75)
var _leg_x := Spring.new(1.0, 0.45)
var _leg_z := Spring.new(1.0, 0.45)
var _w_lead := Spring.new(1.5, 0.9)
var _w_stream := Spring.new(0.9, 1.0)
var _w_brake := Spring.new(3.6, 0.85)
var _w_ground := Spring.new(3.2, 1.0)
var _w_air := Spring.new(2.2, 0.9)
var _w_launch := Spring.new(4.0, 0.9)
var _w_point := Spring.new(3.4, 0.9)
var _frame_off := Quaternion.IDENTITY
var _last_frame := Quaternion.IDENTITY
var _yaw_frame := Quaternion.IDENTITY
var _mode := -1
var _t := 0.0
var _lead_right := true
var _gait := 0.0
var _blink := 2.0
var _blink_t := -1.0
var _accel := Vector3.ZERO
var _was_boosting := false
var _heavy := 0.0
var _root := Quaternion.IDENTITY
var _turn_foot := 0.0
var _face_cache: Dictionary = {}


func setup(r: HeroRig, h: HeroController) -> void:
	rig = r
	hero = h
	tuning = load("res://data/tuning/anim.tres")
	for s: Array in [[_chest, tuning.chest_hz], [_pelvis, tuning.pelvis_hz], [_thigh, tuning.thigh_hz], [_shin, tuning.shin_hz]]:
		(s[0] as Spring).w = float(s[1]) * TAU
		(s[0] as Spring).z = tuning.damping
	_bank.w = tuning.bank_hz * TAU
	_bank.z = 0.8
	_measure()
	_author()
	hero.landed.connect(_on_landed)
	hero.launched.connect(_on_launched)
	hero.impacted.connect(func(s: float, _p2: Vector3, _n: Vector3) -> void: _crouch.v += clampf(s * 0.02, 0.5, 4.0); _w_brake.x = 1.0)


# ---------------------------------------------------------------- setup

func _rp(n: String) -> Vector3:
	return rig.rest[rig.bone[n]]


func _measure() -> void:
	for s: String in ["l", "r"]:
		var sh := _rp("upperarm_" + s)
		var el := _rp("lowerarm_" + s)
		var wr := _rp("hand_" + s)
		_rest_dir["arm_" + s] = (el - sh).normalized()
		_rest_dir["fore_" + s] = (wr - el).normalized()
		_len["arm_" + s] = sh.distance_to(el)
		_len["fore_" + s] = el.distance_to(wr)
		_hinge["arm_" + s] = (el - sh).cross(wr - el).normalized()
		var hp := _rp("thigh_" + s)
		var kn := _rp("calf_" + s)
		var an := _rp("foot_" + s)
		_rest_dir["thigh_" + s] = (kn - hp).normalized()
		_rest_dir["shin_" + s] = (an - kn).normalized()
		_len["thigh_" + s] = hp.distance_to(kn)
		_len["shin_" + s] = kn.distance_to(an)
		_hinge["leg_" + s] = Vector3.LEFT
		var side := -1.0 if s == "l" else 1.0
		var palm := (_rp("index_01_" + s) - wr).cross(_rp("pinky_01_" + s) - wr).normalized() * side
		_palm[s] = palm
		for f: String in ["index", "middle", "ring", "pinky"]:
			for j: int in [1, 2, 3]:
				var a := _rp("%s_0%d_%s" % [f, j, s])
				var b := _rp("%s_0%d_%s" % [f, mini(j + 1, 3), s]) if j < 3 else a + (a - _rp("%s_02_%s" % [f, s]))
				_fingers.append([rig.bone["%s_0%d_%s" % [f, j, s]], (b - a).normalized().cross(palm).normalized(), [1.25, 1.65, 1.05][j - 1], s])
		for j: int in [1, 2, 3]:
			var a := _rp("thumb_0%d_%s" % [j, s])
			var b := _rp("thumb_0%d_%s" % [mini(j + 1, 3), s]) if j < 3 else a + (a - _rp("thumb_02_%s" % s))
			var across := (_rp("pinky_01_" + s) - _rp("index_01_" + s)).normalized()
			_fingers.append([rig.bone["thumb_0%d_%s" % [j, s]], (b - a).normalized().cross((palm * 0.55 + across).normalized()).normalized(), [0.45, 0.62, 0.75][j - 1], s])


## Left-side limbs are written out; mirrored = true copies them to the right.
func _pose(d: Dictionary, mirrored := false) -> PackedVector3Array:
	var p := PackedVector3Array()
	p.resize(K.COUNT)
	for k: int in d:
		p[k] = d[k]
	if mirrored:
		for k: int in [K.L_ARM, K.L_FORE, K.L_HAND, K.L_GRIP]:
			p[k + 4] = Vector3(-p[k].x, p[k].y, p[k].z) if k < K.L_HAND else p[k]
		for k: int in [K.L_THIGH, K.L_SHIN, K.L_FOOT]:
			p[k + 3] = Vector3(-p[k].x, p[k].y, p[k].z) if k < K.L_FOOT else p[k]
	return p


func _author() -> void:
	# SPINE/HEAD: x = bend forward, y = turn left, z = lean right. HAND: x twist, y flex, z deviate.
	# GRIP: x = fist 0..1. FOOT: x = point the toes, y = toe bend.
	_poses.hover = _pose({
		K.SPINE: Vector3(-0.05, 0, 0), K.HEAD: Vector3(0.04, 0, 0),
		K.L_ARM: Vector3(-0.30, -0.95, 0.03), K.L_FORE: Vector3(-0.19, -0.92, -0.30), K.L_HAND: Vector3(0.1, 0.12, 0), K.L_GRIP: Vector3(0.40, 0, 0),
		K.R_ARM: Vector3(0.33, -0.94, 0.05), K.R_FORE: Vector3(0.20, -0.92, -0.34), K.R_HAND: Vector3(0.1, 0.12, 0), K.R_GRIP: Vector3(0.46, 0, 0),
		K.L_THIGH: Vector3(-0.09, -0.985, -0.12), K.L_SHIN: Vector3(-0.06, -0.95, 0.27), K.L_FOOT: Vector3(0.62, 0.1, 0),
		K.R_THIGH: Vector3(0.09, -0.995, 0.01), K.R_SHIN: Vector3(0.065, -0.985, 0.13), K.R_FOOT: Vector3(0.80, 0.1, 0)})
	_poses.glide = _pose({
		K.SPINE: Vector3(-0.22, 0, 0), K.HEAD: Vector3(-0.55, 0, 0),
		K.L_ARM: Vector3(-0.46, -0.86, 0.20), K.L_FORE: Vector3(-0.27, -0.95, -0.06), K.L_HAND: Vector3(0.5, 0.05, 0), K.L_GRIP: Vector3(0.28, 0, 0),
		K.R_ARM: Vector3(0.50, -0.84, 0.17), K.R_FORE: Vector3(0.30, -0.94, -0.10), K.R_HAND: Vector3(0.5, 0.05, 0), K.R_GRIP: Vector3(0.32, 0, 0),
		K.L_THIGH: Vector3(-0.07, -0.99, 0.04), K.L_SHIN: Vector3(-0.045, -0.985, 0.13), K.L_FOOT: Vector3(1.0, 0.1, 0),
		K.R_THIGH: Vector3(0.075, -0.99, -0.07), K.R_SHIN: Vector3(0.05, -0.95, 0.29), K.R_FOOT: Vector3(1.0, 0.1, 0)})
	_poses.lead_r = _pose({
		K.SPINE: Vector3(-0.20, 0.16, 0.0), K.HEAD: Vector3(-0.62, -0.10, 0),
		K.R_ARM: Vector3(0.20, 0.965, -0.17), K.R_FORE: Vector3(-0.03, 0.99, -0.12), K.R_HAND: Vector3(-0.9, 0.0, 0), K.R_GRIP: Vector3(1, 0, 0),
		K.L_ARM: Vector3(-0.47, -0.80, 0.37), K.L_FORE: Vector3(-0.08, -0.82, -0.56), K.L_HAND: Vector3(0.6, 0.1, 0), K.L_GRIP: Vector3(1, 0, 0),
		K.L_THIGH: Vector3(-0.045, -0.995, 0.06), K.L_SHIN: Vector3(-0.03, -0.995, 0.07), K.L_FOOT: Vector3(1.1, 0.1, 0),
		K.R_THIGH: Vector3(0.05, -0.99, -0.10), K.R_SHIN: Vector3(0.035, -0.96, 0.26), K.R_FOOT: Vector3(1.1, 0.1, 0), K.SHOULDERS: Vector3(0, 0.42, 0)})
	_poses.lead_l = _mirror(_poses.lead_r)
	_poses.stream = _pose({
		K.SPINE: Vector3(-0.10, 0, 0), K.HEAD: Vector3(-0.50, 0, 0),
		K.L_ARM: Vector3(-0.27, -0.94, 0.19), K.L_FORE: Vector3(-0.10, -0.99, 0.05), K.L_HAND: Vector3(0.9, -0.05, 0), K.L_GRIP: Vector3(0.75, 0, 0),
		K.L_THIGH: Vector3(-0.03, -0.998, 0.03), K.L_SHIN: Vector3(-0.012, -0.998, 0.05), K.L_FOOT: Vector3(1.2, 0.1, 0)}, true)
	_poses.brake = _pose({
		K.SPINE: Vector3(0.20, 0, 0), K.HEAD: Vector3(-0.12, 0, 0),
		K.L_ARM: Vector3(-0.80, -0.36, -0.40), K.L_FORE: Vector3(-0.50, 0.08, -0.85), K.L_HAND: Vector3(-0.5, -0.55, 0), K.L_GRIP: Vector3(0.12, 0, 0),
		K.R_ARM: Vector3(0.84, -0.42, -0.28), K.R_FORE: Vector3(0.58, 0.0, -0.80), K.R_HAND: Vector3(-0.5, -0.55, 0), K.R_GRIP: Vector3(0.12, 0, 0),
		K.L_THIGH: Vector3(-0.13, -0.66, -0.73), K.L_SHIN: Vector3(-0.08, -0.97, 0.10), K.L_FOOT: Vector3(0.35, 0.0, 0),
		K.R_THIGH: Vector3(0.13, -0.78, -0.60), K.R_SHIN: Vector3(0.08, -0.93, 0.34), K.R_FOOT: Vector3(0.45, 0.0, 0)})
	_poses.fall = _pose({
		K.SPINE: Vector3(0.05, 0, 0), K.HEAD: Vector3(0.22, 0, 0),
		K.L_ARM: Vector3(-0.88, -0.02, -0.18), K.L_FORE: Vector3(-0.66, 0.42, -0.45), K.L_GRIP: Vector3(0.25, 0, 0),
		K.R_ARM: Vector3(0.86, -0.14, -0.10), K.R_FORE: Vector3(0.70, 0.32, -0.42), K.R_GRIP: Vector3(0.25, 0, 0),
		K.L_THIGH: Vector3(-0.13, -0.80, -0.56), K.L_SHIN: Vector3(-0.09, -0.78, 0.60), K.L_FOOT: Vector3(0.4, 0, 0),
		K.R_THIGH: Vector3(0.12, -0.98, -0.12), K.R_SHIN: Vector3(0.09, -0.84, 0.50), K.R_FOOT: Vector3(0.6, 0, 0)})
	_poses.stand = _pose({
		K.SPINE: Vector3(-0.03, 0, 0), K.HEAD: Vector3(0.02, 0, 0),
		K.L_ARM: Vector3(-0.25, -0.965, 0.05), K.L_FORE: Vector3(-0.13, -0.95, -0.25), K.L_HAND: Vector3(0.2, 0.1, 0), K.L_GRIP: Vector3(0.36, 0, 0),
		K.L_THIGH: Vector3(-0.09, -0.99, -0.03), K.L_SHIN: Vector3(-0.09, -0.99, 0.04)}, true)
	_poses.coil = _pose({
		K.SPINE: Vector3(0.52, 0, 0), K.HEAD: Vector3(-0.62, 0, 0),
		K.L_ARM: Vector3(-0.42, -0.62, 0.66), K.L_FORE: Vector3(-0.30, -0.93, -0.20), K.L_HAND: Vector3(0.3, 0, 0), K.L_GRIP: Vector3(0.9, 0, 0),
		K.L_THIGH: Vector3(-0.1, -0.9, -0.4), K.L_SHIN: Vector3(-0.1, -0.9, 0.4)}, true)
	_poses.point = _pose({
		K.SPINE: Vector3(1.05, 0.26, 0.10), K.HEAD: Vector3(-0.85, -0.1, 0),
		K.R_ARM: Vector3(0.16, -0.66, -0.73), K.R_FORE: Vector3(0.02, -0.74, -0.67), K.R_HAND: Vector3(0.0, 0.0, 0), K.R_GRIP: Vector3(1, 0, 0),
		K.L_ARM: Vector3(-0.72, -0.28, 0.63), K.L_FORE: Vector3(-0.66, -0.36, 0.66), K.L_HAND: Vector3(0.3, 0, 0), K.L_GRIP: Vector3(0.9, 0, 0),
		K.L_THIGH: Vector3(-0.1, -0.9, -0.4), K.L_SHIN: Vector3(-0.1, -0.9, 0.4), K.R_THIGH: Vector3(0.1, -0.9, -0.4), K.R_SHIN: Vector3(0.1, -0.9, 0.4)})
	_p.resize(K.COUNT)


func _mirror(a: PackedVector3Array) -> PackedVector3Array:
	var p := a.duplicate()
	for k: int in [K.L_ARM, K.L_FORE, K.L_THIGH, K.L_SHIN]:
		var o := k + (4 if k < K.L_THIGH else 3)
		p[k] = Vector3(-a[o].x, a[o].y, a[o].z)
		p[o] = Vector3(-a[k].x, a[k].y, a[k].z)
	for k: int in [K.L_HAND, K.L_GRIP]:
		p[k] = a[k + 4]
		p[k + 4] = a[k]
	p[K.L_FOOT] = a[K.R_FOOT]
	p[K.R_FOOT] = a[K.L_FOOT]
	for k: int in [K.SPINE, K.HEAD, K.HIPS_ROT]:
		p[k] = Vector3(a[k].x, -a[k].y, -a[k].z)
	p[K.SHOULDERS] = Vector3(a[K.SHOULDERS].y, a[K.SHOULDERS].x, a[K.SHOULDERS].z)
	return p


# ---------------------------------------------------------------- events

func _on_landed(impact: float, _point: Vector3, _n: Vector3) -> void:
	_crouch.v += clampf(impact * 0.42, 1.2, 17.0)
	_heavy = 1.0 if impact > 24.0 else 0.0
	landing_crouch = clampf(impact / 34.0, 0.0, 1.0)


func _on_launched(strong: bool) -> void:
	_lead_right = not _lead_right
	if strong:
		_crouch.set_to(0.0)
		for s: Spring in [_chest, _pelvis, _thigh, _shin]:
			s.set_to(1.0)
		_w_lead.x = maxf(_w_lead.x, 0.55)


## Drop every trace of earlier motion: used when a scene places him.
func snap() -> void:
	_mode = -1
	_frame_off = Quaternion.IDENTITY
	var m := hero.model
	var tl := _tilt_target()
	for s: Spring in [_chest, _pelvis, _thigh, _shin]:
		s.set_to(tl)
	for s: Spring in [_bank, _twist, _trail, _pull, _pull_leg, _head_yaw, _head_pitch, _crouch, _lean_x, _lean_z, _leg_x, _leg_z, _w_brake, _w_launch, _w_point]:
		s.set_to(0.0)
	_w_ground.set_to(1.0 if m.mode == M.GROUND else 0.0)
	_w_air.set_to(0.0)
	_w_lead.set_to(0.0)
	_w_stream.set_to(0.0)
	_accel = Vector3.ZERO


# ---------------------------------------------------------------- per frame

static func tilt_for_speed(s: float) -> float:
	if s < 29.0:
		return lerpf(0.10, 0.80, smoothstep(0.0, 29.0, s))
	return lerpf(0.80, 1.0, smoothstep(29.0, 130.0, s))


func _tilt_target() -> float:
	var m := hero.model
	match m.mode:
		M.FLY:
			return tilt_for_speed(m.speed)
		M.LAUNCH:
			return 1.0
		M.GROUND:
			return m.dash * 0.36 + clampf(Vector2(m.velocity.x, m.velocity.z).length() / 7.6, 0.0, 1.0) * 0.10
	return 0.0


func animate(dt: float) -> void:
	dt = minf(dt, 0.1)
	_t += dt
	var m := hero.model
	var mode: int = m.mode
	var flying := mode == M.FLY or mode == M.LAUNCH
	_accel = _accel.lerp(m.accel, 1.0 - exp(-dt * 9.0))

	# ---- frame: where "ahead" and "up" are for the body
	var frame: Quaternion
	if flying:
		var f := m.forward
		var u := (m.up - f * m.up.dot(f)).normalized()
		frame = Basis(f.cross(u), u, -f).get_rotation_quaternion()
	else:
		frame = Quaternion(Vector3.UP, m.facing_yaw)
	if _mode < 0:
		_mode = mode
		_last_frame = frame
	elif mode != _mode:
		var was_fly := _mode == M.FLY or _mode == M.LAUNCH
		if was_fly != flying:
			if mode == M.LAUNCH:
				_frame_off = Quaternion.IDENTITY
			else:
				_frame_off = _frame_off * (_last_frame * frame.inverse())
		if m.boosting and not _was_boosting:
			_lead_right = not _lead_right
		_mode = mode
	_was_boosting = m.boosting
	_frame_off = _frame_off.slerp(Quaternion.IDENTITY, 1.0 - exp(-dt * 6.5))
	_last_frame = frame
	_yaw_frame = frame if not flying else Quaternion(Vector3.UP, m.facing_yaw)

	# ---- unrolling from upright to prone, chest first
	var tl := _tilt_target()
	var braking := m.braking and mode == M.HOVER
	var decel := clampf(_accel.length() / 90.0, 0.0, 1.0) if braking else 0.0
	_w_brake.step(clampf(decel * 1.8, 0.0, 1.0), dt)
	# braking turns the order round: the legs are swung forward first and the torso rises over them
	var bk := clampf(_w_brake.x, 0.0, 1.0)
	var snap_ := 1.0 + 1.6 * bk
	var chest := _chest.step(tl - 0.06 * bk, dt * snap_)
	var pelvis := _pelvis.step(tl - 0.20 * bk, dt * snap_ * 1.15)
	var thigh := _thigh.step(tl - 0.26 * bk, dt * snap_ * 1.75)
	var shin := _shin.step(tl - 0.16 * bk, dt * snap_ * 1.6)

	# ---- turning
	var yaw := m.yaw_rate if flying else 0.0
	var want_bank := 0.0
	if mode == M.FLY:
		want_bank = clampf(atan(m.speed * yaw * tuning.bank_gain / 9.8), -tuning.bank_max, tuning.bank_max)
		want_bank *= smoothstep(3.0, 18.0, m.speed)
	bank = _bank.step(want_bank, dt)
	if camera:
		camera.roll_visual = bank
	_twist.step(yaw, dt)
	_trail.step(yaw, dt)
	var pr := m.pitch_rate if flying else 0.0
	_pull.step(pr, dt)
	_pull_leg.step(pr, dt)

	# ---- leaning in hover and on foot
	var inv := frame.inverse()
	var lv := inv * m.velocity
	var la := inv * _accel
	var hov := 1.0 if mode == M.HOVER else 0.0
	_lean_x.step(hov * clampf(-lv.z / 13.0 + clampf(-la.z / 60.0, -0.5, 0.5), -1.2, 1.2) * tuning.lean * (1.0 - _w_brake.x), dt)
	_lean_z.step(hov * clampf(lv.x / 13.0 + clampf(la.x / 60.0, -0.5, 0.5), -1.2, 1.2) * tuning.lean * 0.8, dt)
	_leg_x.step(hov * clampf(la.z / 34.0 - lv.z / 40.0, -0.8, 0.8), dt)
	_leg_z.step(hov * clampf(la.x / 34.0 + lv.x / 40.0, -0.7, 0.7), dt)

	# ---- mix key poses
	var ground := _w_ground.step(1.0 if mode == M.GROUND else 0.0, dt * (3.0 if mode == M.LAUNCH else 1.0))
	var air := _w_air.step(1.0 if mode == M.AIR and m.velocity.y < 6.0 else 0.0, dt)
	var push := 0.0
	if mode == M.LAUNCH or (m.boosting and m.speed < 560.0) or (mode == M.AIR and m.velocity.y >= 6.0):
		push = 1.0
	elif mode == M.FLY and m.forward.y > 0.55 and m.speed > 20.0:
		push = 0.8
	var lead := clampf(_w_lead.step(push, dt), 0.0, 1.0)
	var dive := smoothstep(-0.45, -0.85, m.forward.y) * smoothstep(35.0, 75.0, m.speed) if mode == M.FLY else 0.0
	var stream := clampf(_w_stream.step(maxf(smoothstep(420.0, 660.0, m.speed), dive) if mode == M.FLY else 0.0, dt), 0.0, 1.0)
	var fly_w := clampf(maxf(pelvis, chest * 0.8), 0.0, 1.0) if flying or _pelvis.x > 0.15 else 0.0
	var mix := [
		[_poses.hover, 1.0],
		[_poses.glide, fly_w],
		[_poses.lead_r if _lead_right else _poses.lead_l, lead],
		[_poses.stream, stream * (1.0 if flying else fly_w)],
		[_poses.fall, clampf(air, 0.0, 1.0)],
		[_poses.stand, clampf(ground, 0.0, 1.0)],
		[_poses.brake, clampf(_w_brake.x, 0.0, 1.0)],
	]
	for k in K.COUNT:
		_p[k] = (mix[0][0] as PackedVector3Array)[k]
	for i in range(1, mix.size()):
		var w: float = mix[i][1]
		if w > 0.003:
			var q: PackedVector3Array = mix[i][0]
			for k in K.COUNT:
				_p[k] = _p[k].lerp(q[k], w)

	# ---- breathing and idle drift
	var br := sin(_t * TAU * tuning.breath_hz)
	var quiet := calm * (1.0 - 0.75 * fly_w)
	_p[K.SPINE].x += (-0.022 * br - 0.10 * inhale + 0.10 * blowing) * maxf(quiet, inhale + blowing)
	_p[K.HEAD].x += 0.014 * br * quiet - 0.10 * inhale + 0.06 * blowing
	_p[K.SHOULDERS] += Vector3(0.035, 0.035, 0) * br * quiet + Vector3(0.14, 0.14, 0) * inhale
	var n1 := sin(_t * 0.83) * 0.6 + sin(_t * 1.37 + 1.0) * 0.4
	var n2 := sin(_t * 0.71 + 2.0) * 0.6 + sin(_t * 1.19 + 4.0) * 0.4
	var hover_w := (1.0 - fly_w) * (1.0 - ground) * calm
	_p[K.L_THIGH] += Vector3(0.012 * n1, 0, 0.030 * n2) * hover_w
	_p[K.R_THIGH] += Vector3(0.010 * n2, 0, -0.026 * n1) * hover_w
	_p[K.L_SHIN].z += 0.030 * n1 * hover_w
	_p[K.R_SHIN].z += 0.034 * n2 * hover_w
	_p[K.L_ARM] += Vector3(0.012 * n2, 0, 0.018 * n1) * hover_w
	_p[K.R_ARM] += Vector3(0.012 * n1, 0, 0.018 * n2) * hover_w
	# at speed the air shivers through him
	var buzz := smoothstep(80.0, 400.0, m.speed) * (1.0 if flying else 0.0) * calm
	if buzz > 0.0:
		var j := Vector3(sin(_t * 41.0), 0, sin(_t * 47.0 + 1.0)) * 0.006 * buzz
		_p[K.L_SHIN] += j
		_p[K.R_SHIN] -= j

	# ---- turn and pull-up follow-through
	var fy := _twist.x
	_p[K.SPINE] += Vector3(-_pull.x * 0.24, fy * tuning.chest_twist * 0.5, -fy * tuning.chest_twist)
	var trail := _trail.x * tuning.leg_trail
	var pl := _pull_leg.x * 0.26
	for k: int in [K.L_THIGH, K.R_THIGH]:
		_p[k] += Vector3(trail, 0, -pl)
	for k: int in [K.L_SHIN, K.R_SHIN]:
		_p[k] += Vector3(trail * 1.35, 0, -pl * 1.2)
	# the outside arm opens like a wing, the inside one tucks in
	if flying:
		var o := clampf(fy * 0.42, -0.5, 0.5) * (1.0 - lead * 0.6) * (1.0 - stream * 0.5)
		_p[K.L_ARM] += Vector3(minf(o, 0.0) * 0.9, -minf(o, 0.0) * 0.25, 0)
		_p[K.L_FORE] += Vector3(minf(o, 0.0) * 0.8, -minf(o, 0.0) * 0.2, 0)
		_p[K.R_ARM] += Vector3(maxf(o, 0.0) * 0.9, maxf(o, 0.0) * 0.25, 0)
		_p[K.R_FORE] += Vector3(maxf(o, 0.0) * 0.8, maxf(o, 0.0) * 0.2, 0)
	# hanging legs swing against acceleration
	for k: int in [K.L_THIGH, K.R_THIGH]:
		_p[k] += Vector3(-_leg_z.x * 0.32, 0, -_leg_x.x * -0.34)
	for k: int in [K.L_SHIN, K.R_SHIN]:
		_p[k] += Vector3(-_leg_z.x * 0.42, 0, -_leg_x.x * -0.46)

	# ---- segment tilt differences: chest ahead of pelvis ahead of legs
	var q90 := PI * 0.5
	_p[K.SPINE].x += clampf((chest - pelvis) * q90, -0.5, 0.7)
	var th := (thigh - pelvis) * q90
	var sh := (shin - pelvis) * q90

	# ---- head: look where he is going, ahead of the turn
	var hy := _head_yaw.step(clampf(yaw * tuning.head_lead, -0.75, 0.75), dt)
	var hp := _head_pitch.step(clampf(pr * 0.30, -0.5, 0.5), dt)
	_p[K.HEAD] += Vector3(-hp, hy, 0)
	if flying:
		# keep his eyes on the horizon of the path whatever the body tilt
		_p[K.HEAD].x += (0.80 - pelvis) * 0.9 * (1.0 - stream) + 0.12 * stream
	_p[K.HEAD].z += 0.10 * listening
	_p[K.HEAD].y += 0.22 * listening

	# ---- crouch: launch compression, landings, lifting
	var crouch_to := maxf(m.charge, reach_down * 0.9) if mode == M.GROUND else 0.0
	var cr := clampf(_crouch.step(crouch_to, dt), -0.12, 1.0)
	_heavy = move_toward(_heavy, 0.0, dt * 1.25)
	var pt := clampf(_w_point.step(1.0 if _heavy > 0.35 and mode == M.GROUND else 0.0, dt), 0.0, 1.0)
	if mode == M.GROUND or ground > 0.05:
		var c := clampf(cr, 0.0, 1.0) * ground
		_blend(_poses.coil, clampf(maxf(m.charge, 0.0) * 1.0 + c * 0.45, 0.0, 1.0) * (1.0 - pt))
		_blend(_poses.point, pt * ground)

	_ground_cycle(dt, ground, cr, pt)
	_compose(dt, frame, pelvis, th, sh, cr * ground, pt * ground)
	if not scripted:
		_face(dt)


func _blend(q: PackedVector3Array, w: float) -> void:
	if w > 0.003:
		for k in K.COUNT:
			if k < K.L_THIGH or k > K.R_FOOT:
				_p[k] = _p[k].lerp(q[k], w)


# ---------------------------------------------------------------- walking and running

var _foot_l := Vector3.ZERO           ## ankle targets in root space, valid while _gait_w > 0
var _foot_r := Vector3.ZERO
var _toe_l := 0.0
var _toe_r := 0.0
var _hip_bob := Vector3.ZERO
var _hip_turn := 0.0


func _ground_cycle(dt: float, ground: float, cr: float, pt: float) -> void:
	var m := hero.model
	var lv := _last_frame.inverse() * m.velocity
	var flat := Vector2(lv.x, -lv.z)
	var s := flat.length()
	_gait = lerpf(_gait, 1.0 if s > 0.25 else 0.0, 1.0 - exp(-dt * 9.0))
	var run := smoothstep(2.6, 5.6, s)
	var dash := m.dash
	var stride := lerpf(tuning.walk_stride, tuning.run_stride, run) * lerpf(0.72, 1.0, smoothstep(0.3, 1.8, s))
	var hz := s / maxf(stride, 0.1)
	if hz > tuning.step_hz_max:
		hz = tuning.step_hz_max + (1.0 - exp(-(hz - tuning.step_hz_max) * 0.1)) * 1.4
		stride = minf(s / hz, 2.2)
	var before := floori(step_phase)
	step_phase += hz * dt
	if floori(step_phase) != before and _gait > 0.5:
		foot_events += 1
	var dir := Vector3(flat.x, 0, -flat.y) / maxf(s, 0.001)
	var duty := lerpf(0.62, 0.36, run)            # share of the cycle each foot is down
	var width := lerpf(0.115, 0.075, run)
	var ankle := _rp("foot_l").y
	for side in 2:
		var ph := fposmod(step_phase * 0.5 + side * 0.5, 1.0)
		var fwd: float
		var up := 0.0
		var toe := 0.0
		if ph < duty:
			var q := ph / duty
			fwd = lerpf(0.5, -0.5, q)
			up = 0.075 * smoothstep(0.70, 1.0, q)
			toe = lerpf(-0.30 * (1.0 - run), 0.0, smoothstep(0.0, 0.16, q)) + 0.75 * smoothstep(0.62, 1.0, q)
		else:
			var q := (ph - duty) / (1.0 - duty)
			var e := q * q * (3.0 - 2.0 * q)
			fwd = lerpf(-0.5, 0.5, e)
			up = lerpf(0.075, 0.0, e) + sin(PI * minf(q * 1.12, 1.0)) * lerpf(0.10, 0.36, run)
			toe = lerpf(0.75, -0.30 * (1.0 - run), smoothstep(0.1, 0.85, q)) + 0.35 * run * sin(PI * q)
		var reach := stride * duty * 2.0 * 0.5 if duty > 0.5 else stride * duty
		var foot := dir * fwd * reach * 1.04
		foot.x += width * (-1.0 if side == 0 else 1.0)
		foot.y = ankle + up
		var stand := Vector3((-0.125 if side == 0 else 0.135), ankle, 0.045 if side == 0 else -0.05)
		if pt > 0.01:
			stand = stand.lerp(Vector3(-0.17 if side == 0 else 0.20, ankle + (0.0 if side == 0 else 0.05), -0.26 if side == 0 else 0.34), pt)
		foot = stand.lerp(foot, _gait)
		if side == 0:
			_foot_l = foot
			_toe_l = toe * _gait
		else:
			_foot_r = foot
			_toe_r = lerpf(toe * _gait, 0.9, pt)
	# hips: drop on contact, rise over the standing leg, turn with the stride
	var c2 := cos(step_phase * TAU)
	var c1 := sin(step_phase * PI)
	_hip_bob = Vector3(-c1 * 0.018 * (1.0 - run), (-0.020 * c2 if run < 0.5 else 0.032 * c2) * _gait - 0.045 * run * _gait, 0)
	_hip_turn = c1 * lerpf(0.10, 0.16, run) * _gait
	_hip_bob.y -= maxf(0.47 * clampf(cr, -0.1, 1.0), 0.50 * pt)
	if ground < 0.05:
		return
	# arms swing against the legs
	var a := c1 * _gait * ground
	var amp := lerpf(0.30, 0.95, run)
	if dash < 0.5 and grip_weight < 0.5:
		var bend := lerpf(0.10, 1.0, run) * _gait * ground
		for side in 2:
			var sg := -1.0 if side == 0 else 1.0
			var sw := a * sg * amp
			var k := K.L_ARM if side == 0 else K.R_ARM
			_p[k] = _p[k] + Vector3(0, absf(sw) * 0.12, -sw * 0.9)
			var fore := Vector3(sg * 0.02, -0.95, -0.22 - sw * 0.7).lerp(Vector3(-sg * 0.16, -0.10 + maxf(sw, 0.0) * 0.85, -0.98 - sw * 0.2), bend)
			_p[k + 1] = _p[k + 1].lerp(fore, _gait * ground)
			_p[k + 3].x = lerpf(_p[k + 3].x, 0.85, bend)
	elif grip_weight < 0.5:
		for side in 2:
			var sg := -1.0 if side == 0 else 1.0
			var k := K.L_ARM if side == 0 else K.R_ARM
			_p[k] = _p[k].lerp(Vector3(sg * 0.42, -0.45, 0.78), dash * ground)
			_p[k + 1] = _p[k + 1].lerp(Vector3(sg * 0.25, -0.40, 0.88), dash * ground)
			_p[k + 3].x = lerpf(_p[k + 3].x, 0.9, dash)
	_p[K.SPINE] += Vector3(0.05 * run + 0.10 * dash, -_hip_turn * 1.7, 0) * ground
	_p[K.HEAD] += Vector3(-0.10 * run - 0.35 * dash, _hip_turn * 0.8, 0) * ground


# ---------------------------------------------------------------- solving

static func _arc(a: Vector3, b: Vector3) -> Quaternion:
	var d := a.dot(b)
	if d > 0.99999:
		return Quaternion.IDENTITY
	if d < -0.9999:
		var o := a.cross(Vector3.RIGHT)
		if o.length_squared() < 0.01:
			o = a.cross(Vector3.FORWARD)
		return Quaternion(o.normalized(), PI)
	return Quaternion(a, b)


## Rotations of an upper and lower limb that point them along d1 and d2 with the joint bending the way
## the joint really bends.
func _limb(kind: String, r1: Vector3, r2: Vector3, d1: Vector3, d2: Vector3, twist_k: float) -> Array[Quaternion]:
	var q := _arc(r1, d1)
	var h := d1.cross(d2)
	var l := h.length()
	if l > 0.06:
		h /= l
		var h0: Vector3 = q * (_hinge[kind] as Vector3)
		h0 = (h0 - d1 * h0.dot(d1)).normalized()
		var ang := clampf(h0.signed_angle_to(h, d1), -1.7, 1.7) * smoothstep(0.06, 0.40, l) * twist_k
		q = Quaternion(d1, ang) * q
	return [q, _arc(q * r2, d2) * q]


## Directions of the two bones that carry a joint chain from a to b.
static func _ik(a: Vector3, b: Vector3, l1: float, l2: float, pole: Vector3) -> Array[Vector3]:
	var d := b - a
	var len_ := clampf(d.length(), absf(l1 - l2) + 0.01, (l1 + l2) * 0.9985)
	var n := d.normalized()
	var ca := clampf((l1 * l1 + len_ * len_ - l2 * l2) / (2.0 * l1 * len_), -1.0, 1.0)
	var o := (pole - n * pole.dot(n)).normalized()
	var u := n * ca + o * sqrt(1.0 - ca * ca)
	return [u, (n * len_ - u * l1).normalized()]


static func _euler(v: Vector3) -> Quaternion:
	return Quaternion(Vector3.UP, v.y) * Quaternion(Vector3.LEFT, v.x) * Quaternion(Vector3.FORWARD, v.z)


func _compose(dt: float, frame: Quaternion, pelvis: float, th: float, sh: float, crouch: float, point: float) -> void:
	var sk := rig.skel
	var b := rig.bone
	var ground := clampf(_w_ground.x, 0.0, 1.0)
	var t1 := 1.0 - fposmod(0.0, 1.0)
	# root: pivot at the hips
	var root := _frame_off * frame
	root = root * Quaternion(Vector3.FORWARD, bank * smoothstep(0.0, 0.5, pelvis))
	root = root * Quaternion(Vector3.LEFT, pelvis * PI * 0.5 + _lean_x.x) * Quaternion(Vector3.FORWARD, _lean_z.x)
	_root = root
	var bobv := Vector3.ZERO
	if ground < 0.99 and hero.model.mode == M.HOVER:
		bobv = Vector3(sin(_t * TAU * tuning.bob_hz * 0.63), sin(_t * TAU * tuning.bob_hz), sin(_t * TAU * tuning.bob_hz * 0.47 + 1.0) * 0.6) * tuning.bob * calm
	rig.global_transform = Transform3D(Basis(root), hero.draw_pos + bobv - root * Vector3(0, HIP, 0))

	# hips
	var hip_off := _hip_bob * ground + _p[K.HIPS]
	var hips_q := _euler(_p[K.HIPS_ROT]) * Quaternion(Vector3.UP, _hip_turn * ground)
	var pr := _rp("pelvis")
	sk.set_bone_pose_position(b["pelvis"], pr - _rp("Root") + hip_off)
	sk.set_bone_pose_rotation(b["pelvis"], hips_q)

	# spine and head
	var sp := _p[K.SPINE]
	var s1 := _euler(sp * 0.30)
	var s2 := _euler(sp * 0.35)
	var s3 := _euler(sp * 0.35)
	var chest_q := hips_q * s1 * s2 * s3
	var hd := _p[K.HEAD]
	var nk := _euler(hd * 0.45)
	var hq := _euler(hd * 0.55)
	# aim: turn chest, neck and head towards the target around one shared axis
	if look_weight > 0.002 and look_dir != Vector3.ZERO:
		var hg := chest_q * nk * hq
		var want := root.inverse() * look_dir
		var fwd := hg * Vector3.FORWARD
		var delta := _arc(fwd, want)
		var ang := delta.get_angle()
		var axis := delta.get_axis() if ang > 0.001 else Vector3.UP
		ang = minf(ang, 2.1) * look_weight
		var dq := Quaternion(axis, ang * 0.30)
		var cg := dq * chest_q
		var ng := Quaternion(axis, ang * 0.62) * (chest_q * nk)
		var hg2 := Quaternion(axis, ang) * hg
		# keep the crown of the head up rather than rolling with the shortest arc
		var up_now := hg2 * Vector3.UP
		var up_want := (root.inverse() * Vector3.UP).lerp(up_now, 0.35)
		var f2 := hg2 * Vector3.FORWARD
		up_want = (up_want - f2 * up_want.dot(f2))
		if up_want.length() > 0.2:
			var ra := clampf(up_now.signed_angle_to(up_want.normalized(), f2), -0.6, 0.6)
			hg2 = Quaternion(f2, ra * look_weight * 0.7) * hg2
		s3 = (hips_q * s1 * s2).inverse() * cg
		nk = cg.inverse() * ng
		hq = ng.inverse() * hg2
		chest_q = cg
	sk.set_bone_pose_rotation(b["spine_01"], s1)
	sk.set_bone_pose_rotation(b["spine_02"], s2)
	sk.set_bone_pose_rotation(b["spine_03"], s3)
	sk.set_bone_pose_rotation(b["neck_01"], nk)
	sk.set_bone_pose_rotation(b["head"], hq)

	# arms
	for side in 2:
		var s := "l" if side == 0 else "r"
		var k := K.L_ARM if side == 0 else K.R_ARM
		var sg := -1.0 if side == 0 else 1.0
		var raise_ := (_p[K.SHOULDERS].x if side == 0 else _p[K.SHOULDERS].y)
		var d1 := _p[k].normalized()
		var d2 := _p[k + 1].normalized()
		var w := grip_weight
		var hand_to := grip_l if side == 0 else grip_r
		var plant := point if side == 1 else 0.0
		if plant > w:
			# a heavy landing: knuckles to the ground in front of him
			w = plant
			hand_to = hero.soles() + _yaw_frame * Vector3(0.16, 0.055, -0.40)
		if w > 0.002 and plant < 0.01:
			raise_ += 0.25 * w * clampf(((root * chest_q).inverse() * (grip_l if side == 0 else grip_r - hero.draw_pos)).y, -0.2, 1.0)
		var cl := Quaternion(Vector3.FORWARD, sg * -raise_)
		var qa: Array[Quaternion]
		if w > 0.002:
			var sh_pos := _chest_point("upperarm_" + s, hips_q, s1, s2, s3, cl, "clavicle_" + s, hip_off)
			var to := rig.global_transform.affine_inverse() * hand_to
			var ci := chest_q.inverse()
			var pole := Vector3(sg * 0.9, -0.35, 0.45)
			var r := _ik(Vector3.ZERO, ci * (to - sh_pos), _len["arm_" + s], _len["fore_" + s], pole)
			d1 = d1.slerp(r[0], w).normalized()
			d2 = d2.slerp(r[1], w).normalized()
		qa = _limb("arm_" + s, _rest_dir["arm_" + s], _rest_dir["fore_" + s], d1, d2, 0.85)
		var tw := _p[k + 2]
		var fore := Quaternion(d2, tw.x * sg * 0.4) * qa[1]
		var hand := Quaternion(d2, tw.x * sg * 0.6)
		var pg: Vector3 = hand * fore * (_palm[s] as Vector3)
		hand = Quaternion(d2.cross(pg).normalized(), tw.y) * hand
		var hand_g := hand * fore
		if w > 0.002 and plant < 0.01:
			# open palms flat against the load
			var ci2 := (root * chest_q).inverse()
			var pn: Vector3 = hand_g * (_palm[s] as Vector3)
			hand_g = Quaternion.IDENTITY.slerp(_arc(pn, (ci2 * grip_up).normalized()), w) * hand_g
			_p[k + 3].x = lerpf(_p[k + 3].x, 0.10, w)
		sk.set_bone_pose_rotation(b["clavicle_" + s], cl)
		sk.set_bone_pose_rotation(b["upperarm_" + s], cl.inverse() * qa[0])
		sk.set_bone_pose_rotation(b["lowerarm_" + s], qa[0].inverse() * fore)
		sk.set_bone_pose_rotation(b["hand_" + s], fore.inverse() * hand_g)

	# legs
	var tq := Quaternion(Vector3.LEFT, th)
	var sq := Quaternion(Vector3.LEFT, sh)
	for side in 2:
		var s := "l" if side == 0 else "r"
		var k := K.L_THIGH if side == 0 else K.R_THIGH
		var d1 := tq * _p[k].normalized()
		var d2 := sq * _p[k + 1].normalized()
		var foot_pitch := _p[k + 2].x
		var toe := _p[k + 2].y
		if ground > 0.002:
			var hp: Vector3 = pr + hip_off + hips_q * (_rp("thigh_" + s) - pr)
			var target := _foot_l if side == 0 else _foot_r
			# stand on the slope he is standing on
			var fn := root.inverse() * hero.floor_normal
			if fn.y > 0.5:
				target.y += clampf(-(fn.x * target.x + fn.z * target.z) / fn.y, -0.35, 0.35)
			# the frame may lean: keep the feet under him, on the ground
			var lean_fix := root.inverse() * _yaw_frame
			target = lean_fix * (target - Vector3(0, HIP, 0)) + Vector3(0, HIP, 0)
			var r := _ik(hp, target, _len["thigh_" + s], _len["shin_" + s], lean_fix * Vector3((-0.18 if side == 0 else 0.18), 0.0, -1.0))
			var hi := hips_q.inverse()
			d1 = d1.slerp(hi * r[0], ground).normalized()
			d2 = d2.slerp(hi * r[1], ground).normalized()
			toe = lerpf(toe, 0.0, ground)
		var ql := _limb("leg_" + s, _rest_dir["thigh_" + s], _rest_dir["shin_" + s], d1, d2, 0.6)
		var foot_q := ql[1] * Quaternion(Vector3.LEFT, -foot_pitch)
		if ground > 0.002:
			var flat := hips_q.inverse() * root.inverse() * _yaw_frame
			var tilt_n := _arc(Vector3.UP, _yaw_frame.inverse() * hero.floor_normal)
			var lift := _toe_l if side == 0 else _toe_r
			var fg := flat * tilt_n * Quaternion(Vector3.UP, (0.16 if side == 0 else -0.16) * (1.0 - 0.6 * _gait)) * Quaternion(Vector3.LEFT, lift)
			foot_q = foot_q.slerp(fg, ground)
			toe = lerpf(toe, -maxf(lift, 0.0) * 0.8, ground)
		sk.set_bone_pose_rotation(b["thigh_" + s], ql[0])
		sk.set_bone_pose_rotation(b["calf_" + s], ql[0].inverse() * ql[1])
		sk.set_bone_pose_rotation(b["foot_" + s], ql[1].inverse() * foot_q)
		sk.set_bone_pose_rotation(b["ball_" + s], Quaternion(Vector3.LEFT, toe))
	_curl(Vector2(_p[K.L_GRIP].x, _p[K.R_GRIP].x))


func _chest_point(n: String, hips: Quaternion, s1: Quaternion, s2: Quaternion, s3: Quaternion, cl: Quaternion, clav: String, off: Vector3) -> Vector3:
	var a := _rp("pelvis") + off
	var p1 := a + hips * (_rp("spine_01") - _rp("pelvis"))
	var q := hips * s1
	var p2 := p1 + q * (_rp("spine_02") - _rp("spine_01"))
	q = q * s2
	var p3 := p2 + q * (_rp("spine_03") - _rp("spine_02"))
	q = q * s3
	var p4 := p3 + q * (_rp(clav) - _rp("spine_03"))
	return p4 + q * cl * (_rp(n) - _rp(clav))


func _curl(g: Vector2) -> void:
	if g.distance_to(_grip_now) < 0.004:
		return
	_grip_now = g
	for f: Array in _fingers:
		var c := g.x if f[3] == "l" else g.y
		rig.skel.set_bone_pose_rotation(f[0], Quaternion(f[1], float(f[2]) * c))


# ---------------------------------------------------------------- face

func _face(dt: float) -> void:
	_blink -= dt
	if _blink < 0.0:
		_blink = randf_range(2.2, 5.5)
		_blink_t = 0.0
	var bl := 0.0
	if _blink_t >= 0.0:
		_blink_t += dt
		bl = smoothstep(0.0, 0.07, _blink_t) * (1.0 - smoothstep(0.10, 0.22, _blink_t))
		if _blink_t > 0.24:
			_blink_t = -1.0
	var wind := smoothstep(40.0, 260.0, hero.model.speed) if hero.is_flying() else 0.0
	var f := {
		"blink_l": bl, "blink_r": bl,
		"squint": 0.12 + 0.45 * wind + 0.5 * expression.get("squint", 0.0),
		"brow_down": 0.15 * wind + 0.3 * strain + expression.get("brow_down", 0.0),
		"smile": 0.10 * (1.0 - wind) + expression.get("smile", 0.0),
		"blow": blowing,
		"jaw_open": 0.35 * inhale * (1.0 - blowing) + expression.get("jaw_open", 0.0),
		"v_mbp": 0.25 * strain,
		"wide": expression.get("wide", 0.0),
	}
	for k: String in f:
		var v: float = f[k]
		if absf(float(_face_cache.get(k, -1.0)) - v) > 0.004:
			_face_cache[k] = v
			rig.face(k, v)


## World orientation of the body root this frame.
func root_basis() -> Basis:
	return Basis(_root)


## Smoothed world acceleration of the body, for cloth and camera.
func body_accel() -> Vector3:
	return _accel
