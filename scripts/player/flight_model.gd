class_name FlightModel
extends RefCounted
## Pure flight and movement logic: intent in, velocity and attitude out. No nodes, no engine queries,
## so the feel can be tuned and tested headless at any tick rate. HeroController owns collisions and
## reports contacts back through the on_* functions.

enum Mode { GROUND, AIR, HOVER, FLY, LAUNCH }

signal mode_changed(from: Mode, to: Mode)
signal launched(strong: bool)
signal leapt
signal brake_started(speed: float)
signal boost_started
signal boost_ended
signal sound_barrier

const UP := Vector3.UP

var t: FlightTuning
var mode: Mode = Mode.HOVER
var velocity := Vector3.ZERO
var forward := Vector3.FORWARD     ## flight path / facing direction
var up := Vector3.UP               ## "unbanked" up that travels over the top with him
var speed := 0.0                   ## along-path speed in FLY and LAUNCH
var slip := Vector3.ZERO           ## leftover velocity after an abrupt change of direction
var yaw_rate := 0.0                ## rad/s, smoothed
var pitch_rate := 0.0
var accel := Vector3.ZERO          ## world acceleration of the last tick (drives cape, camera, pose)
var travel := Vector3.ZERO         ## metres to move this tick: the average of old and new velocity
var boosting := false
var braking := false
var landing := false               ## descending because Land was pressed
var facing_yaw := 0.0              ## body heading used on foot and in hover
var dash := 0.0                    ## 0..1 how far into ground super-speed
var charge := 0.0                  ## 0..1 launch compression while Flight is held on the ground
var boost_time := 0.0
var mode_time := 0.0
var clearance := 1.0e9             ## metres of air below, reported by the controller
var ahead := 1.0e9                 ## metres to solid ground along the path, reported by the controller

var _hold := 0.0
var _holding := false
var _compress := 0.0
var _boom_armed := true
var _launch_dir := UP


func _init(tuning: FlightTuning) -> void:
	t = tuning


func set_mode(m: Mode) -> void:
	if m == mode:
		return
	var old := mode
	mode = m
	mode_time = 0.0
	if m != Mode.FLY and m != Mode.LAUNCH:
		if boosting:
			boosting = false
			boost_ended.emit()
	if m != Mode.HOVER:
		braking = false
		landing = false
	mode_changed.emit(old, m)


## Put the model straight into cruise. Used for the first playable frame.
func start_cruise(dir: Vector3, at_speed: float) -> void:
	set_mode(Mode.FLY)
	forward = dir.normalized()
	up = _level_up(forward)
	speed = at_speed
	slip = Vector3.ZERO
	yaw_rate = 0.0
	pitch_rate = 0.0
	velocity = forward * speed
	facing_yaw = _yaw_of(forward)
	accel = Vector3.ZERO


func step(dt: float, inp: HeroInput) -> void:
	var before := velocity
	mode_time += dt
	match mode:
		Mode.GROUND:
			_ground(dt, inp)
		Mode.AIR:
			_air(dt, inp)
		Mode.HOVER:
			_hover(dt, inp)
		Mode.FLY:
			_fly(dt, inp)
		Mode.LAUNCH:
			_launch(dt, inp)
	accel = (velocity - before) / maxf(dt, 0.0001)
	travel = (before + velocity) * 0.5 * dt
	var s := velocity.length()
	if _boom_armed and s >= t.sound_speed:
		_boom_armed = false
		sound_barrier.emit()
	elif not _boom_armed and s < t.sound_speed * 0.86:
		_boom_armed = true


# ---------------------------------------------------------------- on foot

func _ground(dt: float, inp: HeroInput) -> void:
	velocity.y = minf(velocity.y, 0.0)
	var flat := Vector3(velocity.x, 0.0, velocity.z)
	var wish := _camera_flat(inp.view, inp.move)
	var mag := minf(inp.move.length(), 1.0)
	var target := 0.0
	if mag > 0.01:
		target = lerpf(t.walk_speed, t.run_speed, smoothstep(0.35, 0.95, mag)) * minf(mag * 3.0, 1.0)
	var s := flat.length()
	dash = move_toward(dash, 1.0 if (inp.boost and mag > 0.3) else 0.0, dt * 4.0)
	if inp.boost and mag > 0.3:
		target = t.dash_speed * smoothstep(0.3, 0.95, mag)
	if mag > 0.01 and wish.length_squared() > 0.0001:
		var want_yaw := _yaw_of(wish)
		var turn := deg_to_rad(lerpf(t.ground_turn_slow, t.ground_turn_fast, clampf(s / 60.0, 0.0, 1.0)))
		facing_yaw = _rotate_yaw(facing_yaw, want_yaw, turn * dt)
		var aim := absf(angle_difference(facing_yaw, want_yaw))
		target *= clampf(1.15 - aim / PI * 1.4, 0.15, 1.0)
	var rate := t.ground_accel
	if target < s:
		rate = t.ground_stop + s * 1.8
	elif inp.boost:
		rate = t.dash_accel + s * 0.25
	s = move_toward(s, target, rate * dt)
	flat = _dir_of(facing_yaw) * s
	velocity.x = flat.x
	velocity.z = flat.z
	forward = _dir_of(facing_yaw)
	up = UP
	speed = s

	if inp.flight_pressed:
		_holding = true
		_hold = 0.0
	if _holding:
		_hold += dt
		charge = clampf((_hold - t.launch_hold * 0.5) / t.launch_compress, 0.0, 1.0)
		if inp.flight_released or not inp.flight_down:
			_holding = false
			if _hold < t.launch_hold:
				lift_off()
			else:
				launch(inp)
			charge = 0.0
			return
		if _hold >= t.launch_hold + t.launch_compress:
			_holding = false
			charge = 0.0
			launch(inp)
			return
	else:
		charge = 0.0
	if inp.leap:
		leap(inp)


## Gentle take-off: heels first, then the ground is simply no longer there.
func lift_off() -> void:
	set_mode(Mode.HOVER)
	velocity.y = maxf(velocity.y, 3.4)
	_compress = 0.0
	launched.emit(false)


func launch(inp: HeroInput) -> void:
	var lean := Vector3.ZERO
	if inp.move.length() > 0.25:
		lean = _camera_flat(inp.view, inp.move) * 0.55
	elif velocity.length() > 9.0:
		lean = velocity.normalized() * 0.45
	_launch_dir = (UP + lean).normalized()
	var side := _dir_of(facing_yaw)
	set_mode(Mode.LAUNCH)
	forward = _launch_dir
	up = _perp(-side, forward)
	speed = maxf(speed * 0.4, 9.0)
	velocity = forward * speed
	slip = Vector3.ZERO
	yaw_rate = 0.0
	pitch_rate = 0.0
	launched.emit(true)


func leap(inp: HeroInput) -> void:
	var flat := Vector3(velocity.x, 0.0, velocity.z)
	var dir := _dir_of(facing_yaw)
	if inp.move.length() > 0.2:
		dir = _camera_flat(inp.view, inp.move).normalized()
		facing_yaw = _yaw_of(dir)
	var push := 0.0
	if inp.move.length() > 0.2:
		push = maxf(t.leap_forward, flat.length() * 1.15)
	velocity = dir * push + UP * (t.leap_rise + minf(flat.length(), 60.0) * 0.22)
	set_mode(Mode.AIR)
	leapt.emit()


func _air(dt: float, inp: HeroInput) -> void:
	var wish := _camera_flat(inp.view, inp.move)
	var flat := Vector3(velocity.x, 0.0, velocity.z)
	if wish.length_squared() > 0.01:
		var target := wish * maxf(flat.length(), t.run_speed * 1.4)
		flat = flat.move_toward(target, t.air_control * dt)
		facing_yaw = _rotate_yaw(facing_yaw, _yaw_of(wish), deg_to_rad(300.0) * dt)
	velocity.x = flat.x
	velocity.z = flat.z
	velocity.y = maxf(velocity.y - t.gravity * dt, -t.fall_speed_max)
	forward = _dir_of(facing_yaw)
	up = UP
	speed = velocity.length()
	dash = move_toward(dash, 0.0, dt)
	if inp.boost:
		_enter_fly(_launch_direction(inp), true)
	elif inp.flight_pressed:
		if flat.length() > 9.0 or velocity.y > 12.0:
			var d := velocity.normalized()
			if d.y < -0.2:
				d = (flat.normalized() + UP * 0.05).normalized()
			_enter_fly(d, false)
		else:
			set_mode(Mode.HOVER)
			braking = velocity.length() > t.hover_speed * 1.2


# ---------------------------------------------------------------- hover and brake

func _hover(dt: float, inp: HeroInput) -> void:
	if inp.boost and not inp.brake and mode_time > 0.02:
		_enter_fly(_launch_direction(inp), true)
		_fly(dt, inp)
		return
	if inp.flight_pressed:
		inp.flight_pressed = false
		_enter_fly(_cruise_direction(inp), false)
		_fly(dt, inp)
		return
	var mag := minf(inp.move.length(), 1.0)
	var wish := Vector3.ZERO
	if mag > 0.0:
		wish = _camera_flat(inp.view, inp.move).normalized() * pow(mag, t.hover_curve) * t.hover_speed
	wish.y = signf(inp.rise) * pow(absf(inp.rise), 1.5) * t.hover_rise
	if absf(inp.rise) > 0.05 or mag > 0.6 and landing and inp.land:
		landing = false
	if inp.land:
		landing = clearance < t.land_max_height
	if landing:
		wish.y = -clampf(clearance * 1.7, 2.2, 21.0)
	# A gentle take-off keeps rising to a comfortable height unless the player says otherwise.
	if mode_time < 1.1 and not braking and not landing and absf(inp.rise) < 0.05 \
			and clearance < t.hover_lift_height and _compress == 0.0:
		wish.y = maxf(wish.y, (t.hover_lift_height - clearance) * 2.6 + 0.5)
	else:
		_compress = 1.0

	var s := velocity.length()
	if braking and s > t.hover_speed * 1.05:
		# Exact solution of ds/dt = -(k s + c): the same stop at any tick rate.
		var ns := (s + t.brake_c / t.brake_k) * exp(-t.brake_k * dt) - t.brake_c / t.brake_k
		ns = maxf(ns, 0.0)
		velocity = velocity * (ns / s)
		velocity += wish * (1.0 - exp(-dt / 0.35))
	else:
		braking = braking and s > 2.5
		var stopping := wish.length_squared() < velocity.length_squared()
		var tau := t.hover_tau_stop if stopping else t.hover_tau_start
		velocity = wish + (velocity - wish) * exp(-dt / tau)
		if wish == Vector3.ZERO and velocity.length_squared() < 0.0009:
			velocity = Vector3.ZERO
	speed = velocity.length()
	forward = _dir_of(facing_yaw)
	up = UP
	slip = Vector3.ZERO
	yaw_rate = move_toward(yaw_rate, 0.0, dt * 6.0)
	pitch_rate = move_toward(pitch_rate, 0.0, dt * 6.0)


## Turn the body in hover. Called by the controller, which knows whether he is aiming or drifting.
func face(yaw: float, rate_deg: float, dt: float) -> void:
	facing_yaw = _rotate_yaw(facing_yaw, yaw, deg_to_rad(rate_deg) * dt)
	forward = _dir_of(facing_yaw)


func brake() -> void:
	var s := velocity.length()
	boosting = false
	facing_yaw = _yaw_of(forward) if absf(forward.y) < 0.97 else _yaw_of(-up * signf(forward.y))
	set_mode(Mode.HOVER)
	braking = true
	_compress = 1.0
	brake_started.emit(s)


# ---------------------------------------------------------------- forward flight

func _launch(dt: float, inp: HeroInput) -> void:
	if inp.brake:
		brake()
		_hover(dt, inp)
		return
	speed = move_toward(speed, t.launch_speed, t.launch_accel * dt)
	if inp.boost:
		_enter_fly(forward, true)
		return
	if inp.move.length() > 0.2 and mode_time > 0.28:
		_steer(dt, inp, 0.8)
		if mode_time > 0.55:
			_enter_fly(forward, false)
			return
	if mode_time > t.launch_time:
		brake()
		return
	velocity = forward * speed


func _fly(dt: float, inp: HeroInput) -> void:
	if inp.brake or inp.flight_pressed:
		brake()
		inp.flight_pressed = false
		_hover(dt, inp)      # decelerate on this very tick
		return
	if inp.land and clearance < t.land_max_height:
		brake()
		landing = true
		inp.land = false
		_hover(dt, inp)
		return
	if inp.boost != boosting:
		boosting = inp.boost
		if boosting:
			boost_time = 0.0
			boost_started.emit()
		else:
			boost_ended.emit()
	_steer(dt, inp, 1.0)
	_level(dt, inp)

	var g := -9.81 * t.dive_gravity * forward.y      # positive while descending
	if boosting:
		boost_time += dt
		var a := t.boost_accel(speed) + (g if g > 0.0 else g * 0.2)
		a += t.boost_kick * exp(-boost_time / t.boost_kick_tau)
		# Midpoint step keeps 30, 60 and 120 Hz within a fraction of a percent of each other.
		var mid := t.boost_accel(speed + a * dt * 0.5) + (g if g > 0.0 else g * 0.2)
		mid += t.boost_kick * exp(-boost_time / t.boost_kick_tau)
		speed = minf(speed + mid * dt, t.top_speed)
	else:
		var settle := t.cruise_speed + g / t.coast_rate
		settle = maxf(settle, t.climb_floor_speed)
		if speed < settle and speed < t.cruise_speed:
			speed = move_toward(speed, minf(settle, t.cruise_speed), t.cruise_accel * dt)
		speed = settle + (speed - settle) * exp(-t.coast_rate * dt)
	slip *= exp(-dt / 0.22)
	velocity = forward * speed + slip
	facing_yaw = _yaw_of(forward) if absf(forward.y) < 0.98 else facing_yaw


func _steer(dt: float, inp: HeroInput, authority: float) -> void:
	var want_yaw := -inp.move.x * t.yaw_rate(speed) * authority
	var py := inp.move.y * inp.pitch_sign
	var pmax := t.pitch_rate(speed)
	if py > 0.0 and forward.y < 0.0 and up.y > 0.0:
		# Pulling out of a dive: more authority, and as much as it takes when the ground is close.
		var gain := lerpf(1.0, t.pull_up_boost, clampf(-forward.y * 2.0, 0.0, 1.0))
		var need := speed * (1.0 - sqrt(maxf(1.0 - forward.y * forward.y, 0.0))) / maxf(clearance - 3.0, 1.0)
		gain = clampf(maxf(gain, need / maxf(pmax, 0.01) * 1.1), 1.0, t.pull_up_assist)
		pmax *= gain
	var want_pitch := py * pmax * authority
	var k := 1.0 - exp(-dt / t.steer_tau(speed))
	yaw_rate += (want_yaw - yaw_rate) * k
	pitch_rate += (want_pitch - pitch_rate) * k

	var right := forward.cross(up).normalized()
	forward = forward.rotated(right, pitch_rate * dt).normalized()
	up = right.cross(forward).normalized()
	# Yaw about the world vertical normally; near vertical, about his own spine, which never flips.
	var steep := smoothstep(0.80, 0.97, absf(forward.y))
	var axis := (UP * (1.0 if up.y >= 0.0 else -1.0)).lerp(up, steep)
	if axis.length_squared() < 0.01:
		axis = up
	axis = axis.normalized()
	forward = forward.rotated(axis, yaw_rate * dt).normalized()
	up = up.rotated(axis, yaw_rate * dt)
	up = (up - forward * up.dot(forward)).normalized()


## Roll the unbanked reference back to upright. While the thumb keeps pulling he may go right over
## the top and round; let go and he rolls level on the new heading.
func _level(dt: float, inp: HeroInput) -> void:
	var flatness := sqrt(maxf(1.0 - forward.y * forward.y, 0.0))
	if flatness < 0.05:
		return
	var want := _level_up(forward)
	var err := up.signed_angle_to(want, forward)
	var hold := 0.0
	if up.y < 0.0:
		hold = smoothstep(0.15, 0.55, absf(inp.move.y))
	var rate := deg_to_rad(t.level_rate) * smoothstep(0.05, 0.42, flatness) * (1.0 - hold)
	var turn := clampf(err * 5.0, -rate, rate) * dt
	if absf(turn) > absf(err):
		turn = err
	up = up.rotated(forward, turn).normalized()


func _enter_fly(dir: Vector3, with_boost: bool) -> void:
	var old := velocity
	var old_up := up
	var from_flight := mode == Mode.LAUNCH
	set_mode(Mode.FLY)
	forward = dir.normalized()
	if from_flight:
		up = _perp(old_up, forward)
	else:
		up = _level_up(forward) if absf(forward.y) < 0.985 else _perp(-_dir_of(facing_yaw) * signf(forward.y), forward)
		yaw_rate = 0.0
		pitch_rate = 0.0
	speed = maxf(old.dot(forward), 0.0)
	slip = old - forward * speed
	boost_time = 0.0
	if with_boost:
		boosting = true
		boost_started.emit()
	velocity = forward * speed + slip


# ---------------------------------------------------------------- contacts, reported by the controller

func on_floor(impact: float) -> void:
	var flat := Vector3(velocity.x, 0.0, velocity.z)
	facing_yaw = _yaw_of(flat) if flat.length() > 2.0 else facing_yaw
	velocity = flat.limit_length(t.run_speed if impact > t.heavy_land_speed else maxf(t.run_speed, flat.length() * 0.8))
	speed = velocity.length()
	set_mode(Mode.GROUND)
	_holding = false
	charge = 0.0


func on_left_floor() -> void:
	set_mode(Mode.AIR)


## Glancing contact: the path bends along the surface and most of the speed survives.
func on_glance(normal: Vector3) -> void:
	var into := velocity.dot(normal)
	if into < 0.0:
		velocity -= normal * into
	var s := velocity.length()
	if mode == Mode.FLY or mode == Mode.LAUNCH:
		if s > 0.5:
			var old := forward
			forward = velocity / s
			var axis := old.cross(forward)
			if axis.length_squared() > 1.0e-8:
				up = up.rotated(axis.normalized(), old.angle_to(forward))
			up = _perp(up, forward)
		speed = s * (1.0 - t.glance_friction * clampf(-into / maxf(s, 1.0), 0.0, 1.0))
		slip = Vector3.ZERO
		velocity = forward * speed
	else:
		speed = s


## Direct hit: forward motion ends here, and control returns on the same tick.
func on_impact(normal: Vector3) -> void:
	var s := velocity.length()
	brake()
	braking = false
	velocity = normal * minf(t.impact_bounce, s * 0.12)
	speed = velocity.length()


# ---------------------------------------------------------------- helpers

func _launch_direction(inp: HeroInput) -> Vector3:
	var look := -inp.view.z
	if inp.move.length() > 0.45:
		var d := _camera_flat(inp.view, inp.move).normalized()
		d.y = clampf(inp.rise, -1.0, 1.0) * 0.8
		return d.normalized()
	if absf(inp.rise) > 0.5:
		return (look * 0.25 + UP * signf(inp.rise)).normalized()
	return _tidy(look)


func _cruise_direction(inp: HeroInput) -> Vector3:
	return _tidy(-inp.view.z)


## Follow the camera, but read a normal resting camera tilt as "straight ahead".
func _tidy(look: Vector3) -> Vector3:
	var pitch := asin(clampf(look.y, -1.0, 1.0)) + deg_to_rad(9.0)
	if absf(pitch) < deg_to_rad(14.0):
		pitch = 0.0
	var flat := Vector3(look.x, 0.0, look.z)
	if flat.length_squared() < 0.0004:
		return look
	return (flat.normalized() * cos(pitch) + UP * sin(pitch)).normalized()


static func _camera_flat(view: Basis, m: Vector2) -> Vector3:
	var f := -view.z
	if absf(f.y) > 0.95:
		f = view.y * -signf(f.y)
	f.y = 0.0
	f = f.normalized()
	var r := f.cross(UP)
	return r * m.x + f * m.y


static func _level_up(f: Vector3) -> Vector3:
	var u := UP - f * f.y
	return u.normalized() if u.length_squared() > 1.0e-6 else Vector3.BACK


static func _perp(v: Vector3, f: Vector3) -> Vector3:
	var u := v - f * v.dot(f)
	return u.normalized() if u.length_squared() > 1.0e-6 else _level_up(f)


static func _yaw_of(d: Vector3) -> float:
	return atan2(-d.x, -d.z)


static func _dir_of(yaw: float) -> Vector3:
	return Vector3(-sin(yaw), 0.0, -cos(yaw))


static func _rotate_yaw(from: float, to: float, max_step: float) -> float:
	return from + clampf(angle_difference(from, to), -max_step, max_step)
