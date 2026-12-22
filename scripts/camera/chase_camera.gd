class_name ChaseCamera
extends Node3D
## Third-person camera. On foot and in hover the right thumb owns yaw and pitch. In flight the camera
## follows the unbanked flight frame with a little inertia, and the right thumb adds a free-look
## offset that never touches the flight path. Every frame the whole boom is swept for obstructions.

@export var tuning: CameraTuning

var hero: HeroController
var cam: Camera3D
var aiming := false            ## a power is being aimed: over-the-shoulder framing
var zoom_fov := 0.0            ## > 0 while Far sight is active
var extra_dist := 0.0          ## carried vehicles need more room
var driven := false            ## the opening scene or wardrobe is driving the camera
var look_idle := 0.0           ## seconds since the thumb last turned the view
var roll_visual := 0.0         ## hero bank, set by the animator

var yaw := 0.0                 ## hover: world yaw. flight: offset from the path
var pitch := 0.0
var dist := 5.0
var fov := 50.0

var _base := Quaternion.IDENTITY
var _fly := false
var _lag := Vector3.ZERO
var _shoulder := 0.0
var _boom := 5.0               ## obstruction-limited length
var _roll := 0.0
var _recentering := false
var _height := 0.6
var _shake := 0.0
var _shake_t := 0.0
var _sphere := SphereShape3D.new()
var _q := PhysicsShapeQueryParameters3D.new()


func _ready() -> void:
	if tuning == null:
		tuning = load("res://data/tuning/camera.tres") if ResourceLoader.exists("res://data/tuning/camera.tres") else CameraTuning.new()
	process_priority = 10
	cam = Camera3D.new()
	cam.near = 0.08
	cam.far = 24000.0
	cam.keep_aspect = Camera3D.KEEP_HEIGHT
	add_child(cam)
	cam.current = true
	_sphere.radius = tuning.probe_radius
	_q.shape = _sphere
	_q.collision_mask = 1 | 16
	Game.camera_rig = self


func attach(h: HeroController) -> void:
	hero = h
	_q.exclude = [h.get_rid()]
	snap()


## Right-thumb drag, in canvas units.
func look(delta: Vector2, sensitivity: float) -> void:
	var k := tuning.look_speed * sensitivity * clampf(fov / tuning.fov_hover, 0.12, 1.3)
	var inv := -1.0 if Settings.flag("invert_look") else 1.0
	yaw -= delta.x * k
	pitch = clampf(pitch - delta.y * k * inv, deg_to_rad(tuning.pitch_min), deg_to_rad(tuning.pitch_max))
	look_idle = 0.0
	_recentering = false


func recenter() -> void:
	_recentering = true


func kick(amount: float) -> void:
	if not Settings.flag("reduced_motion"):
		_shake = maxf(_shake, amount)
		_shake_t = 0.0


## Jump straight to the settled view for the hero's current state. No easing in from elsewhere.
func snap() -> void:
	_fly = hero.is_flying()
	yaw = 0.0
	pitch = 0.0
	if _fly:
		_base = _path_frame()
	else:
		_base = Quaternion.IDENTITY
		yaw = hero.model.facing_yaw
		pitch = deg_to_rad(tuning.rest_pitch)
	_lag = Vector3.ZERO
	_roll = 0.0
	_shoulder = 0.0
	dist = _want_dist()
	fov = _want_fov()
	_boom = dist
	_height = tuning.height_fly if _fly else tuning.height_hover
	_recentering = false
	look_idle = 10.0
	_apply(0.0)


func _path_frame() -> Quaternion:
	var f := hero.model.forward
	var u := hero.model.up
	var b := Basis.looking_at(f, u)
	return (b * Basis(Vector3.RIGHT, deg_to_rad(tuning.fly_pitch))).get_rotation_quaternion()


func _want_dist() -> float:
	var s := hero.model.speed
	var d := tuning.dist_hover
	if _fly:
		d = lerpf(tuning.dist_hover + 0.6, tuning.dist_cruise, smoothstep(5.0, 30.0, s))
		d = lerpf(d, tuning.dist_sonic, smoothstep(45.0, 343.0, s))
		d = lerpf(d, tuning.dist_top, smoothstep(343.0, 900.0, s))
		if aiming:
			d = lerpf(tuning.aim_dist_fly, d, 0.35)
	elif aiming:
		d = tuning.aim_dist_hover
	elif hero.model.mode == FlightModel.Mode.GROUND:
		d = lerpf(tuning.dist_ground, tuning.dist_cruise + 1.0, smoothstep(12.0, 110.0, s))
	return d + extra_dist


func _want_fov() -> float:
	if zoom_fov > 0.0:
		return zoom_fov
	if Settings.flag("reduced_motion"):
		return tuning.fov_cruise if _fly else tuning.fov_hover
	var s := hero.model.speed
	var f := lerpf(tuning.fov_hover, tuning.fov_cruise, smoothstep(6.0, 40.0, s))
	f = lerpf(f, tuning.fov_sonic, smoothstep(45.0, 343.0, s))
	return lerpf(f, tuning.fov_top, smoothstep(343.0, 900.0, s))


func _process(dt: float) -> void:
	if hero == null or driven:
		return
	look_idle += dt
	var flying := hero.is_flying()
	if flying != _fly:
		_switch(flying)
	if _fly:
		var rate := lerpf(tuning.follow_slow, tuning.follow_fast, clampf(hero.model.speed / 343.0, 0.0, 1.0))
		_base = _base.slerp(_path_frame(), 1.0 - exp(-rate * dt)).normalized()
		var steer := hero.input.move.length() > 0.2
		var auto := Settings.flag("auto_recenter") and not aiming and steer and look_idle > tuning.auto_recenter_delay
		if _recentering or auto:
			var k := 1.0 - exp(-dt / (tuning.recenter_tau if _recentering else 0.9))
			yaw = lerp_angle(yaw, 0.0, k)
			pitch = lerpf(pitch, 0.0, k)
			if absf(yaw) < 0.004 and absf(pitch) < 0.004:
				_recentering = false
	elif _recentering:
		var k := 1.0 - exp(-dt / tuning.recenter_tau)
		yaw = lerp_angle(yaw, hero.model.facing_yaw, k)
		pitch = lerpf(pitch, deg_to_rad(tuning.rest_pitch), k)
		if absf(angle_difference(yaw, hero.model.facing_yaw)) < 0.004:
			_recentering = false
	_apply(dt)


## Change frame of reference without moving the picture.
func _switch(flying: bool) -> void:
	var now := _base * Quaternion(Vector3.UP, yaw) * Quaternion(Vector3.RIGHT, pitch)
	var b := Basis(now)
	var f := -b.z
	if flying:
		# Keep what the player sees, express it as base + zero offset, and let the base ease over.
		_base = now
		yaw = 0.0
		pitch = 0.0
	else:
		_base = Quaternion.IDENTITY
		var flat := Vector3(f.x, 0, f.z)
		if flat.length() < 0.08:
			flat = -b.y * signf(-f.y) if absf(f.y) > 0.5 else FlightModel._dir_of(hero.model.facing_yaw)
		yaw = atan2(-flat.x, -flat.z)
		pitch = clampf(asin(clampf(f.y, -1.0, 1.0)), deg_to_rad(tuning.pitch_min), deg_to_rad(tuning.pitch_max))
		_roll += b.y.signed_angle_to(Basis(Quaternion(Vector3.UP, yaw) * Quaternion(Vector3.RIGHT, pitch)).y, f) * -1.0
	_fly = flying


func _apply(dt: float) -> void:
	var instant := dt <= 0.0
	var calm := Settings.flag("reduced_motion")
	# Orientation
	var want_roll := 0.0
	if _fly and not calm:
		want_roll = roll_visual * tuning.bank_share
	_roll = lerp_angle(_roll, want_roll, 1.0 if instant else 1.0 - exp(-dt / 0.28))
	var q := _base * Quaternion(Vector3.UP, yaw) * Quaternion(Vector3.RIGHT, pitch)
	var basis_now := Basis(q) * Basis(Vector3.BACK, _roll)

	# Distance, field of view, shoulder
	var kd := 1.0 if instant else 1.0 - exp(-dt / (tuning.aim_tau if aiming else tuning.dist_tau))
	dist = lerpf(dist, _want_dist(), kd)
	var tau := 0.12 if zoom_fov > 0.0 or fov < 40.0 else tuning.fov_tau
	fov = lerpf(fov, _want_fov(), 1.0 if instant else 1.0 - exp(-dt / tau))
	cam.fov = clampf(fov, 2.0, 100.0)
	var side := -1.0 if Settings.flag("left_handed") else 1.0
	var want_shoulder := 0.0
	if aiming:
		want_shoulder = (tuning.aim_shoulder_fly if _fly else tuning.aim_shoulder) * side
	_shoulder = lerpf(_shoulder, want_shoulder, 1.0 if instant else 1.0 - exp(-dt / tuning.aim_tau))
	_height = lerpf(_height, tuning.height_fly if _fly else tuning.height_hover, 1.0 if instant else 1.0 - exp(-dt / 0.4))

	# Acceleration lag: he surges away on launch and swings close on a hard brake. View only.
	var want_lag := Vector3.ZERO
	if not calm:
		want_lag = (-hero.model.accel * tuning.lag_gain).limit_length(tuning.lag_max)
	var lag_tau := tuning.lag_in if want_lag.length_squared() > _lag.length_squared() else tuning.lag_out
	_lag = _lag.lerp(want_lag, 1.0 if instant else 1.0 - exp(-dt / lag_tau))

	var frame_up := basis_now.y if _fly else Vector3.UP
	var pivot := hero.draw_pos + frame_up * _height
	var offset := basis_now.z * dist + basis_now.x * _shoulder + _lag
	var head := hero.draw_pos + frame_up * 0.45
	var want := pivot + offset
	# Sweep head -> camera. A clipped boom shortens at once enough to stay outside geometry and
	# otherwise eases; it lengthens again slowly.
	var boom := want - head
	var full := boom.length()
	var free := full
	if full > 0.01:
		free = full * _clear_fraction(head, boom)
		var ahead := hero.model.velocity * 0.12
		if ahead.length() > 0.3:
			var soon := full * _clear_fraction(head + ahead, boom)
			free = minf(free, maxf(soon, free * 0.55))
	if instant:
		_boom = free
	elif free < _boom:
		_boom = maxf(lerpf(_boom, free, 1.0 - exp(-tuning.pull_in * dt)), tuning.min_dist)
		_boom = minf(_boom, full * _clear_fraction(head, boom)) if free < full else _boom
	else:
		_boom = lerpf(_boom, free, 1.0 - exp(-tuning.ease_out * dt))
	_boom = maxf(_boom, tuning.min_dist)
	var pos := head + boom.normalized() * minf(_boom, full)

	if _shake > 0.001:
		_shake_t += dt
		_shake *= exp(-dt * 5.5)
		pos += basis_now.x * sin(_shake_t * 47.0) * _shake * 0.10 + basis_now.y * sin(_shake_t * 61.0 + 1.3) * _shake * 0.12
	if pos.y < Game.SEA + 0.35:
		pos.y = Game.SEA + 0.35
	global_transform = Transform3D(basis_now, pos)
	hero.input.view = basis_now


func _clear_fraction(from: Vector3, motion: Vector3) -> float:
	_q.transform = Transform3D(Basis.IDENTITY, from)
	_q.motion = motion
	var r := get_world_3d().direct_space_state.cast_motion(_q)
	return r[0] if r.size() > 0 else 1.0


## World ray through the aim reticle.
func aim_ray(reticle: Vector2) -> PackedVector3Array:
	return PackedVector3Array([cam.project_ray_origin(reticle), cam.project_ray_normal(reticle)])
