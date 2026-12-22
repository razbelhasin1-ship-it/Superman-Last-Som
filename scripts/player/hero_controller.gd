class_name HeroController
extends CharacterBody3D
## Owns the hero's body in the world: feeds FlightModel, sweeps the result through solid geometry,
## and reports contacts. The node origin is his centre of mass (HIP metres above the soles).

signal landed(impact: float, point: Vector3, normal: Vector3)
signal launched(strong: bool)
signal leapt
signal braked(speed: float)
signal boomed
signal impacted(speed: float, point: Vector3, normal: Vector3)
signal glanced(speed: float, point: Vector3, normal: Vector3)
signal skimmed(speed: float)
signal splashed(speed: float)
signal mode_changed(from: int, to: int)

const HIP := 0.98
const HALF := 0.94            ## capsule half height
const RADIUS := 0.36
const WORLD_MASK := 1 | 2 | 16
const M := FlightModel.Mode

@export var tuning: FlightTuning

var model: FlightModel
var input := HeroInput.new()
var enabled := false                ## accepts input and simulates
var body_axis := Vector3.UP         ## collision capsule direction (feet to head)
var tilt := 0.0                     ## 0 upright .. 1 horizontal, blended from speed
var floor_normal := Vector3.UP
var floor_point := Vector3.ZERO
var clearance := 1000.0             ## metres of air under his soles
var aim_yaw_lock := false           ## a power is being aimed: body turns towards the camera
var load_shape: CollisionShape3D    ## extra solid carried overhead, or null
var load_mass := 0.0
var water_ok: Callable              ## func(pos) -> bool: is there open water here?

var prev_xf := Transform3D.IDENTITY ## last tick, for render interpolation
var curr_xf := Transform3D.IDENTITY
var draw_pos := Vector3.ZERO        ## interpolated position for this rendered frame

var _capsule := CapsuleShape3D.new()
var _shape: CollisionShape3D
var _coyote := 0
var _impact_cool := 0.0
var _skim := false
var _ray := PhysicsRayQueryParameters3D.new()


func _ready() -> void:
	if tuning == null:
		tuning = load("res://data/tuning/flight.tres") if ResourceLoader.exists("res://data/tuning/flight.tres") else FlightTuning.new()
	model = FlightModel.new(tuning)
	model.launched.connect(func(strong: bool) -> void: launched.emit(strong))
	model.leapt.connect(func() -> void: leapt.emit())
	model.brake_started.connect(func(s: float) -> void: braked.emit(s))
	model.sound_barrier.connect(func() -> void: boomed.emit())
	model.mode_changed.connect(func(a: int, b: int) -> void: mode_changed.emit(a, b))
	_capsule.radius = RADIUS
	_capsule.height = HALF * 2.0
	_shape = CollisionShape3D.new()
	_shape.shape = _capsule
	add_child(_shape)
	collision_layer = 4
	collision_mask = WORLD_MASK
	motion_mode = CharacterBody3D.MOTION_MODE_FLOATING
	safe_margin = 0.02
	floor_max_angle = deg_to_rad(58.0)
	_ray.collision_mask = WORLD_MASK
	_ray.exclude = [get_rid()]
	Game.hero = self
	reset_interpolation_state()


func reset_interpolation_state() -> void:
	prev_xf = global_transform
	curr_xf = global_transform
	draw_pos = global_position


## Place him anywhere, instantly, in any state. Nothing in between is simulated or drawn.
func place(pos: Vector3, mode: FlightModel.Mode, dir := Vector3.FORWARD, at_speed := 0.0) -> void:
	global_position = pos
	if mode == M.FLY:
		model.start_cruise(dir, at_speed)
	else:
		model.set_mode(mode)
		model.velocity = Vector3.ZERO
		model.speed = 0.0
		model.facing_yaw = FlightModel._yaw_of(dir)
		model.forward = FlightModel._dir_of(model.facing_yaw)
		model.up = Vector3.UP
	_update_axis(1.0)
	reset_interpolation_state()


func _process(_delta: float) -> void:
	var f := Engine.get_physics_interpolation_fraction()
	draw_pos = prev_xf.origin.lerp(curr_xf.origin, f)


func _physics_process(dt: float) -> void:
	if not enabled:
		return
	prev_xf = curr_xf
	_impact_cool = maxf(_impact_cool - dt, 0.0)
	_probe_ground()
	model.clearance = clearance
	var was := model.mode
	if model.mode == M.HOVER:
		_face_in_hover(dt)
	model.step(dt, input)
	if model.mode == M.GROUND or (was == M.GROUND and model.mode == M.GROUND):
		_move_on_ground(dt)
	else:
		_move_in_air(dt)
	_water(dt)
	_update_axis(dt)
	input.clear_edges()
	curr_xf = global_transform


# ---------------------------------------------------------------- movement

func _move_on_ground(dt: float) -> void:
	motion_mode = CharacterBody3D.MOTION_MODE_GROUNDED
	floor_snap_length = 0.45 if model.velocity.y <= 0.0 else 0.0
	velocity = model.velocity + Vector3.DOWN * 3.0
	move_and_slide()
	if is_on_floor():
		_coyote = 0
		floor_normal = get_floor_normal()
	else:
		_coyote += 1
		if _coyote > 4:
			_coyote = 0
			model.on_left_floor()
			model.velocity.y = 0.0
	var flat := Vector3(velocity.x, 0.0, velocity.z)
	var wanted := Vector3(model.velocity.x, 0.0, model.velocity.z)
	if is_on_wall() and wanted.length() > 0.1:
		var n := get_wall_normal()
		var into := -wanted.normalized().dot(n)
		if wanted.length() > 28.0 and into > 0.75 and _impact_cool <= 0.0:
			_impact_cool = 0.6
			impacted.emit(wanted.length(), get_last_slide_collision().get_position(), n)
			model.velocity = Vector3.ZERO
		else:
			model.velocity.x = flat.x
			model.velocity.z = flat.z
	motion_mode = CharacterBody3D.MOTION_MODE_FLOATING


## Swept motion with up to four slides. The whole remaining path is swept every time, so nothing is
## ever skipped however fast he goes.
func _move_in_air(dt: float) -> void:
	var motion := model.travel
	if model.mode == M.FLY and global_position.y > tuning.ceiling:
		model.forward = (model.forward - Vector3.UP * maxf(model.forward.y, 0.0) * dt * 3.0).normalized()
	for i in 4:
		if motion.length_squared() < 1.0e-10:
			break
		var hit := move_and_collide(motion, false, safe_margin, true)
		if hit == null:
			break
		var n := hit.get_normal()
		var speed_now := model.velocity.length()
		var into := -model.velocity.dot(n) / maxf(speed_now, 0.001)
		if into <= 0.001:
			motion = hit.get_remainder().slide(n)
			continue
		if _wants_floor(n, into, speed_now):
			_touch_down(hit, speed_now * into)
			return
		if into > tuning.glance_limit and speed_now > tuning.impact_min_speed:
			impacted.emit(speed_now, hit.get_position(), n)
			model.on_impact(n)
			_impact_cool = 0.35
			return
		if speed_now > 14.0 and _impact_cool <= 0.0:
			glanced.emit(speed_now * into, hit.get_position(), n)
			_impact_cool = 0.12
		model.on_glance(n)
		motion = hit.get_remainder().slide(n)
		if model.mode == M.HOVER or model.mode == M.AIR:
			motion *= 0.98


func _wants_floor(n: Vector3, into: float, speed_now: float) -> bool:
	if n.y < 0.62 or model.velocity.y > 0.5:
		return false
	match model.mode:
		M.AIR:
			return true
		M.HOVER:
			return model.landing or input.rise < -0.05 or model.braking or model.velocity.y < -0.8
		M.FLY, M.LAUNCH:
			# A shallow pass skims along the street; anything steeper is a landing.
			return into > 0.42 or speed_now < 12.0
	return false


func _touch_down(hit: KinematicCollision3D, impact: float) -> void:
	floor_normal = hit.get_normal()
	floor_point = hit.get_position()
	# Stand him up on the contact point: the capsule may have been lying flat.
	global_position = Vector3(global_position.x, hit.get_position().y + HALF + 0.03, global_position.z)
	body_axis = Vector3.UP
	tilt = 0.0
	_orient_shape()
	model.on_floor(impact)
	_coyote = 0
	landed.emit(impact, hit.get_position(), floor_normal)


func _face_in_hover(dt: float) -> void:
	var cam_yaw := FlightModel._yaw_of(-input.view.z)
	if aim_yaw_lock:
		model.face(cam_yaw, 420.0, dt)
	elif input.move.length() > 0.25:
		model.face(cam_yaw, 210.0, dt)


# ---------------------------------------------------------------- world probes

func _probe_ground() -> void:
	var space := get_world_3d().direct_space_state
	var from := global_position
	_ray.from = from
	_ray.to = from + Vector3.DOWN * 220.0
	var r := space.intersect_ray(_ray)
	if r:
		var under: Vector3 = r["position"]
		clearance = maxf(from.y - under.y - HIP, 0.0)
		floor_point = under
		if model.mode != M.GROUND:
			floor_normal = r["normal"]
	else:
		clearance = maxf(from.y - tuning.sea_level - HIP, 0.0) if from.y < 215.0 else 1000.0


func _water(_dt: float) -> void:
	var low := HALF * absf(body_axis.y) + RADIUS * 0.6
	var floor_y := tuning.sea_level + tuning.skim_height + (low if model.mode != M.FLY else 0.35)
	if global_position.y >= floor_y:
		_skim = global_position.y < floor_y + 0.8 and model.speed > 20.0
		return
	if water_ok.is_valid() and not bool(water_ok.call(global_position)):
		return
	var down := -model.velocity.y
	global_position.y = floor_y
	if model.mode == M.FLY or model.mode == M.LAUNCH:
		if down > 25.0:
			splashed.emit(down)
			model.speed *= clampf(1.0 - down / 900.0, 0.55, 1.0)
		var f := model.forward
		if f.y < 0.0:
			f.y = 0.0
			model.forward = f.normalized() if f.length_squared() > 0.01 else FlightModel._dir_of(model.facing_yaw)
			model.up = Vector3.UP
			model.velocity = model.forward * model.speed
		if not _skim:
			skimmed.emit(model.speed)
		_skim = true
	else:
		if down > 6.0:
			splashed.emit(down)
		if model.mode != M.HOVER:
			model.set_mode(M.HOVER)
		model.landing = false
		model.velocity.y = maxf(model.velocity.y, 0.0)


func skimming() -> bool:
	return _skim


# ---------------------------------------------------------------- body orientation

func _update_axis(dt: float) -> void:
	var want := 0.0
	var dir := Vector3.UP
	match model.mode:
		M.FLY:
			want = smoothstep(4.0, 26.0, model.speed)
			dir = model.forward
		M.LAUNCH:
			want = 1.0
			dir = model.forward
	tilt += (want - tilt) * (1.0 - exp(-dt * 7.0))
	var upright := Vector3.UP
	if model.mode == M.FLY or model.mode == M.LAUNCH:
		upright = model.up
	var axis := upright.slerp(dir, tilt) if upright.dot(dir) > -0.999 else dir
	body_axis = axis.normalized()
	_orient_shape()


func _orient_shape() -> void:
	var q := Quaternion.IDENTITY
	if body_axis.dot(Vector3.UP) < 0.9999:
		q = Quaternion(Vector3.UP, body_axis) if body_axis.y > -0.9999 else Quaternion(Vector3.RIGHT, PI)
	_shape.basis = Basis(q)


func soles() -> Vector3:
	return global_position - Vector3.UP * HIP


func is_flying() -> bool:
	return model.mode == M.FLY or model.mode == M.LAUNCH


func can_land() -> bool:
	return model.mode in [M.HOVER, M.FLY] and clearance < tuning.land_max_height and clearance > 0.4 \
			and floor_normal.y > 0.62 and floor_point.y > tuning.sea_level + 0.1 and model.speed < 60.0
