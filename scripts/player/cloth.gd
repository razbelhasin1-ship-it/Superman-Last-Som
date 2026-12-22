class_name Cloth
extends MeshInstance3D
## A cape, coat tail, ribbon or scarf: a small Verlet net pinned to the body, drawn as a smooth surface.
## The net is COLS x ROWS points; the shader fits a Catmull-Rom sheet through them, so 63 points look
## like cloth. Simulated in world space in fixed substeps, so it feels the same at 30 and 60 FPS.

const COLS := 7
const ROWS := 9
const STEP := 1.0 / 120.0

## What the cloth rests on: [bone, point, bone, point, radius, radius], points in model space (A-pose).
const BODY := [
	["spine_03", [-0.075, 1.455, -0.010], "pelvis", [-0.070, 1.02, -0.020], 0.112, 0.112],
	["spine_03", [0.075, 1.455, -0.010], "pelvis", [0.070, 1.02, -0.020], 0.112, 0.112],
	["clavicle_l", [-0.045, 1.525, -0.012], "upperarm_l", [-0.215, 1.492, -0.018], 0.075, 0.082],
	["clavicle_r", [0.045, 1.525, -0.012], "upperarm_r", [0.215, 1.492, -0.018], 0.075, 0.082],
	["upperarm_l", [-0.232, 1.480, -0.019], "lowerarm_l", [-0.408, 1.310, -0.018], 0.078, 0.056],
	["upperarm_r", [0.232, 1.480, -0.019], "lowerarm_r", [0.408, 1.310, -0.018], 0.078, 0.056],
	["pelvis", [-0.075, 0.99, -0.005], "calf_l", [-0.158, 0.576, -0.020], 0.112, 0.072],
	["pelvis", [0.075, 0.99, -0.005], "calf_r", [0.158, 0.576, -0.020], 0.112, 0.072],
	["calf_l", [-0.158, 0.560, -0.015], "foot_l", [-0.214, 0.09, 0.010], 0.075, 0.060],
	["calf_r", [0.158, 0.560, -0.015], "foot_r", [0.214, 0.09, 0.010], 0.075, 0.060],
	["neck_01", [0.0, 1.56, -0.015], "head", [0.0, 1.79, -0.035], 0.066, 0.108],
]

static var tuning: ClothTuning

var rig: HeroRig
var info: Dictionary
var wind := Vector3.ZERO           ## ambient air movement, world space
var still := false                 ## reduced motion or paused preview
var ground_y := -1e9

var _pin: PackedVector3Array = []  ## model-space attachment points, one per column
var _pin_bone: PackedInt32Array = []
var _p: PackedVector3Array = []
var _q: PackedVector3Array = []
var _rest_x: PackedFloat32Array = []
var _rest_y: PackedFloat32Array = []
var _rest_d: PackedFloat32Array = []
var _inv: PackedFloat32Array = []
var _acc := 0.0
var _mat: ShaderMaterial
var _out: PackedVector3Array = []
var _prev_pins: PackedVector3Array = []
var _time := 0.0
var _rush := 0.0
var _mass := 1.0
var _caps: Array = []              ## body capsules: [bone a, bone b, radius a, radius b]
var _ca: PackedVector3Array = []
var _cb: PackedVector3Array = []
var _cr: PackedFloat32Array = []
var _cs: PackedFloat32Array = []
var _accel := Vector3.ZERO
var _wake := Vector3.ZERO
var _back := Transform3D.IDENTITY
var _back_inv := Transform3D.IDENTITY
var behind := true
var gust := 0.0                    ## extra turbulence from events (booms, breath)


func setup(r: HeroRig, d: Dictionary, base: String, index: int) -> void:
	rig = r
	info = d
	if tuning == null:
		tuning = load("res://data/tuning/cloth.tres")
	top_level = true
	name = "Cloth%d" % index
	_mass = d.get("weight", 1.0)
	behind = d.get("behind", true)
	var at: Array = d.attach
	var b := rig.skel.find_bone(d.get("bone", "spine_03"))
	var side_bones: Array = d.get("bones", [])
	for c in COLS:
		var f := float(c) / (COLS - 1) * (at.size() - 1)
		var i := mini(int(f), at.size() - 2)
		var a := Vector3(at[i][0], at[i][1], at[i][2])
		var e := Vector3(at[i + 1][0], at[i + 1][1], at[i + 1][2])
		var bi := b
		if not side_bones.is_empty():
			bi = rig.skel.find_bone(side_bones[roundi(float(c) / (COLS - 1) * (side_bones.size() - 1))])
		_pin_bone.append(bi)
		_pin.append(a.lerp(e, f - i) - rig.rest[bi])
	var width: float = d.width
	var length: float = d.length
	var notch: float = d.get("notch", 0.0)
	var npow: float = d.get("notch_pow", 2.0)
	var taper: float = d.get("taper", 0.0)
	var top_w := 0.0
	for c in COLS - 1:
		top_w += (_pin[c] + rig.rest[_pin_bone[c]]).distance_to(_pin[c + 1] + rig.rest[_pin_bone[c + 1]])
	_p.resize(COLS * ROWS)
	_q.resize(COLS * ROWS)
	_inv.resize(COLS * ROWS)
	_rest_x.resize(COLS * ROWS)
	_rest_y.resize(COLS * ROWS)
	_rest_d.resize(COLS * ROWS)
	_out.resize(COLS * ROWS)
	for y in ROWS:
		var v := float(y) / (ROWS - 1)
		var w := lerpf(maxf(top_w, 0.02), width * (1.0 - taper * v), smoothstep(0.0, 0.42, v))
		for c in COLS:
			var u := absf(float(c) / (COLS - 1) * 2.0 - 1.0)
			var i := y * COLS + c
			_rest_x[i] = w / (COLS - 1)
			_rest_y[i] = length * (1.0 - notch * (1.0 - pow(u, npow))) / (ROWS - 1)
			_rest_d[i] = Vector2(_rest_x[i], _rest_y[i]).length()
			_inv[i] = 0.0 if y == 0 else 1.0
	_caps.clear()
	for c: Array in d.get("capsules", BODY):
		var ba := rig.skel.find_bone(c[0])
		var bb := rig.skel.find_bone(c[2])
		_caps.append([ba, _v(c[1]) - rig.rest[ba], bb, _v(c[3]) - rig.rest[bb], float(c[4]), float(c[5])])
	mesh = _grid(25, 33)
	_mat = ShaderMaterial.new()
	_mat.shader = load("res://shaders/hero/cloth.gdshader")
	var sfx := "" if index == 0 else str(index)
	_mat.set_shader_parameter("outer_tex", load(base + "_cape%s.png" % sfx))
	_mat.set_shader_parameter("lining_tex", load(base + "_lining%s.png" % sfx))
	_mat.set_shader_parameter("flutter_scale", d.get("flutter", 1.0))
	_mat.set_shader_parameter("rough", d.get("rough", 0.72))
	_mat.set_shader_parameter("sheen", d.get("sheen", 0.16))
	_mat.set_shader_parameter("alpha_cut", d.get("cut", false))
	if d.has("lining_glow"):
		_mat.set_shader_parameter("lining_glow", d.lining_glow)
	material_override = _mat
	custom_aabb = AABB(Vector3(-3, -3, -3), Vector3(6, 6, 6))


static func _grid(nx: int, ny: int) -> ArrayMesh:
	var v := PackedVector3Array()
	var uv := PackedVector2Array()
	var n := PackedVector3Array()
	var idx := PackedInt32Array()
	for y in ny:
		for x in nx:
			v.append(Vector3(float(x) / (nx - 1), float(y) / (ny - 1), 0))
			uv.append(Vector2(float(x) / (nx - 1), float(y) / (ny - 1)))
			n.append(Vector3(0, 0, 1))
	for y in ny - 1:
		for x in nx - 1:
			var i := y * nx + x
			idx.append_array([i, i + 1, i + nx, i + 1, i + nx + 1, i + nx])
	var a := []
	a.resize(Mesh.ARRAY_MAX)
	a[Mesh.ARRAY_VERTEX] = v
	a[Mesh.ARRAY_NORMAL] = n
	a[Mesh.ARRAY_TEX_UV] = uv
	a[Mesh.ARRAY_INDEX] = idx
	var m := ArrayMesh.new()
	m.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, a)
	return m


## Drape from the current pose with no motion: used on spawn, teleports and suit changes.
func reset(velocity := Vector3.ZERO) -> void:
	_wake = (velocity * tuning.wake).limit_length(tuning.wake_max)
	_accel = Vector3.ZERO
	_pins(_prev_pins)
	var back := rig.global_basis.z
	var flow := (Vector3.DOWN * 9.8 - velocity * tuning.air * (0.4 + velocity.length() * 0.02)).normalized()
	if velocity.length() < 2.0:
		flow = (Vector3.DOWN + back * 0.18).normalized()
	for y in ROWS:
		for c in COLS:
			var i := y * COLS + c
			if y == 0:
				_p[i] = _prev_pins[c]
			else:
				var side := rig.global_basis.x * (float(c) / (COLS - 1) - 0.5) * (_rest_x[i] - _rest_x[i - COLS]) * COLS
				var over := (back * 0.9 + rig.global_basis.x * (float(c) / (COLS - 1) - 0.5) * 0.9) if y < 3 else back * 0.1
				_p[i] = _p[i - COLS] + (flow * 0.75 + over).normalized() * _rest_y[i] + side
			_q[i] = _p[i]
	_acc = 0.0
	for k in 24:
		_solve(STEP, velocity, true)
	for i in _p.size():
		_q[i] = _p[i]
	_push()


func _pins(out: PackedVector3Array) -> void:
	out.resize(COLS)
	var g := rig.skel.global_transform
	for c in COLS:
		out[c] = g * (rig.skel.get_bone_global_pose(_pin_bone[c]) * _pin[c])


func _capsules() -> void:
	var g := rig.skel.global_transform
	var n := _caps.size()
	_ca.resize(n)
	_cb.resize(n)
	_cr.resize(n)
	_cs.resize(n)
	for i in n:
		var c: Array = _caps[i]
		_ca[i] = g * (rig.skel.get_bone_global_pose(c[0]) * (c[1] as Vector3))
		_cb[i] = g * (rig.skel.get_bone_global_pose(c[2]) * (c[3] as Vector3))
		_cr[i] = c[4]
		_cs[i] = c[5]


static func _v(a: Array) -> Vector3:
	return Vector3(a[0], a[1], a[2])


## velocity: the hero's world velocity. Called once per rendered frame after posing.
func simulate(delta: float, velocity: Vector3, accel := Vector3.ZERO) -> void:
	_accel = accel
	# he drags a parcel of air along; when he stops it catches up and throws the cape forward past him
	_wake = _wake.lerp((velocity * tuning.wake).limit_length(tuning.wake_max), 1.0 - exp(-minf(delta, 0.1) * tuning.wake_rate))
	if _prev_pins.is_empty():
		reset(velocity)
	var target := PackedVector3Array()
	_pins(target)
	_back = rig.skel.global_transform * rig.skel.get_bone_global_pose(rig.bone["spine_03"]) * Transform3D(Basis.IDENTITY, Vector3(0, 1.545, 0) - rig.rest[rig.bone["spine_03"]])
	_back_inv = _back.affine_inverse()
	if target[3].distance_to(_prev_pins[3]) > maxf(4.0, velocity.length() * delta * 3.0):
		reset(velocity)
		return
	_capsules()
	# Work in a frame that rides along with the body, so 1000 m/s costs no precision or stretch.
	var ride := target[3] - _prev_pins[3]
	_acc += minf(delta, 0.05)
	var n := int(_acc / STEP)
	_acc -= n * STEP
	if n > 0:
		for i in _p.size():
			_p[i] += ride
			_q[i] += ride
		for k in n:
			var t := float(k + 1) / n
			for c in COLS:
				_p[c] = (_prev_pins[c] + ride).lerp(target[c], t)
				_q[c] = _p[c]
			_solve(STEP, velocity, false)
		_prev_pins = target
	else:
		for i in _p.size():
			_p[i] += ride
			_q[i] += ride
		for c in COLS:
			_p[c] = target[c]
		_prev_pins = target
	_time += delta
	_rush = lerpf(_rush, smoothstep(8.0, 120.0, (wind - velocity).length()), 1.0 - exp(-delta * 4.0))
	gust = move_toward(gust, 0.0, delta * 1.5)
	_push()


func _solve(dt: float, velocity: Vector3, settle: bool) -> void:
	var t := tuning
	var air := wind + _wake - velocity
	var spd := air.length()
	# Drag saturates: at extreme speed the cloth streams, it does not explode.
	var push := t.air / (1.0 + spd * t.air_limit) / _mass
	var damp := pow(t.damping, dt * 60.0) if not settle else 0.90
	var dt2 := dt * dt
	var dir := air / spd if spd > 0.01 else Vector3.ZERO
	var turb := 0.0 if settle or still else (t.flutter * (0.25 + minf(spd, 160.0) * 0.06) + gust * 30.0) / _mass
	var side := dir.cross(Vector3.UP)
	side = side.normalized() if side.length() > 0.05 else rig.global_basis.x
	var lift := side.cross(dir)
	# what the body's own acceleration does to loose cloth: thrown forward when he brakes
	var base := Vector3(0, -t.gravity, 0) - (_accel * t.inertia).limit_length(t.inertia_max)
	var ph := _time * t.flutter_speed * (1.0 + minf(spd, 200.0) * 0.012)
	var inv_dt := 1.0 / dt
	for y in range(1, ROWS):
		var v := float(y) / (ROWS - 1)
		var s1 := sin(ph * 2.3 - v * 5.0)
		var c1 := cos(ph * 2.3 - v * 5.0)
		var s2 := sin(ph * 3.7 - v * 8.0 + 1.7)
		for c in COLS:
			var i := y * COLS + c
			var p := _p[i]
			var q := _q[i]
			var mv := p - q
			# air pushes on the face of the cloth, relative to how the cloth itself is moving
			var rel := air - mv * inv_dt
			var nn := (_p[mini(c + 1, COLS - 1) + y * COLS] - _p[maxi(c - 1, 0) + y * COLS]).cross(p - _p[i - COLS])
			var nl := nn.length_squared()
			var face := 0.35
			if nl > 1e-10:
				face = 0.30 + 0.70 * absf(nn.dot(dir)) / sqrt(nl)
			var a := base + rel * (push * face)
			if turb > 0.0:
				var k := c * 0.55
				a += (lift * (s1 * cos(k) + c1 * sin(k) + s2 * 0.6) + side * (s2 * 0.4)) * (turb * v)
			_q[i] = p
			_p[i] = p + mv * damp + a * dt2
	# moving air fills the cape: neighbours are pushed apart as speed builds
	var fill := lerpf(t.min_width, t.max_fill, smoothstep(6.0, 60.0, spd)) if not settle else t.min_width
	for it in t.iterations:
		for y in range(1, ROWS):
			var w0 := _rest_x[y * COLS]
			var wmin := w0 * fill
			for c in COLS:
				var i := y * COLS + c
				# down the cloth: inextensible
				var u := i - COLS
				var pi := _p[i]
				var pu := _p[u]
				var d := pi - pu
				var l := d.length()
				if l > 1e-6:
					d *= (l - _rest_y[i]) / l
					if y == 1:
						pi -= d
					else:
						pi -= d * 0.55
						_p[u] = pu + d * 0.45
				# across: cannot stretch, folds freely
				if c > 0:
					var pl := _p[i - 1]
					d = pi - pl
					l = d.length()
					if l > w0:
						d *= 0.5 * (l - w0) / l
						pi -= d
						_p[i - 1] = pl + d
					elif l < wmin and l > 1e-6:
						d *= 0.22 * (l - wmin) / l
						pi -= d
						_p[i - 1] = pl + d
				# bending: keeps sharp kinks out
				if y > 1:
					var w := i - 2 * COLS
					d = pi - _p[w]
					l = d.length()
					var m := (_rest_y[i] + _rest_y[u]) * 0.84
					if l < m and l > 1e-6:
						d *= 0.35 * (l - m) / l
						pi -= d
						if y > 2:
							_p[w] += d
				_p[i] = pi
	# cloth has body: a crumpled column opens out again from its pin
	for y in range(2, ROWS):
		for c in COLS:
			var i := y * COLS + c
			var d := _p[i] - _p[c]
			var l := d.length()
			var full := _rest_y[i] * y
			if l < full * 0.62 and l > 1e-5:
				_p[i] += d * (t.unfold * (full * 0.62 - l) / l)
			elif l > full * 1.02:
				_p[i] -= d * ((l - full * 1.02) / l)
	_collide()


func _collide() -> void:
	var n := _ca.size()
	var skin := tuning.skin
	for k in n:
		var a := _ca[k]
		var ab := _cb[k] - a
		var inv := 1.0 / maxf(ab.length_squared(), 1e-6)
		var ra := _cr[k] + skin
		var rb := _cs[k] + skin
		var rm := maxf(ra, rb)
		var mid := a + ab * 0.5
		var far := ab.length() * 0.5 + rm
		far *= far
		for i in range(COLS, COLS * ROWS):
			var p := _p[i]
			if p.distance_squared_to(mid) > far:
				continue
			var t := clampf((p - a).dot(ab) * inv, 0.0, 1.0)
			var d := p - (a + ab * t)
			var r := lerpf(ra, rb, t)
			var l := d.length_squared()
			if l < r * r and l > 1e-9:
				_p[i] = p + d * (r / sqrt(l) - 1.0)
	if behind:
		# never across his face: above the shoulders the cloth stays behind the neck
		for i in range(COLS, COLS * ROWS):
			var l := _back_inv * _p[i]
			if l.y > 0.0:
				var lim := 0.075 + 0.35 * minf(l.y, 0.12)
				if l.z < lim and absf(l.x) < 0.34:
					l.z = lerpf(l.z, lim, 0.5)
					_p[i] = _back * l
	if ground_y > -1e8:
		var gy := ground_y + 0.015
		for i in range(COLS, COLS * ROWS):
			if _p[i].y < gy:
				var p := _p[i]
				p.y = gy
				_p[i] = p
				var q := _q[i]
				_q[i] = Vector3(lerpf(q.x, p.x, 0.5), q.y, lerpf(q.z, p.z, 0.5))


func _push() -> void:
	var o := rig.global_position
	global_transform = Transform3D(Basis.IDENTITY, o)
	for i in _p.size():
		_out[i] = _p[i] - o
	_mat.set_shader_parameter("net", _out)
	_mat.set_shader_parameter("cloth_time", _time)
	_mat.set_shader_parameter("rush", _rush)


## How far the hem trails, 0..1: drives cape sound.
func flap() -> float:
	var s := 0.0
	for c in COLS:
		var i := (ROWS - 1) * COLS + c
		s += (_p[i] - _q[i]).distance_to(_p[c] - _q[c]) / STEP
	return clampf(s / COLS / 14.0, 0.0, 1.0)


func points() -> PackedVector3Array:
	return _p
