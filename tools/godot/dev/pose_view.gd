extends Node3D
## Runs the real controller through a scripted input timeline and photographs chosen moments.
## g.sh run --fixed-fps 60 --resolution 360x420 res://tools/godot/dev/pose_view.tscn -- <scenario> <out.png> [suit]

const SCENES := {
	# [time, input change] ; shots: [time, yaw, pitch, dist]
	"flight": {"start": [Vector3(0, 60, 0), FlightModel.Mode.HOVER], "do": [[0.9, "flight"], [2.6, "boost"], [4.6, "right"], [5.6, "center"], [6.2, "noboost"], [6.3, "left"], [7.2, "center"], [7.4, "brake"]],
		"shots": [[0.8, -35, 5, 3.4], [1.12, -90, 5, 3.4], [1.35, -90, 5, 3.4], [2.5, -60, 10, 3.6], [2.95, -90, 5, 3.6], [4.4, -70, 14, 3.8], [5.3, 180, 14, 4.2], [7.1, 180, 14, 4.2], [7.50, -90, 5, 3.6], [7.62, -90, 5, 3.6], [7.80, -90, 5, 3.6], [8.6, -90, 5, 3.6]]},
	"ground": {"start": [Vector3(0, 0.98, 0), FlightModel.Mode.GROUND], "do": [[0.6, "walk"], [2.0, "run"], [3.6, "center"], [4.5, "hold"], [5.05, "release"], [6.0, "brake"], [6.9, "sink"]],
		"shots": [[0.5, -30, 5, 3.4], [1.5, -90, 3, 3.4], [1.75, -90, 3, 3.4], [2.9, -90, 3, 3.6], [3.05, -90, 3, 3.6], [3.2, -90, 3, 3.6], [4.4, -30, 5, 3.4], [4.72, -90, 3, 3.6], [4.98, -90, 3, 3.6], [5.12, -90, 0, 3.6], [5.4, -60, 0, 3.8], [6.3, -60, 0, 3.8]]},
	"land": {"start": [Vector3(0, 40, 0), FlightModel.Mode.AIR], "do": [[2.6, "leap"], [6.0, "dash"]],
		"shots": [[0.6, -50, 5, 3.4], [1.70, -60, 5, 3.4], [1.98, -60, 5, 3.6], [2.06, -60, 5, 3.6], [2.16, -60, 5, 3.6], [2.35, -60, 5, 3.6], [2.55, -60, 5, 3.6], [2.75, -60, 5, 3.6], [3.4, -60, 5, 3.6], [6.3, -90, 5, 3.6], [6.8, -90, 5, 3.6], [7.5, -90, 5, 3.6]]},
}

var hero: HeroController
var rig: HeroRig
var anim: HeroAnimator
var cam: Camera3D
var t := 0.0
var plan: Dictionary
var strip: Image
var out := ""
var shot := 0
var act := 0
var cols := 6
var busy := false


func _ready() -> void:
	var a := OS.get_cmdline_user_args()
	plan = SCENES[a[0]]
	out = a[1]
	DevStage.light(self)
	for x in 1:
		var b := StaticBody3D.new()
		var s := CollisionShape3D.new()
		var bs := BoxShape3D.new()
		bs.size = Vector3(20000, 2, 20000)
		s.shape = bs
		b.position.y = -1.0
		b.add_child(s)
		add_child(b)
		var mi := MeshInstance3D.new()
		var pm := PlaneMesh.new()
		pm.size = Vector2(400, 400)
		mi.mesh = pm
		var m := StandardMaterial3D.new()
		m.albedo_color = Color(0.45, 0.44, 0.42)
		mi.material_override = m
		add_child(mi)
	hero = HeroController.new()
	add_child(hero)
	hero.place(plan.start[0], plan.start[1], Vector3.FORWARD)
	hero.enabled = true
	rig = HeroRig.new()
	add_child(rig)
	rig.build()
	rig.wear(a[2] if a.size() > 2 else "windhover")
	anim = HeroAnimator.new()
	add_child(anim)
	anim.setup(rig, hero)
	cam = Camera3D.new()
	cam.fov = 38
	cam.near = 0.05
	add_child(cam)
	cam.current = true
	for c in rig.cloth:
		c.ground_y = 0.0
	RenderingServer.render_loop_enabled = false


func _do(w: String) -> void:
	var i := hero.input
	match w:
		"flight": i.flight_pressed = true; i.flight_released = true
		"hold": i.flight_pressed = true; i.flight_down = true
		"release": i.flight_released = true; i.flight_down = false
		"boost": i.boost = true
		"noboost": i.boost = false
		"brake": i.brake = true; i.boost = false; i.move = Vector2.ZERO
		"right": i.move = Vector2(1, 0)
		"left": i.move = Vector2(-1, 0)
		"center": i.move = Vector2.ZERO
		"walk": i.move = Vector2(0, 0.42)
		"run": i.move = Vector2(0, 1)
		"dash": i.move = Vector2(0, 1); i.boost = true
		"leap": i.leap = true
		"sink": i.land = true


func _physics_process(_d: float) -> void:
	if act < plan.do.size() and t >= plan.do[act][0]:
		_do(plan.do[act][1])
		act += 1


func _process(dt: float) -> void:
	if busy:
		return
	t += dt
	anim.animate(dt)
	for c in rig.cloth:
		c.simulate(dt, hero.model.velocity, anim.body_accel())
	if shot < plan.shots.size() and t >= plan.shots[shot][0]:
		busy = true
		await _snap(plan.shots[shot])
		shot += 1
		busy = false
		if shot >= plan.shots.size():
			strip.save_png(out)
			print("saved ", out)
			get_tree().quit()


func _snap(s: Array) -> void:
	get_tree().paused = true
	var f := -Vector3(sin(hero.model.facing_yaw), 0, cos(hero.model.facing_yaw)) if not hero.is_flying() else hero.model.forward
	var base := atan2(-f.x, -f.z)
	var y := base + deg_to_rad(s[1])
	var p := deg_to_rad(s[2])
	var c := hero.draw_pos
	cam.position = c + Vector3(sin(y) * cos(p), sin(p), cos(y) * cos(p)) * s[3]
	cam.look_at(c)
	RenderingServer.render_loop_enabled = true
	process_mode = Node.PROCESS_MODE_ALWAYS
	for i in 2:
		await get_tree().process_frame
	await RenderingServer.frame_post_draw
	var im := get_viewport().get_texture().get_image()
	im.convert(Image.FORMAT_RGB8)
	var rows := ceili(plan.shots.size() / float(cols))
	if strip == null:
		strip = Image.create(im.get_width() * cols, im.get_height() * rows, false, Image.FORMAT_RGB8)
	strip.blit_rect(im, Rect2i(Vector2i.ZERO, im.get_size()), Vector2i(im.get_width() * (shot % cols), im.get_height() * (shot / cols)))
	print("t=%.2f mode=%d speed=%.1f tilt=%.2f bank=%.2f y=%.2f" % [t, hero.model.mode, hero.model.velocity.length(), hero.tilt, anim.bank, hero.global_position.y])
	RenderingServer.render_loop_enabled = false
	process_mode = Node.PROCESS_MODE_INHERIT
	get_tree().paused = false
