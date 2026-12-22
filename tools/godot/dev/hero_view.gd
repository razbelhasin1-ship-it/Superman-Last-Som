extends Node3D
## Developer preview: tools/godot/g.sh run res://tools/godot/dev/hero_view.tscn -- <suit> <out.png> [views...]
## view = yaw,pitch,distance,target_y,fov

var rig: HeroRig


func _ready() -> void:
	var a := OS.get_cmdline_user_args()
	var id := a[0] if a.size() > 0 else "windhover"
	var out := a[1] if a.size() > 1 else "/tmp/hero.png"
	var views := a.slice(2) if a.size() > 2 else PackedStringArray(["0,3,4.6,0.95,28", "90,3,4.6,0.95,28", "180,3,4.6,0.95,28", "-28,4,1.7,1.52,26"])
	var env := WorldEnvironment.new()
	env.environment = Environment.new()
	var sky := Sky.new()
	var pm := ProceduralSkyMaterial.new()
	pm.sky_top_color = Color(0.22, 0.42, 0.74)
	pm.sky_horizon_color = Color(0.72, 0.80, 0.88)
	pm.ground_bottom_color = Color(0.40, 0.37, 0.33)
	pm.ground_horizon_color = Color(0.70, 0.72, 0.74)
	sky.sky_material = pm
	env.environment.background_mode = Environment.BG_SKY
	env.environment.sky = sky
	env.environment.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.environment.ambient_light_energy = 0.9
	env.environment.tonemap_mode = Environment.TONE_MAPPER_AGX
	env.environment.tonemap_exposure = 1.15
	add_child(env)
	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-38, 142, 0)
	sun.light_energy = 1.7
	sun.light_color = Color(1.0, 0.94, 0.85)
	sun.shadow_enabled = true
	sun.directional_shadow_max_distance = 12.0
	sun.directional_shadow_mode = DirectionalLight3D.SHADOW_ORTHOGONAL
	sun.shadow_bias = 0.02
	sun.shadow_normal_bias = 0.6
	add_child(sun)
	rig = HeroRig.new()
	add_child(rig)
	rig.build()
	rig.wear(id)
	for kv in OS.get_environment("SHAPES").split(",", false):
		rig.face(kv.get_slice("=", 0), float(kv.get_slice("=", 1)))
	rig.set_heat(float(OS.get_environment("HEAT")))
	var cam := Camera3D.new()
	add_child(cam)
	cam.current = true
	cam.near = 0.05
	for i in 3:
		await get_tree().process_frame
	for c in rig.cloth:
		c.reset()
	for i in 90:
		for c in rig.cloth:
			c.simulate(1.0 / 60.0, Vector3.ZERO)
	var strip: Image
	for v in views:
		var f := v.split_floats(",")
		var y := deg_to_rad(f[0])
		var p := deg_to_rad(f[1])
		var t := Vector3(0, f[3], 0)
		cam.fov = f[4]
		cam.position = t + Vector3(sin(y) * cos(p), sin(p), -cos(y) * cos(p)) * f[2]
		cam.look_at(t)
		await get_tree().process_frame
		await RenderingServer.frame_post_draw
		var im := get_viewport().get_texture().get_image()
		im.convert(Image.FORMAT_RGB8)
		if strip == null:
			strip = Image.create(im.get_width() * views.size(), im.get_height(), false, Image.FORMAT_RGB8)
		strip.blit_rect(im, Rect2i(Vector2i.ZERO, im.get_size()), Vector2i(im.get_width() * views.find(v), 0))
	strip.save_png(out)
	print("saved ", out, " ", strip.get_size())
	get_tree().quit()
