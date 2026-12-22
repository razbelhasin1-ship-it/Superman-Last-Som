class_name DevStage
## Neutral daylight for developer previews.


static func light(n: Node3D) -> void:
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
	n.add_child(env)
	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-38, 142, 0)
	sun.light_energy = 1.7
	sun.light_color = Color(1.0, 0.94, 0.85)
	sun.shadow_enabled = true
	sun.directional_shadow_max_distance = 12.0
	sun.directional_shadow_mode = DirectionalLight3D.SHADOW_ORTHOGONAL
	sun.shadow_bias = 0.03
	sun.shadow_normal_bias = 1.0
	n.add_child(sun)
