extends TestCase
## Sweeps, slides, gaps and landings against real collision shapes, at several speeds.
var hero: HeroController
var stage: Node3D
var log := {"landed": 0, "impacted": 0, "glanced": 0, "splash": 0}

func run() -> void:
	box(Vector3(0, -0.5, 0), Vector3(4000, 1, 400))                    # street
	box(Vector3(600, 60, 0), Vector3(1.0, 120, 200))                   # thin wall across the path
	box(Vector3(200, 40, -24), Vector3(160, 80, 20))                   # facade parallel to the path
	box(Vector3(-600, 30, 9), Vector3(6, 60, 12)); box(Vector3(-600, 30, -9), Vector3(6, 60, 12))  # 6 m gap
	hero = HeroController.new(); add_child(hero); hero.enabled = true
	hero.landed.connect(func(_a: float, _b: Vector3, _c: Vector3) -> void: log.landed += 1)
	hero.impacted.connect(func(_a: float, _b: Vector3, _c: Vector3) -> void: log.impacted += 1)
	hero.glanced.connect(func(_a: float, _b: Vector3, _c: Vector3) -> void: log.glanced += 1)
	await ticks(3)
	for sp: float in [60.0, 343.0, 900.0]:
		log.impacted = 0
		hero.place(Vector3(450, 60, 0), FlightModel.Mode.FLY, Vector3.RIGHT, sp)
		var worst := 0.0
		for i in 240:
			await get_tree().physics_frame
			worst = maxf(worst, hero.global_position.x)
		check(worst < 599.6 and log.impacted >= 1, "head-on at %d m/s stops at a 1 m thick wall (reached x=%.2f)" % [int(sp), worst])
		check(hero.model.mode == FlightModel.Mode.HOVER, "   and is back in hover with control")
	hero.place(Vector3(132, 40, -12), FlightModel.Mode.FLY, Vector3(1, 0, -0.18).normalized(), 200.0)
	var inside := false
	for i in 40:
		await get_tree().physics_frame
		var p := hero.global_position
		if p.x > 121 and p.x < 279 and p.z < -14.3: inside = true
	check(not inside and hero.model.mode == FlightModel.Mode.FLY and hero.model.speed > 120.0, "a glancing hit slides along the facade and keeps speed (%.0f m/s)" % hero.model.speed)
	hero.place(Vector3(-700, 30, 0), FlightModel.Mode.FLY, Vector3.RIGHT, 343.0)
	await ticks(40)
	check(hero.global_position.x > -560, "threads a 6 m gap at 343 m/s")
	log.landed = 0
	hero.place(Vector3(-300, 90, 0), FlightModel.Mode.FLY, Vector3(0.3, -1, 0).normalized(), 90.0)
	await ticks(150)
	check(log.landed == 1 and hero.model.mode == FlightModel.Mode.GROUND and absf(hero.soles().y) < 0.12, "a steep dive into the street is a landing (soles %.2f)" % hero.soles().y)
	hero.place(Vector3(-300, 12, 0), FlightModel.Mode.HOVER)
	hero.input.land = true
	await ticks(200)
	check(hero.model.mode == FlightModel.Mode.GROUND, "Land brings him down gently")
	hero.input.flight_down = true; hero.input.flight_pressed = true; await ticks(4)
	hero.input.flight_down = false; hero.input.flight_released = true; await ticks(100)
	check(hero.model.mode == FlightModel.Mode.HOVER and absf(hero.soles().y - 2.1) < 0.5, "tap Flight rises to a hover %.2f m up" % hero.soles().y)
	var hold := hero.global_position
	await ticks(240)
	check(hero.global_position.distance_to(hold) < 0.005, "neutral hover holds position (drift %.4f m)" % hero.global_position.distance_to(hold))
	hero.water_ok = func(p: Vector3) -> bool: return absf(p.z) > 200.0
	hero.splashed.connect(func(_s: float) -> void: log.splash += 1)
	hero.place(Vector3(0, 60, 900), FlightModel.Mode.FLY, Vector3(1, -0.8, 0).normalized(), 150.0)
	var low := 99.0
	for i in 200:
		await get_tree().physics_frame
		low = minf(low, hero.global_position.y)
	check(low > -5.0 and log.splash >= 1 and hero.model.mode == FlightModel.Mode.FLY, "a dive at the water skims it (lowest %.2f)" % low)
