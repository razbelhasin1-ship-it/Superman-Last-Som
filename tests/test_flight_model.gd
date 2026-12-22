extends TestCase
## Feel curves of the pure flight model at 30, 60 and 120 Hz.

func sim(hz: float, seconds: float, m: FlightModel, inp: HeroInput, cb := Callable()) -> Vector3:
	var dt := 1.0 / hz
	var pos := Vector3.ZERO
	var n := int(round(seconds * hz))
	for i in n:
		m.step(dt, inp)
		inp.clear_edges()
		pos += m.travel
		if cb.is_valid():
			cb.call((i + 1) * dt, m, pos)
	return pos

func fresh() -> FlightModel:
	return FlightModel.new(FlightTuning.new())

func run() -> void:
	for hz: float in [30.0, 60.0, 120.0]:
		var m := fresh(); m.start_cruise(Vector3.RIGHT, 29.0)
		var inp := HeroInput.new(); inp.boost = true
		var marks := {}
		sim(hz, 14.0, m, inp, func(t: float, mm: FlightModel, _p: Vector3) -> void:
			for k: float in [2.0, 4.0, 6.0, 8.0, 10.0, 14.0]:
				if absf(t - k) < 0.5 / hz: marks[k] = snappedf(mm.speed, 0.1)
			if mm.speed >= 343.0 and not marks.has("mach"): marks["mach"] = snappedf(t, 0.01))
		print("  boost @%d Hz " % int(hz), marks)
		check(absf(marks[2.0] - 105.0) < 14.0, "about 100 m/s after two seconds")
		check(absf(marks["mach"] - 6.0) < 0.7, "sound barrier near six seconds")
		check(marks[14.0] > 600.0 and marks[14.0] <= 920.0, "keeps accelerating beyond it")
	var stops := []
	for hz: float in [30.0, 60.0, 120.0]:
		var m := fresh(); m.start_cruise(Vector3.RIGHT, 343.0)
		var inp := HeroInput.new(); inp.brake = true
		var info := {"t": 0.0}
		var p := sim(hz, 5.0, m, inp, func(t: float, mm: FlightModel, _p: Vector3) -> void:
			if mm.speed > 0.3: info["t"] = t)
		stops.append(p.x)
		print("  brake from 343 @%d Hz: %.1f m, still after %.2f s" % [int(hz), p.x, info["t"]])
		check(m.velocity == Vector3.ZERO and m.mode == FlightModel.Mode.HOVER, "settles to an exact standstill in hover")
	check(absf(stops[0] - stops[2]) / stops[2] < 0.01, "braking distance agrees between 30 and 120 Hz")
	# Hold the path with a centred stick.
	var h := fresh(); h.start_cruise(Vector3(1, 0.3, -0.4).normalized(), 60.0)
	var d0 := h.forward
	sim(60.0, 6.0, h, HeroInput.new())
	check(h.forward.angle_to(d0) < 0.001, "centred stick holds the flight path")
	# Dive and pull out.
	var dv := fresh(); dv.start_cruise(Vector3(0.35, -0.94, 0).normalized(), 40.0)
	sim(60.0, 6.0, dv, HeroInput.new())
	check(dv.speed > 90.0, "a dive gains speed without boost (%.0f m/s)" % dv.speed)
	var up_in := HeroInput.new(); up_in.move = Vector2(0, 1)
	var low := [0.0]
	var ss := dv.speed
	sim(60.0, 4.0, dv, up_in, func(_t: float, _m: FlightModel, p: Vector3) -> void: low[0] = minf(low[0], p.y))
	print("  pull-out from %.0f m/s loses %.0f m" % [ss, -low[0]])
	check(low[0] > -130.0, "pull-out stays tight")
	# Loop over the top, then release: comes out level.
	var lp := fresh(); lp.start_cruise(Vector3.RIGHT, 60.0)
	sim(60.0, 1.9, lp, up_in)
	print("  over the top: up.y %.2f fwd %s" % [lp.up.y, str(lp.forward.snappedf(0.01))])
	check(lp.up.y < 0.0, "a long pull goes over the top")
	sim(60.0, 3.0, lp, HeroInput.new())
	check(lp.up.y > 0.9 * sqrt(1.0 - lp.forward.y * lp.forward.y), "and rolls upright when released")
	# Vertical climb stability.
	var vc := fresh(); vc.start_cruise(Vector3(0.0001, 1, 0).normalized(), 80.0)
	var bi := HeroInput.new(); bi.boost = true
	var worst := [0.0]; var last := [vc.up]
	sim(60.0, 5.0, vc, bi, func(_t: float, mm: FlightModel, _p: Vector3) -> void:
		worst[0] = maxf(worst[0], (last[0] as Vector3).angle_to(mm.up)); last[0] = mm.up)
	check(worst[0] < 0.05, "heading never flips in a vertical climb")
	# Barrier fires once around the threshold.
	var bm := fresh(); bm.start_cruise(Vector3.RIGHT, 335.0)
	var booms := [0]; bm.sound_barrier.connect(func() -> void: booms[0] += 1)
	for i in 12:
		bi.boost = i % 2 == 0
		sim(60.0, 0.35, bm, bi)
	check(booms[0] == 1, "one boom while hovering around the threshold (got %d)" % booms[0])
	# Ground: tap lifts, hold launches.
	var gd := fresh(); gd.set_mode(FlightModel.Mode.GROUND); gd.clearance = 0.0
	var gi := HeroInput.new(); gi.flight_down = true; gi.flight_pressed = true
	sim(60.0, 0.08, gd, gi); gi.flight_down = false; gi.flight_released = true
	sim(60.0, 0.05, gd, gi)
	check(gd.mode == FlightModel.Mode.HOVER, "a tap on Flight lifts into a hover")
	gd = fresh(); gd.set_mode(FlightModel.Mode.GROUND); gi.flight_down = true; gi.flight_pressed = true
	var hh := [0.0]
	sim(60.0, 0.9, gd, gi, func(_t: float, _m: FlightModel, p: Vector3) -> void: hh[0] = p.y)
	check(gd.mode == FlightModel.Mode.LAUNCH and hh[0] > 15.0, "holding Flight launches hard (%.0f m up after 0.9 s)" % hh[0])
