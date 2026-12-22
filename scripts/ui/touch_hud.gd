class_name TouchHud
extends Control
## Two-thumb controls. Every finger owns exactly one role from touch-down to release, so lifting one
## thumb never disturbs the other. Positions follow the safe area, screen shape, thumb reach,
## control size and handedness. Desktop keys feed the same intent for development.

signal power_down
signal power_up
signal power_selected(id: String)
signal pause_requested
signal map_requested
signal action(id: String)          ## lift, place, drop, throw_down, throw_up
signal zoom_changed(delta: float)

const POWERS: Array[String] = ["heat", "gale", "frost", "far", "xray", "listen"]
const POWER_NAMES := {"heat": "Heat", "gale": "Gale", "frost": "Frost", "far": "Far sight", "xray": "X-ray", "listen": "Listen"}
const INK := Color(1.0, 0.985, 0.95)
const ACCENT := Color(0.98, 0.68, 0.22)
const SHADE := Color(0.06, 0.09, 0.13)
const TAP := 0.24

class Btn:
	extends RefCounted
	var id := ""
	var icon := ""
	var pos := Vector2.ZERO
	var r := 40.0
	var show := true
	var alpha := 0.0
	var press := 0.0
	var lit := false
	var finger := -1
	var since := 0.0

class Finger:
	extends RefCounted
	var role := ""                 ## stick, look, radial, rocker or a button id
	var start := Vector2.ZERO
	var at := Vector2.ZERO
	var time := 0.0

var hero: HeroController
var rig: ChaseCamera
var active := false                ## accepts touches (play state only)
var power := "heat"
var last_power := "gale"
var power_active := false
var has_target := false            ## something liftable is in reach
var carrying := false
var throw_aim := false
var show_zoom := false
var reticle := Vector2.ZERO

var _btn := {}
var _fingers := {}
var _stick_home := Vector2.ZERO
var _stick_base := Vector2.ZERO
var _stick_vec := Vector2.ZERO
var _stick_r := 100.0
var _stick_on := false
var _rocker := Rect2()
var _rocker_v := 0.0
var _rocker_on := false
var _boost_latched := false
var _boost_held := false
var _radial := false
var _radial_t := 0.0
var _radial_pick := -1
var _radial_c := Vector2.ZERO
var _radial_r := 150.0
var _unit := 1.0
var _mirror := false
var _alpha := 0.0
var _keys := HeroInput.new()
var _hint_t := 0.0


func _ready() -> void:
	set_anchors_preset(Control.PRESET_FULL_RECT)
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	for d: Array in [
		["power", "heat"], ["flight", "flight"], ["boost", "boost"], ["leap", "leap"], ["land", "land"],
		["select", ""], ["swap", "gale"], ["lift", "lift"], ["place", "place"], ["drop", "drop"], ["throw", "throw"],
		["pause", "pause"], ["map", "map"], ["recenter", "recenter"]]:
		var b := Btn.new()
		b.id = d[0]
		b.icon = d[1]
		_btn[b.id] = b
	resized.connect(layout)
	Settings.changed.connect(func(_k: String) -> void: layout())
	layout.call_deferred()


func bind(h: HeroController, r: ChaseCamera) -> void:
	hero = h
	rig = r


func set_power(id: String) -> void:
	if id == power:
		return
	if power_active:
		_end_power()
	last_power = power
	power = id
	power_selected.emit(id)


# ---------------------------------------------------------------- layout

func layout() -> void:
	var w := size.x
	var h := size.y
	if w < 10.0:
		return
	# Physical size first: about 14.5 mm for a main button, whatever the pixel density.
	var win := Vector2(DisplayServer.window_get_size())
	var dpi := float(DisplayServer.screen_get_dpi())
	var per_inch := h / maxf(win.y / maxf(dpi, 60.0), 0.5)
	var u := clampf(per_inch * 0.285, h * 0.074, h * 0.112)
	u *= Settings.number("control_scale")
	_unit = u
	_mirror = Settings.flag("left_handed")
	var m := safe_margins()
	var left := m.x + u * 0.25
	var right := w - m.z - u * 0.25
	var bottom := h - m.w - u * 0.2
	var top := m.y + u * 0.2

	_stick_r = u * 1.35
	_stick_home = Vector2(left + u * 2.0, bottom - u * 2.05)
	_place("flight", Vector2(right - u * 1.15, bottom - u * 1.15), u * 1.0)
	_place("boost", Vector2(right - u * 1.0, bottom - u * 3.45), u * 0.88)
	_place("power", Vector2(right - u * 3.55, bottom - u * 1.35), u * 1.12)
	_place("select", Vector2(right - u * 5.45, bottom - u * 0.8), u * 0.52)
	_place("swap", Vector2(right - u * 5.0, bottom - u * 2.25), u * 0.52)
	_place("leap", Vector2(right - u * 3.15, bottom - u * 3.75), u * 0.72)
	_place("land", Vector2(right - u * 5.05, bottom - u * 3.65), u * 0.66)
	_place("lift", Vector2(right - u * 5.05, bottom - u * 5.15), u * 0.72)
	_place("place", Vector2(right - u * 5.05, bottom - u * 5.15), u * 0.66)
	_place("drop", Vector2(right - u * 3.45, bottom - u * 5.75), u * 0.6)
	_place("throw", Vector2(right - u * 6.65, bottom - u * 4.5), u * 0.72)
	_place("pause", Vector2(right - u * 0.5, top + u * 0.5), u * 0.5)
	_place("map", Vector2(right - u * 1.75, top + u * 0.5), u * 0.5)
	_place("recenter", Vector2(right - u * 0.5, top + u * 1.85), u * 0.42)
	var rc := Vector2(right - u * 3.2, bottom - u * 4.1)
	_rocker = Rect2(rc - Vector2(u * 0.62, u * 1.3), Vector2(u * 1.24, u * 2.6))
	_radial_r = u * 2.3
	if _mirror:
		_stick_home.x = w - _stick_home.x
		_rocker.position.x = w - _rocker.position.x - _rocker.size.x
		for b: Btn in _btn.values():
			b.pos.x = w - b.pos.x
	_radial_c = (_btn["power"] as Btn).pos + Vector2(-u * 0.6 if not _mirror else u * 0.6, -u * 2.2)
	_radial_c.x = clampf(_radial_c.x, m.x + _radial_r + u, w - m.z - _radial_r - u)
	_radial_c.y = clampf(_radial_c.y, m.y + _radial_r + u * 0.6, h - m.w - _radial_r - u * 0.6)
	reticle = Vector2(w * 0.5, h * 0.44)
	queue_redraw()


## Left, top, right, bottom insets in canvas units: display cutouts plus gesture-bar room.
func safe_margins() -> Vector4:
	var win := Vector2(DisplayServer.window_get_size())
	var k := size.y / maxf(win.y, 1.0)
	var m := Vector4.ZERO
	if OS.has_feature("mobile"):
		var safe := DisplayServer.get_display_safe_area()
		m.x = maxf(safe.position.x, 0.0) * k
		m.y = maxf(safe.position.y, 0.0) * k
		m.z = maxf(win.x - safe.end.x, 0.0) * k
		m.w = maxf(win.y - safe.end.y, 0.0) * k
		# A cutout on one side: keep both thumbs symmetrical.
		m.x = maxf(m.x, m.z)
		m.z = m.x
	return m


func _place(id: String, p: Vector2, r: float) -> void:
	var b: Btn = _btn[id]
	b.pos = p
	b.r = r


# ---------------------------------------------------------------- touches

func _input(event: InputEvent) -> void:
	if not active:
		return
	if event is InputEventScreenTouch:
		var e := event as InputEventScreenTouch
		if e.canceled:
			_release(e.index, true)
		elif e.pressed:
			_press(e.index, e.position)
		else:
			_release(e.index, false)
		get_viewport().set_input_as_handled()
	elif event is InputEventScreenDrag:
		var e := event as InputEventScreenDrag
		_drag(e.index, e.position)
		get_viewport().set_input_as_handled()


func _hit(p: Vector2) -> String:
	var best := ""
	var best_d := 1.0e9
	for b: Btn in _btn.values():
		if not b.show:
			continue
		var d := p.distance_to(b.pos)
		if d < b.r * 1.28 and d / b.r < best_d:
			best_d = d / b.r
			best = b.id
	if _rocker_shown() and _rocker.grow(_unit * 0.18).has_point(p) and best_d > 0.9:
		return "rocker"
	return best


func _press(i: int, p: Vector2) -> void:
	if _fingers.has(i):
		_release(i, true)
	var f := Finger.new()
	f.start = p
	f.at = p
	f.time = _now()
	_fingers[i] = f
	if _radial:
		f.role = "radial"
		_radial_point(p)
		return
	var id := _hit(p)
	if id == "rocker":
		if not _rocker_on:
			f.role = "rocker"
			_rocker_on = true
			_rocker_move(p)
			return
		id = ""
	if id != "":
		var b: Btn = _btn[id]
		if b.finger != -1:
			f.role = "none"
			return
		f.role = id
		b.finger = i
		b.since = _now()
		_button_down(id)
		return
	var stick_side := p.x < size.x * 0.42 if not _mirror else p.x > size.x * 0.58
	if stick_side and not _stick_on and p.y > size.y * 0.18:
		f.role = "stick"
		_stick_on = true
		# The stick is born under the thumb, but never so near an edge that it cannot be pushed.
		var r := _stick_r
		_stick_base = Vector2(clampf(p.x, r * 0.8, size.x - r * 0.8), clampf(p.y, r, size.y - r * 0.75))
		_stick_move(p)
		return
	f.role = "look"


func _drag(i: int, p: Vector2) -> void:
	if not _fingers.has(i):
		return
	var f: Finger = _fingers[i]
	var delta := p - f.at
	f.at = p
	match f.role:
		"stick":
			_stick_move(p)
		"rocker":
			_rocker_move(p)
		"look":
			rig.look(delta, Settings.number("look_sensitivity"))
		"radial":
			_radial_point(p)
		"power", "throw":
			rig.look(delta, Settings.number("aim_sensitivity"))
		"select":
			if not _radial and f.at.distance_to(f.start) > _unit * 0.35:
				_open_radial()
			if _radial:
				_radial_point(p)


func _release(i: int, canceled: bool) -> void:
	if not _fingers.has(i):
		return
	var f: Finger = _fingers[i]
	_fingers.erase(i)
	match f.role:
		"stick":
			_stick_on = false
			_stick_vec = Vector2.ZERO
		"rocker":
			_rocker_on = false
			_rocker_v = 0.0
		"radial":
			_radial_point(f.at)
			_close_radial(not canceled)
		"look", "none":
			pass
		_:
			var b: Btn = _btn[f.role]
			if b.finger == i:
				b.finger = -1
			_button_up(f.role, canceled, _now() - f.time)


## Drop every finger and every held state. Pause, focus loss, app switch, scene change.
func cancel_all() -> void:
	for i: int in _fingers.keys():
		_release(i, true)
	_fingers.clear()
	_stick_on = false
	_stick_vec = Vector2.ZERO
	_rocker_on = false
	_rocker_v = 0.0
	_boost_held = false
	_boost_latched = false
	_radial = false
	if power_active:
		_end_power()
	for b: Btn in _btn.values():
		b.finger = -1
	if hero:
		hero.input.reset()


func _notification(what: int) -> void:
	if what in [NOTIFICATION_APPLICATION_FOCUS_OUT, NOTIFICATION_APPLICATION_PAUSED, NOTIFICATION_WM_WINDOW_FOCUS_OUT]:
		if is_inside_tree() and active:
			cancel_all()


func _stick_move(p: Vector2) -> void:
	var v := (p - _stick_base) / _stick_r
	if v.length() > 1.25:
		# Let the base trail a thumb that slides away, so full deflection is never lost.
		_stick_base = p - v.normalized() * _stick_r * 1.25
	_stick_vec = v.limit_length(1.0)


func _rocker_move(p: Vector2) -> void:
	var v := (_rocker.get_center().y - p.y) / (_rocker.size.y * 0.42)
	_rocker_v = clampf(v, -1.0, 1.0)


func _button_down(id: String) -> void:
	match id:
		"power":
			if power in ["heat", "gale", "frost"]:
				power_active = true
				power_down.emit()
		"flight":
			hero.input.flight_down = true
			if hero.is_flying():
				_boost_latched = false
				_boost_held = false
				hero.input.brake = true
			else:
				hero.input.flight_pressed = true
			Settings.haptic(12, 0.3)
		"boost":
			_boost_held = true
			Settings.haptic(10, 0.25)
		"leap":
			hero.input.leap = true
		"land":
			hero.input.land = true
			_boost_latched = false
		"throw":
			throw_aim = true
			action.emit("throw_down")
		"swap":
			set_power(last_power)
			Sfx.play("ui_tap", 0.6, 1.1, "UI")


func _button_up(id: String, canceled: bool, held: float) -> void:
	match id:
		"power":
			if power in ["heat", "gale", "frost"]:
				_end_power()
			elif not canceled and held < 0.5:
				if power_active:
					_end_power()
				else:
					power_active = true
					power_down.emit()
		"flight":
			hero.input.flight_down = false
			hero.input.flight_released = true
		"boost":
			_boost_held = false
			if not canceled and held < TAP and Settings.flag("boost_latch"):
				_boost_latched = not _boost_latched
			elif held >= TAP:
				_boost_latched = false
		"select":
			if _radial:
				_close_radial(not canceled and _radial_pick >= 0)
			elif not canceled:
				_open_radial()
		"throw":
			throw_aim = false
			if not canceled:
				action.emit("throw_up")
			else:
				action.emit("throw_cancel")
		"lift", "place", "drop":
			if not canceled:
				action.emit(id)
		"pause":
			if not canceled:
				pause_requested.emit()
		"map":
			if not canceled:
				map_requested.emit()
		"recenter":
			rig.recenter()


func _end_power() -> void:
	if power_active:
		power_active = false
		power_up.emit()


# ---------------------------------------------------------------- radial selector

func _open_radial() -> void:
	_radial = true
	_radial_pick = -1
	Sfx.play("ui_open", 0.5, 1.0, "UI")


func _radial_point(p: Vector2) -> void:
	var v := p - _radial_c
	if v.length() < _radial_r * 0.34 or v.length() > _radial_r * 1.7:
		_radial_pick = -1
		return
	var a := fposmod(v.angle() + PI * 0.5 + PI / POWERS.size(), TAU)
	_radial_pick = int(a / TAU * POWERS.size()) % POWERS.size()


func _close_radial(choose: bool) -> void:
	_radial = false
	if choose and _radial_pick >= 0:
		set_power(POWERS[_radial_pick])
		Sfx.play("ui_confirm", 0.6, 1.0, "UI")
		Settings.haptic(14, 0.35)


# ---------------------------------------------------------------- per frame

func _now() -> float:
	return Time.get_ticks_msec() * 0.001


func _rocker_shown() -> bool:
	return hero != null and hero.model.mode == FlightModel.Mode.HOVER


func boosting() -> bool:
	return _boost_latched or _boost_held


func _process(dt: float) -> void:
	var goal := 1.0 if active else 0.0
	if _alpha != goal:
		_alpha = move_toward(_alpha, goal, dt * 3.0)
		queue_redraw()
	visible = _alpha > 0.001
	if hero == null:
		return
	if active:
		_feed(dt)
	_refresh(dt)


func _feed(dt: float) -> void:
	var inp := hero.input
	var dz := Settings.number("dead_zone")
	var v := Vector2(_stick_vec.x, -_stick_vec.y)
	var mag := v.length()
	if mag < dz:
		v = Vector2.ZERO
	else:
		var k := (mag - dz) / (1.0 - dz)
		if hero.is_flying():
			k = pow(k, 1.35)       # fine corrections around the centre
		v = v / mag * minf(k, 1.0)
	inp.move = v
	inp.rise = _rocker_v
	inp.boost = boosting()
	inp.pitch_sign = -1.0 if Settings.flag("invert_pitch") else 1.0
	if not DisplayServer.is_touchscreen_available() or OS.has_feature("editor") or Game.dev:
		_desktop(inp, dt)
	if inp.brake:
		_boost_latched = false
		_boost_held = false
		inp.boost = false


## Development convenience only: the shipped controls are the touch controls above.
func _desktop(inp: HeroInput, dt: float) -> void:
	var k := Vector2(
		float(Input.is_physical_key_pressed(KEY_D)) - float(Input.is_physical_key_pressed(KEY_A)),
		float(Input.is_physical_key_pressed(KEY_W)) - float(Input.is_physical_key_pressed(KEY_S)))
	if k != Vector2.ZERO:
		inp.move = k.limit_length(1.0)
	var r := float(Input.is_physical_key_pressed(KEY_E)) - float(Input.is_physical_key_pressed(KEY_Q))
	if r != 0.0:
		inp.rise = r
	var look := Vector2(
		float(Input.is_physical_key_pressed(KEY_RIGHT)) - float(Input.is_physical_key_pressed(KEY_LEFT)),
		float(Input.is_physical_key_pressed(KEY_DOWN)) - float(Input.is_physical_key_pressed(KEY_UP)))
	if look != Vector2.ZERO:
		rig.look(look * dt * 420.0, 1.0)


func _unhandled_key_input(event: InputEvent) -> void:
	if not active or not (event is InputEventKey) or event.is_echo():
		return
	var e := event as InputEventKey
	var id := ""
	match e.physical_keycode:
		KEY_SPACE: id = "flight"
		KEY_SHIFT: id = "boost"
		KEY_F: id = "power"
		KEY_G: id = "land"
		KEY_C: id = "leap"
		KEY_R: id = "recenter"
		KEY_ESCAPE: id = "pause"
		KEY_M: id = "map"
		KEY_TAB: id = "swap"
		KEY_1, KEY_2, KEY_3, KEY_4, KEY_5, KEY_6:
			if e.pressed:
				set_power(POWERS[e.physical_keycode - KEY_1])
			return
		_: return
	var b: Btn = _btn[id]
	if e.pressed:
		b.since = _now()
		_button_down(id)
	else:
		_button_up(id, false, _now() - b.since)


func _refresh(dt: float) -> void:
	var m := hero.model.mode
	var M := FlightModel.Mode
	var flying := hero.is_flying()
	var on_foot := m == M.GROUND
	_want("power", true)
	(_btn["power"] as Btn).icon = power
	(_btn["power"] as Btn).lit = power_active
	_want("flight", true)
	(_btn["flight"] as Btn).icon = "brake" if flying else "flight"
	_want("boost", true)
	(_btn["boost"] as Btn).lit = boosting()
	_want("select", true)
	_want("swap", true)
	(_btn["swap"] as Btn).icon = last_power
	_want("leap", on_foot and not carrying)
	_want("land", hero.can_land() and not hero.model.landing)
	_want("lift", has_target and not carrying and not flying)
	_want("place", carrying and hero.clearance < 5.0 and not flying)
	_want("drop", carrying)
	_want("throw", carrying)
	_want("pause", true)
	_want("map", true)
	_want("recenter", absf(rig.yaw) + absf(rig.pitch) > 0.12 if flying else rig.look_idle < 4.0 and absf(angle_difference(rig.yaw, hero.model.facing_yaw)) > 0.35)
	var busy := _stick_on or _rocker_on or _radial or _fingers.size() > 0
	for b: Btn in _btn.values():
		var a := 1.0 if b.show else 0.0
		var p := 1.0 if b.finger != -1 or b.lit else 0.0
		if absf(b.alpha - a) > 0.004 or absf(b.press - p) > 0.004:
			b.alpha = move_toward(b.alpha, a, dt * 6.0)
			b.press = move_toward(b.press, p, dt * 9.0)
			busy = true
	var rt := 1.0 if _radial else 0.0
	if _radial_t != rt:
		_radial_t = move_toward(_radial_t, rt, dt * 7.0)
		busy = true
	if busy or power_active or rig.aiming or _rocker_shown() != _was_rocker:
		_was_rocker = _rocker_shown()
		queue_redraw()

var _was_rocker := false


func _want(id: String, on: bool) -> void:
	var b: Btn = _btn[id]
	b.show = on
	if not on and b.finger != -1:
		b.finger = -1


# ---------------------------------------------------------------- drawing

func _draw() -> void:
	if _alpha <= 0.001 or hero == null:
		return
	var a := _alpha
	# Stick
	var c := _stick_base if _stick_on else _stick_home
	var sa := (0.85 if _stick_on else 0.34) * a
	draw_circle(c, _stick_r, Color(SHADE, 0.13 * sa), true, -1.0, true)
	draw_arc(c, _stick_r, 0, TAU, 56, Color(INK, 0.42 * sa), maxf(_unit * 0.035, 1.5), true)
	var knob := c + _stick_vec * _stick_r * 0.72
	draw_circle(knob, _stick_r * 0.40, Color(INK, 0.22 * sa + 0.05 * a), true, -1.0, true)
	draw_arc(knob, _stick_r * 0.40, 0, TAU, 40, Color(INK, 0.75 * sa), maxf(_unit * 0.04, 1.5), true)
	# Rocker
	if _rocker_shown():
		_draw_rocker(a)
	for b: Btn in _btn.values():
		if b.alpha > 0.004:
			_draw_button(b, a)
	if rig.aiming or power_active or throw_aim or show_zoom:
		_draw_reticle(a)
	if _radial_t > 0.001:
		_draw_radial(a * _radial_t)


func _draw_button(b: Btn, a: float) -> void:
	var k := b.alpha * a
	var r := b.r * (1.0 - 0.05 * b.press)
	var ink := INK.lerp(ACCENT, b.press)
	draw_circle(b.pos, r, Color(SHADE, (0.20 + 0.10 * b.press) * k), true, -1.0, true)
	if b.press > 0.0:
		draw_circle(b.pos, r * 0.94, Color(ACCENT, 0.16 * b.press * k), true, -1.0, true)
	draw_arc(b.pos, r, 0, TAU, 48, Color(ink, (0.50 + 0.4 * b.press) * k), maxf(_unit * 0.035, 1.5), true)
	if b.id == "select":
		for i in 6:
			var d := Vector2.UP.rotated(i * TAU / 6.0)
			draw_circle(b.pos + d * r * 0.52, r * 0.11, Color(ink, 0.85 * k), true, -1.0, true)
	else:
		Icons.draw(self, b.icon, b.pos, r * 0.48, Color(ink, 0.92 * k))


func _draw_rocker(a: float) -> void:
	var on := 1.0 if _rocker_on else 0.0
	var c := _rocker.get_center()
	var w := _rocker.size.x * 0.5
	var hh := _rocker.size.y * 0.5
	var pts := PackedVector2Array()
	for i in 17:
		pts.append(c + Vector2(0, -hh + w) + Vector2(-w, 0).rotated(PI * i / 16.0))
	for i in 17:
		pts.append(c + Vector2(0, hh - w) + Vector2(w, 0).rotated(PI * i / 16.0))
	draw_colored_polygon(pts, Color(SHADE, (0.17 + 0.08 * on) * a))
	pts.append(pts[0])
	draw_polyline(pts, Color(INK, (0.42 + 0.35 * on) * a), maxf(_unit * 0.035, 1.5), true)
	Icons.draw(self, "up", c - Vector2(0, hh - w), w * 0.42, Color(INK.lerp(ACCENT, clampf(_rocker_v, 0, 1)), 0.85 * a))
	Icons.draw(self, "down", c + Vector2(0, hh - w), w * 0.42, Color(INK.lerp(ACCENT, clampf(-_rocker_v, 0, 1)), 0.85 * a))
	draw_circle(c - Vector2(0, _rocker_v * (hh - w)), w * (0.24 + 0.12 * on), Color(INK, (0.35 + 0.4 * on) * a), true, -1.0, true)


func _draw_reticle(a: float) -> void:
	var r := _unit * 0.17
	draw_arc(reticle, r, 0, TAU, 28, Color(SHADE, 0.45 * a), 3.2, true)
	draw_arc(reticle, r, 0, TAU, 28, Color(INK, 0.85 * a), 1.6, true)
	draw_circle(reticle, 2.2, Color(ACCENT, 0.95 * a), true, -1.0, true)


func _draw_radial(a: float) -> void:
	var c := _radial_c
	var r := _radial_r * (0.88 + 0.12 * _radial_t)
	draw_circle(c, r * 1.12, Color(SHADE, 0.55 * a), true, -1.0, true)
	draw_arc(c, r * 1.12, 0, TAU, 72, Color(INK, 0.35 * a), 1.6, true)
	var font := get_theme_default_font()
	for i in POWERS.size():
		var d := Vector2.UP.rotated(i * TAU / POWERS.size())
		var p := c + d * r * 0.72
		var on := i == _radial_pick or (_radial_pick < 0 and POWERS[i] == power)
		var col := ACCENT if on else INK
		draw_circle(p, r * 0.27, Color(col, (0.26 if on else 0.09) * a), true, -1.0, true)
		Icons.draw(self, POWERS[i], p + Vector2(0, -r * 0.05), r * 0.13, Color(col, 0.95 * a))
		var label: String = POWER_NAMES[POWERS[i]]
		var fs := int(_unit * 0.27)
		var tw := font.get_string_size(label, HORIZONTAL_ALIGNMENT_LEFT, -1, fs).x
		draw_string(font, p + Vector2(-tw * 0.5, r * 0.21), label, HORIZONTAL_ALIGNMENT_LEFT, -1, fs, Color(col, 0.92 * a))
