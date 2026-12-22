extends Node
## Pooled audio. Files are optional: a missing sound is silent, never an error.
## One-shots: play() and play_at(). Continuous sounds: loop() returns a handle whose volume and pitch
## glide, so nothing ever clicks on or off.

const DIR := "res://assets/audio/"
const BUSES := ["Flight", "Powers", "City", "Voice", "Music", "UI"]

class Loop:
	extends RefCounted
	var player: Node
	var target := 0.0        ## linear volume wanted
	var level := 0.0
	var pitch := 1.0
	var rate := 6.0          ## how fast level follows target, 1/s
	var base_db := 0.0

var _streams := {}
var _flat: Array[AudioStreamPlayer] = []
var _spatial: Array[AudioStreamPlayer3D] = []
var _loops: Array[Loop] = []
var _manifest := {}
var _next_flat := 0
var _next_spatial := 0


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS
	for b: String in BUSES:
		if AudioServer.get_bus_index(b) < 0:
			AudioServer.add_bus()
			var i := AudioServer.bus_count - 1
			AudioServer.set_bus_name(i, b)
			AudioServer.set_bus_send(i, "Master")
	for i in 14:
		var p := AudioStreamPlayer.new()
		add_child(p)
		_flat.append(p)
	for i in 18:
		var p := AudioStreamPlayer3D.new()
		p.attenuation_model = AudioStreamPlayer3D.ATTENUATION_INVERSE_DISTANCE
		p.doppler_tracking = AudioStreamPlayer3D.DOPPLER_TRACKING_DISABLED
		add_child(p)
		_spatial.append(p)
	var f := FileAccess.open(DIR + "manifest.json", FileAccess.READ)
	if f:
		var parsed: Variant = JSON.parse_string(f.get_as_text())
		if parsed is Dictionary:
			_manifest = (parsed as Dictionary).get("files", parsed)
	Settings.changed.connect(func(k: String) -> void: if k.begins_with("vol_"): apply_volumes())
	apply_volumes()


func apply_volumes() -> void:
	_bus("Master", Settings.number("vol_master"))
	_bus("Flight", Settings.number("vol_flight"))
	_bus("Powers", Settings.number("vol_powers"))
	_bus("City", Settings.number("vol_city"))
	_bus("Voice", Settings.number("vol_voice"))
	_bus("Music", Settings.number("vol_music"))


func _bus(bus_name: String, v: float) -> void:
	var i := AudioServer.get_bus_index(bus_name)
	AudioServer.set_bus_mute(i, v <= 0.001)
	AudioServer.set_bus_volume_db(i, linear_to_db(maxf(v, 0.001)))


func stream(sound: String) -> AudioStream:
	if _streams.has(sound):
		return _streams[sound]
	var s: AudioStream = null
	for ext: String in [".ogg", ".wav"]:
		if ResourceLoader.exists(DIR + sound + ext):
			s = load(DIR + sound + ext)
			break
	_streams[sound] = s
	return s


func info(sound: String) -> Dictionary:
	var key := sound
	if _manifest.has(key):
		return _manifest[key]
	for ext: String in [".ogg", ".wav"]:
		if _manifest.has(sound + ext):
			return _manifest[sound + ext]
	return {}


## Pick one of `sound_1..n` at random.
func pick(sound: String, n: int) -> String:
	return "%s_%d" % [sound, randi_range(1, n)]


func play(sound: String, volume := 1.0, pitch := 1.0, bus := "Flight") -> AudioStreamPlayer:
	var s := stream(sound)
	if s == null or volume <= 0.001:
		return null
	var p := _flat[_next_flat]
	for i in _flat.size():
		var q := _flat[(_next_flat + i) % _flat.size()]
		if not q.playing:
			p = q
			_next_flat = (_next_flat + i) % _flat.size()
			break
	_next_flat = (_next_flat + 1) % _flat.size()
	p.stream = s
	p.bus = bus
	p.volume_db = linear_to_db(volume) + float(info(sound).get("volume_db", 0.0))
	p.pitch_scale = pitch
	p.play()
	return p


func play_at(sound: String, pos: Vector3, volume := 1.0, pitch := 1.0, bus := "City") -> AudioStreamPlayer3D:
	var s := stream(sound)
	if s == null or volume <= 0.001:
		return null
	var p := _spatial[_next_spatial]
	for i in _spatial.size():
		var q := _spatial[(_next_spatial + i) % _spatial.size()]
		if not q.playing:
			p = q
			_next_spatial = (_next_spatial + i) % _spatial.size()
			break
	_next_spatial = (_next_spatial + 1) % _spatial.size()
	var m := info(sound)
	p.stream = s
	p.bus = bus
	p.global_position = pos
	p.unit_size = float(m.get("unit_size", 12.0))
	p.max_distance = float(m.get("max_distance", 400.0))
	p.volume_db = linear_to_db(volume) + float(m.get("volume_db", 0.0))
	p.pitch_scale = pitch
	p.play()
	return p


## A continuous sound. Set `.target` and `.pitch` every frame, or leave them.
func loop(sound: String, bus := "Flight", parent: Node3D = null, rate := 6.0) -> Loop:
	var l := Loop.new()
	l.rate = rate
	var s := stream(sound)
	var m := info(sound)
	l.base_db = float(m.get("volume_db", 0.0))
	if s is AudioStreamOggVorbis:
		(s as AudioStreamOggVorbis).loop = true
	elif s is AudioStreamWAV:
		var w := s as AudioStreamWAV
		w.loop_mode = AudioStreamWAV.LOOP_FORWARD
		w.loop_end = int(w.get_length() * w.mix_rate)
	if parent:
		var p := AudioStreamPlayer3D.new()
		p.unit_size = float(m.get("unit_size", 12.0))
		p.max_distance = float(m.get("max_distance", 400.0))
		p.bus = bus
		p.stream = s
		p.volume_db = -80.0
		parent.add_child(p)
		l.player = p
	else:
		var p := AudioStreamPlayer.new()
		p.bus = bus
		p.stream = s
		p.volume_db = -80.0
		add_child(p)
		l.player = p
	_loops.append(l)
	return l


func free_loop(l: Loop) -> void:
	_loops.erase(l)
	if is_instance_valid(l.player):
		l.player.queue_free()


func _process(delta: float) -> void:
	for l: Loop in _loops:
		if not is_instance_valid(l.player) or l.player.get("stream") == null:
			continue
		l.level += (l.target - l.level) * (1.0 - exp(-l.rate * delta))
		if l.level < 0.002 and l.target <= 0.0:
			if l.player.get("playing"):
				l.player.call("stop")
			continue
		if not l.player.get("playing"):
			var length: float = (l.player.get("stream") as AudioStream).get_length()
			l.player.call("play", randf() * length * 0.9)
		l.player.set("volume_db", linear_to_db(maxf(l.level, 0.0005)) + l.base_db)
		l.player.set("pitch_scale", clampf(l.pitch, 0.2, 3.0))
