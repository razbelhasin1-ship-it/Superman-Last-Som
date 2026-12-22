class_name Spring
extends RefCounted
## Damped spring with an exact step, so motion is identical at 30 and 60 FPS and never explodes.

var x := 0.0
var v := 0.0
var w: float
var z: float


func _init(freq := 2.0, damping := 1.0, start := 0.0) -> void:
	w = freq * TAU
	z = damping
	x = start


func set_to(value: float) -> void:
	x = value
	v = 0.0


func step(target: float, dt: float) -> float:
	var d := x - target
	if z < 0.999:
		var wd := w * sqrt(1.0 - z * z)
		var e := exp(-z * w * dt)
		var c := cos(wd * dt)
		var s := sin(wd * dt)
		var k := (v + z * w * d) / wd
		x = target + e * (d * c + k * s)
		v = e * (v * c - (v * z * w + d * w * w) / wd * s)
	else:
		var e := exp(-w * dt)
		var k := v + w * d
		x = target + (d + k * dt) * e
		v = (v - k * w * dt) * e
	return x
