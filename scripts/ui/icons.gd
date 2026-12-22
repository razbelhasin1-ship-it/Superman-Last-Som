class_name Icons
extends RefCounted
## Small line icons drawn in code, so they stay crisp at any size. Unit space: -1..1.

static func draw(ci: CanvasItem, icon: String, c: Vector2, r: float, col: Color, w := 0.0) -> void:
	if w <= 0.0:
		w = maxf(r * 0.13, 1.6)
	match icon:
		"flight":
			_line(ci, c, r, [[-0.95, 0.05], [-0.45, -0.35], [0.0, 0.12], [0.45, -0.35], [0.95, 0.05]], col, w)
			_line(ci, c, r, [[0.0, 0.12], [0.0, 0.72]], col, w)
			_line(ci, c, r, [[-0.22, 0.5], [0.0, 0.72], [0.22, 0.5]], col, w)
		"brake":
			_line(ci, c, r, [[-0.42, -0.6], [-0.42, 0.6]], col, w * 1.5)
			_line(ci, c, r, [[0.42, -0.6], [0.42, 0.6]], col, w * 1.5)
		"boost":
			_line(ci, c, r, [[-0.75, -0.6], [-0.1, 0.0], [-0.75, 0.6]], col, w)
			_line(ci, c, r, [[0.05, -0.6], [0.7, 0.0], [0.05, 0.6]], col, w)
		"leap":
			_line(ci, c, r, [[-0.6, 0.1], [0.0, -0.6], [0.6, 0.1]], col, w)
			ci.draw_arc(c + Vector2(0, 0.95) * r, r * 0.75, -PI * 0.8, -PI * 0.2, 14, col, w, true)
		"land":
			_line(ci, c, r, [[0.0, -0.75], [0.0, 0.2]], col, w)
			_line(ci, c, r, [[-0.4, -0.15], [0.0, 0.25], [0.4, -0.15]], col, w)
			_line(ci, c, r, [[-0.75, 0.65], [0.75, 0.65]], col, w)
		"up":
			_line(ci, c, r, [[-0.6, 0.3], [0.0, -0.35], [0.6, 0.3]], col, w)
		"down":
			_line(ci, c, r, [[-0.6, -0.3], [0.0, 0.35], [0.6, -0.3]], col, w)
		"heat":
			ci.draw_arc(c + Vector2(-0.1, 0) * r, r * 0.78, -0.95, 0.95, 16, col, w, true)
			ci.draw_arc(c + Vector2(0.1, 0) * r, r * 0.78, PI - 0.95, PI + 0.95, 16, col, w, true)
			ci.draw_circle(c, r * 0.2, col, true, -1.0, true)
			_line(ci, c, r, [[0.62, 0.0], [1.02, 0.0]], col, w)
			_line(ci, c, r, [[-0.62, 0.0], [-1.02, 0.0]], col, w)
		"gale":
			for i in 3:
				var y := -0.45 + 0.45 * i
				var x := 0.35 + 0.18 * float(i % 2)
				_line(ci, c, r, [[-0.85, y], [x, y]], col, w)
				ci.draw_arc(c + Vector2(x, y - 0.17) * r, r * 0.17, PI * 0.5, -PI * 0.65, 10, col, w, true)
		"frost":
			for i in 3:
				var d := Vector2.UP.rotated(i * PI / 3.0)
				ci.draw_line(c - d * r * 0.85, c + d * r * 0.85, col, w, true)
				for s: float in [-1.0, 1.0]:
					var tip := c + d * r * 0.55 * s
					ci.draw_line(tip, tip + (d * s).rotated(0.75) * r * 0.28, col, w, true)
					ci.draw_line(tip, tip + (d * s).rotated(-0.75) * r * 0.28, col, w, true)
		"far":
			ci.draw_arc(c + Vector2(-0.12, -0.12) * r, r * 0.6, 0, TAU, 26, col, w, true)
			_line(ci, c, r, [[0.32, 0.32], [0.85, 0.85]], col, w * 1.3)
			_line(ci, c, r, [[-0.12, -0.38], [-0.12, 0.14]], col, w)
			_line(ci, c, r, [[-0.38, -0.12], [0.14, -0.12]], col, w)
		"xray":
			_line(ci, c, r, [[-0.7, -0.7], [0.7, -0.7], [0.7, 0.7], [-0.7, 0.7], [-0.7, -0.7]], col, w)
			_line(ci, c, r, [[-0.7, 0.05], [0.1, 0.05], [0.1, -0.7]], col, w * 0.8)
			_line(ci, c, r, [[0.1, 0.35], [0.7, 0.35]], col, w * 0.8)
		"listen":
			for i in 3:
				ci.draw_arc(c + Vector2(-0.55, 0) * r, r * (0.4 + 0.42 * i), -0.75, 0.75, 14, col, w, true)
			ci.draw_circle(c + Vector2(-0.6, 0) * r, r * 0.13, col, true, -1.0, true)
		"lift":
			_line(ci, c, r, [[-0.7, -0.35], [0.7, -0.35], [0.7, -0.8], [-0.7, -0.8], [-0.7, -0.35]], col, w)
			_line(ci, c, r, [[-0.42, 0.7], [-0.42, -0.1]], col, w)
			_line(ci, c, r, [[0.42, 0.7], [0.42, -0.1]], col, w)
		"place":
			_line(ci, c, r, [[-0.5, 0.35], [0.5, 0.35], [0.5, -0.15], [-0.5, -0.15], [-0.5, 0.35]], col, w)
			_line(ci, c, r, [[-0.8, 0.7], [0.8, 0.7]], col, w)
			_line(ci, c, r, [[-0.2, -0.6], [0.0, -0.4], [0.2, -0.6]], col, w)
		"drop":
			_line(ci, c, r, [[-0.45, -0.3], [0.45, -0.3], [0.45, -0.75], [-0.45, -0.75], [-0.45, -0.3]], col, w)
			_line(ci, c, r, [[0.0, 0.0], [0.0, 0.7]], col, w)
			_line(ci, c, r, [[-0.3, 0.4], [0.0, 0.7], [0.3, 0.4]], col, w)
		"throw":
			ci.draw_arc(c + Vector2(-0.1, 0.75) * r, r * 0.95, -PI * 0.92, -PI * 0.25, 18, col, w, true)
			_line(ci, c, r, [[0.28, 0.12], [0.6, 0.12], [0.55, -0.22]], col, w)
		"pause":
			_line(ci, c, r, [[-0.32, -0.5], [-0.32, 0.5]], col, w * 1.3)
			_line(ci, c, r, [[0.32, -0.5], [0.32, 0.5]], col, w * 1.3)
		"map":
			_line(ci, c, r, [[-0.8, -0.5], [-0.27, -0.7], [0.27, -0.5], [0.8, -0.7], [0.8, 0.5], [0.27, 0.7], [-0.27, 0.5], [-0.8, 0.7], [-0.8, -0.5]], col, w)
			_line(ci, c, r, [[-0.27, -0.7], [-0.27, 0.5]], col, w * 0.8)
			_line(ci, c, r, [[0.27, -0.5], [0.27, 0.7]], col, w * 0.8)
		"recenter":
			ci.draw_arc(c, r * 0.55, 0, TAU, 24, col, w, true)
			for i in 4:
				var d := Vector2.UP.rotated(i * PI * 0.5)
				ci.draw_line(c + d * r * 0.4, c + d * r * 0.85, col, w, true)
		"close":
			_line(ci, c, r, [[-0.5, -0.5], [0.5, 0.5]], col, w)
			_line(ci, c, r, [[0.5, -0.5], [-0.5, 0.5]], col, w)
		"left":
			_line(ci, c, r, [[0.3, -0.6], [-0.35, 0.0], [0.3, 0.6]], col, w)
		"right":
			_line(ci, c, r, [[-0.3, -0.6], [0.35, 0.0], [-0.3, 0.6]], col, w)


static func _line(ci: CanvasItem, c: Vector2, r: float, pts: Array, col: Color, w: float) -> void:
	var p := PackedVector2Array()
	for q: Array in pts:
		p.append(c + Vector2(q[0], q[1]) * r)
	ci.draw_polyline(p, col, w, true)
