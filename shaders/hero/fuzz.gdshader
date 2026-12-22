shader_type spatial;
render_mode cull_disabled, depth_draw_opaque, shadows_disabled;
// Beard and brow shells. COLOR.a = how densely it grows, UV2.x = height of this shell.
uniform float cells = 620.0;

vec2 h2(vec2 p) { p = vec2(dot(p, vec2(127.1, 311.7)), dot(p, vec2(269.5, 183.3))); return fract(sin(p) * 43758.5453); }
void fragment() {
	vec2 g = UV * cells;
	vec2 id = floor(g);
	vec2 r = h2(id);
	vec2 q = fract(g) - 0.5 - (r - 0.5) * 0.55;
	float s = UV2.x;
	float len = (0.45 + 0.55 * r.x) * smoothstep(0.02, 0.75, COLOR.a);
	float w = 0.46 * (1.0 - 0.55 * s);
	float a = step(s, len) * smoothstep(w, w - 0.22, length(q));
	if (a < 0.45) discard;
	vec3 c = pow(COLOR.rgb, vec3(2.2));
	ALBEDO = c * (0.55 + 1.3 * s) * (0.75 + 0.6 * r.y);
	ROUGHNESS = 0.7;
	SPECULAR = 0.25;
}
