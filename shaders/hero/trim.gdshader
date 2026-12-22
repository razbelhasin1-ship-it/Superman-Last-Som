shader_type spatial;
render_mode cull_back;
// Vertex-coloured solids: COLOR rgb (sRGB) + glow, UV = metallic, roughness.
uniform vec3 glow_col : source_color = vec3(1.0, 0.45, 0.12);
uniform float glow = 0.0;

float h3(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float n3(vec3 x) {
	vec3 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);
	return mix(mix(mix(h3(i), h3(i + vec3(1, 0, 0)), f.x), mix(h3(i + vec3(0, 1, 0)), h3(i + vec3(1, 1, 0)), f.x), f.y),
		mix(mix(h3(i + vec3(0, 0, 1)), h3(i + vec3(1, 0, 1)), f.x), mix(h3(i + vec3(0, 1, 1)), h3(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
varying vec3 lp;
void vertex() { lp = VERTEX; }
void fragment() {
	vec3 c = pow(COLOR.rgb, vec3(2.2));
	float n = n3(lp * 140.0) * 0.6 + n3(lp * 420.0) * 0.4;
	ALBEDO = c * (0.88 + 0.24 * n);
	METALLIC = UV.x;
	ROUGHNESS = clamp(UV.y + (n - 0.5) * 0.18, 0.12, 1.0);
	SPECULAR = 0.4;
	EMISSION = glow_col * COLOR.a * glow;
}
